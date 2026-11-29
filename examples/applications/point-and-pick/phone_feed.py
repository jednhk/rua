"""iPhone camera over LiveKit, received directly by the demo (not through the station).

The station runs local-only so the wired wrist camera stays fast (in LiveKit mode it also
encodes and publishes the wrist feed, and on this Mac that dropped it to ~10 fps, ~0.5 s old).
This module makes the phone invite itself (same page and link format the station uses:
<page>#url=<LiveKit URL>&token=<publish token>), shows it as a QR code, then joins the room as a
viewer and keeps the newest phone frame.

Needs LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET in the environment (demo.sh loads them).
"""

import asyncio
import os
import subprocess
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from livekit import rtc  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python

PHONE_PAGE = "https://hebbian-robotics.github.io/livekit-cameras/"
ROOM = os.environ.get(
    "PHONE_ROOM", "rua-demo-scene"
)  # fixed, so the phone link stays the same
INVITE_DAYS = 7


class PhoneFeed:
    def __init__(self, label: str = "scene") -> None:
        self.url = os.environ["LIVEKIT_URL"].strip()
        self.key = os.environ["LIVEKIT_API_KEY"].strip()
        self.secret = os.environ["LIVEKIT_API_SECRET"].strip()
        self.room_name = ROOM
        self.camera = f"phone_{label}"
        self.latest: np.ndarray | None = None
        self.latest_at = 0.0
        self.frames = 0
        self._room = None
        self._tasks: list[asyncio.Task] = []

    def _token(self, identity: str, publish: bool) -> str:
        from livekit import api  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python

        grants = api.VideoGrants(
            room_join=True,
            room=self.room_name,
            can_publish=publish,
            can_subscribe=not publish,
        )
        return (
            api.AccessToken(self.key, self.secret)
            .with_identity(identity)
            .with_name(identity)
            .with_grants(grants)
            .with_ttl(__import__("datetime").timedelta(days=INVITE_DAYS))
            .to_jwt()
        )

    def invite(self, out_dir: Path) -> tuple[str, bool]:
        """Phone link, reused across runs while it's valid (same room, 7-day token), so the phone
        page can stay open. A QR code opens only when a new link is made. Returns (link, is_new)."""
        import json

        saved = out_dir / "phone_invite.json"
        if saved.exists():
            data = json.loads(saved.read_text())
            if (
                data.get("room") == self.room_name
                and data.get("url") == self.url
                and data.get("expires", 0) > time.time() + 3600
            ):
                return data["link"], False
        link = (
            PHONE_PAGE
            + "#"
            + urllib.parse.urlencode(
                {"url": self.url, "token": self._token(self.camera, True)}
            )
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        saved.write_text(
            json.dumps(
                {
                    "room": self.room_name,
                    "url": self.url,
                    "link": link,
                    "expires": time.time() + INVITE_DAYS * 86400,
                }
            )
        )
        try:
            import qrcode  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python

            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / "phone_qr.png"
            qrcode.make(link).save(path)
            subprocess.run(["open", str(path)], check=False)
        except Exception as error:
            print(f"(no QR image: {error})")
        return link, True

    def viewer_link(self) -> str:
        """Watch-only link to the room on the same camera page (subscribe-only token)."""
        return (
            PHONE_PAGE
            + "#"
            + urllib.parse.urlencode(
                {
                    "url": self.url,
                    "token": self._token(f"viewer-{uuid.uuid4().hex[:4]}", False),
                }
            )
        )

    async def start(self) -> None:
        """Join the room as a viewer and keep the newest phone frame."""
        from livekit import rtc  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python

        self._room = rtc.Room()

        @self._room.on("track_subscribed")
        def _on_track(
            track: rtc.Track,
            publication: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant,
        ) -> None:
            if track.kind == rtc.TrackKind.KIND_VIDEO:
                self._tasks.append(asyncio.create_task(self._consume(track)))

        await self._room.connect(
            self.url, self._token(f"demo-viewer-{uuid.uuid4().hex[:4]}", False)
        )

    async def _consume(self, track: "rtc.Track") -> None:
        from livekit import rtc  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python

        stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)
        async for event in stream:
            frame = event.frame
            rgb = np.frombuffer(frame.data, dtype=np.uint8).reshape(
                frame.height, frame.width, 3
            )
            self.latest = rgb[:, :, ::-1].copy()  # BGR for OpenCV
            self.latest_at = time.time()
            self.frames += 1

    def frame(self, max_age_s: float = 2.0) -> np.ndarray | None:
        if self.latest is None or time.time() - self.latest_at > max_age_s:
            return None
        return self.latest

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._room is not None:
            await self._room.disconnect()
