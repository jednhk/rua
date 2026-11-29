"""HTTP peer-to-peer link for coordinating multiple Point and Pick GUI agents.

Each robot runs its own RUA station and `gui.py` server on its own computer.
`PeerRegistry` lets one `GuiController` discover peer status, pull raw wrist
and scene camera snapshots, proxy peer camera streams for the local browser,
send single-hop delegated commands, and issue coordinated emergency stops.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, cast
from urllib.parse import urlsplit

import requests

DEFAULT_INFO_TIMEOUT_S = 2.0
DEFAULT_CAMERA_TIMEOUT_S = 2.5
DEFAULT_COMMAND_TIMEOUT_S = 120.0


def normalize_peer_spec(spec: str) -> tuple[str | None, str]:
    """Parse ``[name=]http://host:port`` into ``(optional_alias, base_url)``."""
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("Peer specification cannot be empty.")
    alias: str | None = None
    raw_url = cleaned
    if "=" in cleaned and not cleaned.startswith(("http://", "https://")):
        left, right = cleaned.split("=", 1)
        if left.strip():
            alias = _sanitize_name(left.strip())
        raw_url = right.strip()
    if not raw_url.startswith(("http://", "https://")):
        raw_url = f"http://{raw_url}"
    parsed = urlsplit(raw_url)
    if not parsed.netloc:
        raise ValueError(f"Invalid peer URL: {spec!r}")
    base = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
    return alias, base


def _sanitize_name(raw: str) -> str:
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in raw.strip())
    return safe.strip("-") or "peer"


def _fallback_name_for_url(url: str) -> str:
    parsed = urlsplit(url)
    return _sanitize_name(parsed.netloc or url)


@dataclass
class PeerEndpoint:
    """Configured remote `gui.py` peer."""

    url: str
    alias: str | None = None
    resolved_name: str | None = None
    token: str | None = None

    @property
    def name(self) -> str:
        return self.alias or self.resolved_name or _fallback_name_for_url(self.url)


@dataclass
class PeerSnapshot:
    """Latest status, shared context, and optional camera JPEGs for one peer."""

    name: str
    url: str
    reachable: bool
    phase: str = "disconnected"
    mode: str | None = None
    arm: str | None = None
    busy: bool = False
    busy_label: str | None = None
    halted: bool = False
    halt_reason: str | None = None
    has_scene_camera: bool = False
    telemetry: dict[str, object] = field(default_factory=dict)
    shared_context: dict[str, object] = field(default_factory=dict)
    shared_items: list[dict[str, object]] = field(default_factory=list)
    wrist_jpeg: bytes | None = None
    scene_jpeg: bytes | None = None
    error: str | None = None
    fetched_at: float = field(default_factory=time.time)

    def summary_dict(self) -> dict[str, object]:
        """Serializable metadata for GUI polling and agent event context."""
        return {
            "name": self.name,
            "url": self.url,
            "reachable": self.reachable,
            "phase": self.phase,
            "mode": self.mode,
            "arm": self.arm,
            "busy": self.busy,
            "busy_label": self.busy_label,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "has_scene_camera": self.has_scene_camera,
            "has_wrist_frame": self.wrist_jpeg is not None,
            "has_scene_frame": self.scene_jpeg is not None,
            "telemetry": self.telemetry,
            "shared_context": self.shared_context,
            "shared_items": self.shared_items,
            "error": self.error,
            "age_s": round(max(0.0, time.time() - self.fetched_at), 1),
        }


class PeerRegistry:
    """Manages configured peers, snapshot caching, commands, and stops."""

    def __init__(self, *, default_token: str | None = None) -> None:
        self._default_token = default_token.strip() if default_token else None
        self._endpoints: dict[str, PeerEndpoint] = {}
        self._snapshots: dict[str, PeerSnapshot] = {}

    def set_default_token(self, token: str | None) -> None:
        """Change the shared token; peers that used the old default follow it."""
        new = token.strip() if token and token.strip() else None
        for endpoint in self._endpoints.values():
            if endpoint.token == self._default_token:
                endpoint.token = new
        self._default_token = new

    def has_peers(self) -> bool:
        return bool(self._endpoints)

    def peer_names(self) -> list[str]:
        return [ep.name for ep in self._endpoints.values()]

    def endpoints(self) -> list[PeerEndpoint]:
        return list(self._endpoints.values())

    def snapshots(self) -> dict[str, PeerSnapshot]:
        return dict(self._snapshots)

    def get_snapshot(self, peer_name: str) -> PeerSnapshot | None:
        if peer_name in self._snapshots:
            return self._snapshots[peer_name]
        lowered = peer_name.lower()
        for name, snap in self._snapshots.items():
            if name.lower() == lowered:
                return snap
        return None

    def add_peer(self, spec: str, *, token: str | None = None) -> PeerEndpoint:
        alias, url = normalize_peer_spec(spec)
        effective_token = token.strip() if token else self._default_token
        existing = self._endpoints.get(url)
        if existing is not None:
            if alias is not None:
                existing.alias = alias
            if effective_token is not None:
                existing.token = effective_token
            return existing
        endpoint = PeerEndpoint(url=url, alias=alias, token=effective_token)
        self._endpoints[url] = endpoint
        self._snapshots.setdefault(
            endpoint.name,
            PeerSnapshot(
                name=endpoint.name,
                url=url,
                reachable=False,
                error="Not polled yet",
            ),
        )
        return endpoint

    def remove_peer(self, name_or_url: str) -> bool:
        target = name_or_url.strip()
        removed_url: str | None = None
        if target in self._endpoints:
            removed_url = target
        else:
            for url, ep in self._endpoints.items():
                if ep.name == target or url == target.rstrip("/"):
                    removed_url = url
                    break
        if removed_url is None:
            return False
        ep = self._endpoints.pop(removed_url)
        self._snapshots.pop(ep.name, None)
        return True

    def resolve_endpoint(self, name_or_url: str) -> PeerEndpoint | None:
        target = name_or_url.strip()
        if target in self._endpoints:
            return self._endpoints[target]
        lowered = target.lower()
        for ep in self._endpoints.values():
            if ep.name.lower() == lowered or ep.url.lower() == lowered.rstrip("/"):
                return ep
        return None

    async def refresh_all(
        self,
        *,
        include_wrist: bool = True,
        include_scene: bool = True,
    ) -> dict[str, PeerSnapshot]:
        if not self._endpoints:
            return {}
        tasks = [
            self.refresh_endpoint(
                ep, include_wrist=include_wrist, include_scene=include_scene
            )
            for ep in self._endpoints.values()
        ]
        results = await asyncio.gather(*tasks)
        return {snap.name: snap for snap in results}

    async def refresh_endpoint(
        self,
        endpoint: PeerEndpoint,
        *,
        include_wrist: bool = True,
        include_scene: bool = True,
    ) -> PeerSnapshot:
        old_name = endpoint.name
        prev = self._snapshots.get(old_name)
        try:
            info = await _http_get_json(
                f"{endpoint.url}/api/peer/info",
                token=endpoint.token,
                timeout_s=DEFAULT_INFO_TIMEOUT_S,
            )
            remote_name = info.get("robot_name")
            if isinstance(remote_name, str) and remote_name.strip():
                endpoint.resolved_name = _sanitize_name(remote_name)
            name = endpoint.name
            if old_name != name:
                self._snapshots.pop(old_name, None)

            phase = str(info.get("phase", "disconnected"))
            has_scene = bool(info.get("has_scene_camera", False))
            wrist_jpeg: bytes | None = prev.wrist_jpeg if prev else None
            scene_jpeg: bytes | None = prev.scene_jpeg if prev else None
            if phase == "connected":
                if include_wrist:
                    wrist_jpeg = await _http_get_bytes(
                        f"{endpoint.url}/api/peer/camera/wrist.jpg?raw=1",
                        token=endpoint.token,
                        timeout_s=DEFAULT_CAMERA_TIMEOUT_S,
                    )
                if include_scene and has_scene:
                    scene_jpeg = await _http_get_bytes(
                        f"{endpoint.url}/api/peer/camera/scene.jpg?raw=1",
                        token=endpoint.token,
                        timeout_s=DEFAULT_CAMERA_TIMEOUT_S,
                    )
                elif not has_scene:
                    scene_jpeg = None
            else:
                wrist_jpeg = None
                scene_jpeg = None

            raw_telemetry = info.get("telemetry")
            telemetry = raw_telemetry if isinstance(raw_telemetry, dict) else {}
            raw_shared_ctx = info.get("shared_context")
            shared_ctx = raw_shared_ctx if isinstance(raw_shared_ctx, dict) else {}
            raw_items = info.get("shared_items")
            shared_items = raw_items if isinstance(raw_items, list) else []

            snap = PeerSnapshot(
                name=name,
                url=endpoint.url,
                reachable=True,
                phase=phase,
                mode=None if info.get("mode") is None else str(info.get("mode")),
                arm=None if info.get("arm") is None else str(info.get("arm")),
                busy=bool(info.get("busy", False)),
                busy_label=(
                    None
                    if info.get("busy_label") is None
                    else str(info.get("busy_label"))
                ),
                halted=bool(info.get("halted", False)),
                halt_reason=(
                    None
                    if info.get("halt_reason") is None
                    else str(info.get("halt_reason"))
                ),
                has_scene_camera=has_scene,
                telemetry=dict(telemetry),
                shared_context=dict(shared_ctx),
                shared_items=[i for i in shared_items if isinstance(i, dict)],
                wrist_jpeg=wrist_jpeg,
                scene_jpeg=scene_jpeg,
                error=None,
                fetched_at=time.time(),
            )
        except Exception as error:
            snap = PeerSnapshot(
                name=endpoint.name,
                url=endpoint.url,
                reachable=False,
                wrist_jpeg=None,
                scene_jpeg=None,
                error=str(error),
                fetched_at=time.time(),
            )
        self._snapshots[snap.name] = snap
        return snap

    async def send_command(
        self,
        peer_name: str,
        request: str,
        *,
        from_peer: str,
        wait: bool = True,
        start_observe: bool = True,
        timeout_s: float = DEFAULT_COMMAND_TIMEOUT_S,
    ) -> tuple[dict[str, object], PeerSnapshot | None]:
        endpoint = self.resolve_endpoint(peer_name)
        if endpoint is None:
            return {
                "ok": False,
                "error": f"Unknown peer {peer_name!r}. Available: {self.peer_names()}",
            }, None
        http_timeout = max(10.0, timeout_s + 5.0) if wait else 10.0
        result = await _http_post_json(
            f"{endpoint.url}/api/peer/command",
            {
                "from_peer": from_peer,
                "request": request,
                "wait": wait,
                "start_observe": start_observe,
                "allow_delegate": False,
                "timeout_s": timeout_s,
            },
            token=endpoint.token,
            timeout_s=http_timeout,
        )
        snap = await self.refresh_endpoint(
            endpoint, include_wrist=True, include_scene=True
        )
        return result, snap

    async def stop_peer(
        self, endpoint: PeerEndpoint, *, from_peer: str
    ) -> dict[str, object]:
        try:
            result = await _http_post_json(
                f"{endpoint.url}/api/peer/stop",
                {"from_peer": from_peer},
                token=endpoint.token,
                timeout_s=3.0,
            )
            return {"ok": True, "peer": endpoint.name, **result}
        except Exception as error:
            return {"ok": False, "peer": endpoint.name, "error": str(error)}

    async def stop_all(self, *, from_peer: str) -> dict[str, dict[str, object]]:
        if not self._endpoints:
            return {}
        results = await asyncio.gather(
            *(
                self.stop_peer(ep, from_peer=from_peer)
                for ep in self._endpoints.values()
            )
        )
        return {
            ep.name: res
            for ep, res in zip(self._endpoints.values(), results, strict=True)
        }


def _auth_headers(token: str | None) -> dict[str, str]:
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _sync_get_json(url: str, *, token: str | None, timeout_s: float) -> dict[str, Any]:
    resp = requests.get(url, headers=_auth_headers(token), timeout=timeout_s)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object from {url}")
    return data


def _sync_get_bytes(url: str, *, token: str | None, timeout_s: float) -> bytes | None:
    resp = requests.get(url, headers=_auth_headers(token), timeout=timeout_s)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return bytes(resp.content)


def _sync_post_json(
    url: str, payload: dict[str, object], *, token: str | None, timeout_s: float
) -> dict[str, Any]:
    resp = requests.post(
        url,
        json=cast(Any, payload),
        headers=_auth_headers(token),
        timeout=timeout_s,
    )
    try:
        data = resp.json()
    except Exception:
        data = None
    if isinstance(data, dict):
        if resp.status_code >= 400 and "ok" not in data:
            data = {"ok": False, "status_code": resp.status_code, **data}
        return data
    resp.raise_for_status()
    raise ValueError(f"Expected JSON object from {url}")


async def _http_get_json(
    url: str, *, token: str | None, timeout_s: float
) -> dict[str, Any]:
    return await asyncio.to_thread(
        _sync_get_json, url, token=token, timeout_s=timeout_s
    )


async def _http_get_bytes(
    url: str, *, token: str | None, timeout_s: float
) -> bytes | None:
    return await asyncio.to_thread(
        _sync_get_bytes, url, token=token, timeout_s=timeout_s
    )


async def post_json(
    url: str, payload: dict[str, object], *, token: str | None, timeout_s: float
) -> dict[str, Any]:
    """POST JSON to another GUI and return its JSON reply (errors included)."""
    return await _http_post_json(url, payload, token=token, timeout_s=timeout_s)


async def _http_post_json(
    url: str, payload: dict[str, object], *, token: str | None, timeout_s: float
) -> dict[str, Any]:
    return await asyncio.to_thread(
        _sync_post_json, url, payload, token=token, timeout_s=timeout_s
    )
