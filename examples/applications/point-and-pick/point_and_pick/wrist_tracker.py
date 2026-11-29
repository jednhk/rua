"""Follow the object being picked in the wrist camera, to skip vision-model calls.

A pick asks where the object is several times: at the hover, before the
approach, before and after the lift. Each answer was a vision-model call
(3-4 s, about $0.0007), even though nothing but the arm had moved. Between
those steps the arm travels 10-20 cm, too far for a tracker to bridge from one
still frame to the next, so the tracker runs in the background on every wrist
frame (about 10 per second), through the moves too.

When a step needs the object, `box_in` updates the tracker on that step's
still frame and returns its box only if the tracker is confident
(MIN_CONFIDENCE, the ViT tracker's own score) and the box passes the tracker's
own checks (it looks like the object's reference views, it is not implausibly
large). Otherwise the caller asks the vision model, and `start` restarts the
tracker from that answer.
"""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hebbian_rua import StationClient
from point_and_pick.camera_intrinsics import fit_to_size
from point_and_pick.object_tracker import DEFAULT_MODEL, BoxTracker, TrackState
from point_and_pick.station_frames import camera_jpeg_with_retry, decode_jpeg

MIN_CONFIDENCE = 0.4
FRAME_EVERY_S = 0.02
Box = tuple[int, int, int, int]


@dataclass
class TrackerStats:
    tracked: int = 0
    """Steps answered by the tracker (vision-model calls saved)."""
    fallbacks: int = 0
    """Steps where the tracker wasn't confident and the vision model was asked."""


@dataclass(frozen=True)
class TrackedSample:
    state: TrackState
    captured_unix_s: float
    sequence: int


class WristTracker:
    def __init__(self, station: StationClient, camera: str) -> None:
        self._station = station
        self._camera = camera
        self._tracker = BoxTracker(DEFAULT_MODEL)
        self._lock = asyncio.Lock()
        self.label: str | None = None
        self.last: TrackState | None = None
        self.stats = TrackerStats()
        self.failure: BaseException | None = None
        """Set if the background loop stopped on an error (callers check it)."""
        self._image_size: tuple[int, int] | None = None
        self.sample: TrackedSample | None = None
        self._sequence = 0

    @property
    def active(self) -> bool:
        """True while actively tracking a named target box."""
        return self.label is not None and self._tracker.tracking

    def start(self, image: NDArray[np.uint8], box: Box, label: str) -> None:
        """Follow `label`, boxed by the vision model at `box` in `image`."""
        try:
            self._tracker.start(image, box)
        except ValueError:  # too small to track; leave it to the vision model
            self.stop()
            return
        self.label = label
        self._image_size = (image.shape[1], image.shape[0])
        self.last = None
        self.sample = None

    def stop(self) -> None:
        self._tracker.stop()
        self.label = None
        self.last = None
        self._image_size = None
        self.sample = None

    async def box_in(self, image: NDArray[np.uint8], label: str) -> Box | None:
        """The tracked box in `image` (a still frame), if it is `label` and the
        tracker is confident; else None (ask the vision model)."""
        if self.label != label or not self._tracker.tracking or self.failure:
            return None
        async with self._lock:
            if self._image_size is not None:
                image = fit_to_size(image, *self._image_size)
            state = self._tracker.update(image)
        self.last = state
        if state.lost:
            self.stop()
        if state.lost or state.rejected or state.score < MIN_CONFIDENCE:
            self.stats.fallbacks += 1
            return None
        self.stats.tracked += 1
        return state.box

    async def feed(self, image: NDArray[np.uint8], captured_unix_s: float) -> None:
        """Update the tracker from an already-fetched wrist frame (avoids a
        duplicate station camera request when a live GUI is already polling)."""
        if self.label is None or not self._tracker.tracking:
            return
        async with self._lock:
            if self._tracker.tracking:
                if self._image_size is not None:
                    image = fit_to_size(image, *self._image_size)
                self.last = self._tracker.update(image)
                self._sequence += 1
                self.sample = TrackedSample(self.last, captured_unix_s, self._sequence)
        if self.last is not None and self.last.lost:
            self.stop()

    async def run(self) -> None:
        """Keep the tracker on the object through the arm's moves; until cancelled."""
        try:
            while True:
                if self.label is not None and self._tracker.tracking:
                    snapshot = await camera_jpeg_with_retry(self._station, self._camera)
                    image = decode_jpeg(snapshot.jpeg)
                    captured = (
                        snapshot.captured_at_unix_ns / 1e9
                        if snapshot.captured_at_unix_ns is not None
                        else snapshot.retrieved_between_unix_seconds[0]
                    )
                    await self.feed(image, captured)
                await asyncio.sleep(FRAME_EVERY_S)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.failure = error
            raise

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncGenerator["WristTracker"]:
        """Run the background loop for the duration of a `with` block."""
        task = asyncio.create_task(self.run())
        try:
            yield self
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
