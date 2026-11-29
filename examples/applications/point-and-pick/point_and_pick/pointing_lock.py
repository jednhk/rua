"""Turn noisy per-frame pointing into one confident target: a table point or a line.

A point is locked once the hand has pointed for `frames_needed` frames in a row
with the table points staying within `spread_limit_m` of their median. The
locked target is that median, which shrugs off the odd bad frame.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from point_and_pick.pointing import Ray

SPREAD_LIMIT_M = 0.05
FRAMES_NEEDED = 8


@dataclass
class PointingLock:
    frames_needed: int = FRAMES_NEEDED
    spread_limit_m: float = SPREAD_LIMIT_M
    _recent: deque = field(default_factory=deque)

    def add(self, point: np.ndarray | None) -> np.ndarray | None:
        """Add this frame's table point (None if not pointing). Returns a lock or None."""
        if point is None:
            self._recent.clear()
            return None
        self._recent.append(np.asarray(point, dtype=np.float64))
        while len(self._recent) > self.frames_needed:
            self._recent.popleft()
        if len(self._recent) < self.frames_needed:
            return None
        median = np.median(np.array(self._recent), axis=0)
        spread = max(np.linalg.norm(p - median) for p in self._recent)
        return median if spread <= self.spread_limit_m else None

    @property
    def progress(self) -> float:
        return len(self._recent) / self.frames_needed

    def reset(self) -> None:
        self._recent.clear()


RAY_ANGLE_LIMIT_DEG = 4.0
RAY_ORIGIN_LIMIT_M = 0.03


@dataclass
class RayLock:
    """Lock a pointing line once it holds steady.

    Locks after `frames_needed` frames in a row whose fingertips stay within
    `origin_limit_m` and whose directions stay within `angle_limit_deg` of their
    medians. Returns the median line.
    """

    frames_needed: int = FRAMES_NEEDED
    origin_limit_m: float = RAY_ORIGIN_LIMIT_M
    angle_limit_deg: float = RAY_ANGLE_LIMIT_DEG
    _origins: deque = field(default_factory=deque)
    _directions: deque = field(default_factory=deque)

    def add(self, ray: Ray | None) -> Ray | None:
        if ray is None:
            self.reset()
            return None
        self._origins.append(np.asarray(ray.origin, dtype=np.float64))
        self._directions.append(np.asarray(ray.direction, dtype=np.float64))
        while len(self._origins) > self.frames_needed:
            self._origins.popleft()
            self._directions.popleft()
        if len(self._origins) < self.frames_needed:
            return None
        origin = np.median(np.array(self._origins), axis=0)
        direction = np.median(np.array(self._directions), axis=0)
        direction /= np.linalg.norm(direction)
        origin_spread = max(np.linalg.norm(o - origin) for o in self._origins)
        angle_spread = max(
            np.degrees(np.arccos(np.clip(d @ direction, -1.0, 1.0)))
            for d in self._directions
        )
        if origin_spread > self.origin_limit_m or angle_spread > self.angle_limit_deg:
            return None
        return Ray(origin=origin, direction=direction)

    @property
    def progress(self) -> float:
        return len(self._origins) / self.frames_needed

    def reset(self) -> None:
        self._origins.clear()
        self._directions.clear()


STEADY_SECONDS = 1.5
MAX_FRAME_GAP_SECONDS = 0.5


@dataclass
class SteadyLineLock:
    """Accept a pointing line once it has held still for `steady_seconds`.

    Feed it each frame's `locked_ray` from the pointing tracker. That ray is
    only set while the tracker's hysteresis classifier says the hand is
    pointing, so one noisy frame doesn't restart the clock; a changed line, a
    lost hand or a gap in the frames does.
    """

    steady_seconds: float = STEADY_SECONDS
    max_frame_gap_s: float = MAX_FRAME_GAP_SECONDS
    origin_limit_m: float = RAY_ORIGIN_LIMIT_M
    angle_limit_deg: float = RAY_ANGLE_LIMIT_DEG
    _since: float | None = None
    _ray: Ray | None = None
    _last_frame: float | None = None

    def update(self, ray: Ray | None, captured: float) -> Ray | None:
        """Returns the line once it has been steady long enough, else None."""
        if (
            self._last_frame is not None
            and captured - self._last_frame > self.max_frame_gap_s
        ):
            self.reset()
        self._last_frame = captured
        if ray is None:
            self._since = self._ray = None
            return None
        if (
            self._ray is None
            or self._since is None
            or not self._same_line(ray, self._ray)
        ):
            self._since, self._ray = captured, ray
        return ray if captured - self._since >= self.steady_seconds else None

    def held_seconds(self, now: float) -> float:
        return 0.0 if self._since is None else max(0.0, now - self._since)

    def progress(self, now: float) -> float:
        return min(1.0, self.held_seconds(now) / max(self.steady_seconds, 1e-6))

    def reset(self) -> None:
        self._since = self._ray = self._last_frame = None

    def _same_line(self, a: Ray, b: Ray) -> bool:
        angle = np.degrees(np.arccos(np.clip(a.direction @ b.direction, -1.0, 1.0)))
        return bool(
            np.linalg.norm(a.origin - b.origin) <= self.origin_limit_m
            and angle <= self.angle_limit_deg
        )


PIXEL_ORIGIN_LIMIT_FRAC = 0.045
PIXEL_ANGLE_LIMIT_DEG = 5.0


@dataclass
class SteadyPixelRayLock:
    """Accept a 2D pixel pointing ray once held steady for `steady_seconds`.

    Used when the scene camera is uncalibrated (or locked against 3D lookup) so
    pointing still locks reliably in 2D image space.
    """

    steady_seconds: float = STEADY_SECONDS
    max_frame_gap_s: float = MAX_FRAME_GAP_SECONDS
    origin_limit_frac: float = PIXEL_ORIGIN_LIMIT_FRAC
    angle_limit_deg: float = PIXEL_ANGLE_LIMIT_DEG
    _since: float | None = None
    _origin: np.ndarray | None = None
    _direction: np.ndarray | None = None
    _last_frame: float | None = None

    def update(
        self,
        ray_2d: tuple[np.ndarray, np.ndarray] | None,
        image_diag_px: float,
        captured: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if (
            self._last_frame is not None
            and captured - self._last_frame > self.max_frame_gap_s
        ):
            self.reset()
        self._last_frame = captured
        if ray_2d is None:
            self._since = self._origin = self._direction = None
            return None
        origin, direction = ray_2d
        if (
            self._origin is None
            or self._direction is None
            or self._since is None
            or not self._same_ray(origin, direction, image_diag_px)
        ):
            self._since = captured
            self._origin = origin.copy()
            self._direction = direction.copy()
        return ray_2d if captured - self._since >= self.steady_seconds else None

    def held_seconds(self, now: float) -> float:
        return 0.0 if self._since is None else max(0.0, now - self._since)

    def progress(self, now: float) -> float:
        return min(1.0, self.held_seconds(now) / max(self.steady_seconds, 1e-6))

    def reset(self) -> None:
        self._since = self._origin = self._direction = self._last_frame = None

    def _same_ray(
        self, origin: np.ndarray, direction: np.ndarray, image_diag_px: float
    ) -> bool:
        assert self._origin is not None
        assert self._direction is not None
        max_px = max(8.0, self.origin_limit_frac * image_diag_px)
        angle = float(
            np.degrees(np.arccos(np.clip(direction @ self._direction, -1.0, 1.0)))
        )
        return (
            float(np.linalg.norm(origin - self._origin)) <= max_px
            and angle <= self.angle_limit_deg
        )
