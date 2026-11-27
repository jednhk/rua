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
