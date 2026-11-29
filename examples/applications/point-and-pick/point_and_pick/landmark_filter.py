"""Smooth MediaPipe hand landmarks over time with One Euro filters.

MediaPipe estimates each frame afresh, so landmarks jitter by a few pixels and
the metric (3D) landmarks jitter more. A One Euro filter (Casiez, Roussel and
Vogel, CHI 2012) is a low-pass filter whose cutoff rises with speed: a still
hand is smoothed hard, a moving one barely lags.

Parameters:
- min_cutoff (Hz): smoothing when still. Lower is steadier but laggier.
- beta: how fast the cutoff rises with speed, in units of 1 / (value per second).
  Higher means less lag on fast moves.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

PIXEL_MIN_CUTOFF_HZ = 1.0
PIXEL_BETA = 0.01
"""Pixels per second are large numbers, so beta is small."""
METRIC_MIN_CUTOFF_HZ = 0.8
METRIC_BETA = 4.0
"""Metres per second are small numbers, so beta is large."""
DERIVATIVE_CUTOFF_HZ = 1.0
RESTART_AFTER_S = 0.3
"""A longer gap means the hand was lost: start fresh rather than blend."""


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


@dataclass
class OneEuroFilter:
    """A One Euro filter applied element-wise to an array of any shape."""

    min_cutoff_hz: float
    beta: float
    derivative_cutoff_hz: float = DERIVATIVE_CUTOFF_HZ
    _value: NDArray[np.float64] | None = None
    _derivative: NDArray[np.float64] | None = None
    _time: float | None = None

    def __call__(
        self, value: NDArray[np.float64], time_s: float
    ) -> NDArray[np.float64]:
        value = np.asarray(value, dtype=np.float64)
        if self._value is None or self._time is None or time_s <= self._time:
            self._value, self._derivative, self._time = (
                value.copy(),
                np.zeros_like(value),
                time_s,
            )
            return value.copy()
        dt = time_s - self._time
        raw_derivative = (value - self._value) / dt
        a_d = _alpha(self.derivative_cutoff_hz, dt)
        previous = (
            self._derivative if self._derivative is not None else np.zeros_like(value)
        )
        self._derivative = a_d * raw_derivative + (1 - a_d) * previous
        cutoff = self.min_cutoff_hz + self.beta * np.abs(self._derivative)
        tau = 1.0 / (2.0 * np.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        self._value = a * value + (1 - a) * self._value
        self._time = time_s
        return self._value.copy()

    def reset(self) -> None:
        self._value = self._derivative = self._time = None


@dataclass
class HandSmoother:
    """Smooths a hand's pixel and metric landmarks from frame to frame."""

    pixels: OneEuroFilter = field(
        default_factory=lambda: OneEuroFilter(PIXEL_MIN_CUTOFF_HZ, PIXEL_BETA)
    )
    metric: OneEuroFilter = field(
        default_factory=lambda: OneEuroFilter(METRIC_MIN_CUTOFF_HZ, METRIC_BETA)
    )
    _last_seen: float | None = None

    def smooth(
        self,
        landmarks_px: NDArray[np.float64],
        world_landmarks_m: NDArray[np.float64],
        time_s: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Smoothed (pixel landmarks, metric landmarks) for a hand seen at `time_s`."""
        if self._last_seen is not None and time_s - self._last_seen > RESTART_AFTER_S:
            self.reset()
        self._last_seen = time_s
        return (
            self.pixels(landmarks_px, time_s),
            self.metric(world_landmarks_m, time_s),
        )

    def reset(self) -> None:
        self.pixels.reset()
        self.metric.reset()
        self._last_seen = None
