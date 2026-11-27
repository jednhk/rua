"""Predict where a moving point will be, with a constant-velocity Kalman filter.

Each axis is filtered independently with state (position, velocity). Between
measurements the filter assumes the point keeps its velocity, with random
acceleration of about `acceleration_noise` m/s^2 to allow for changes of
direction. Measurements are noisy positions with standard deviation
`measurement_noise` metres.

Used to aim the camera where the hand will be by the time the arm gets there,
not where it was in the last frame.
"""

from dataclasses import dataclass, field

import numpy as np

AXES = 3


@dataclass
class MotionPredictor:
    acceleration_noise: float = 1.5
    """Tuned in simulation (20 fps, 5 mm noise, 150 ms ahead): lower is steadier
    for a still hand, higher follows quick changes of direction sooner."""
    measurement_noise: float = 0.01
    max_speed: float = 1.5
    """Predicted speed is capped here (m/s) so one bad detection can't fling the aim."""
    forget_after_s: float = 0.5
    """Start again from scratch if no measurement arrives for this long."""
    outlier_distance: float = 0.15
    """A measurement this far (m) from the prediction is ignored as a glitch..."""
    outliers_to_restart: int = 3
    """...unless this many in a row agree, which means the hand really moved."""

    _state: np.ndarray = field(default_factory=lambda: np.zeros((AXES, 2)))
    _covariance: np.ndarray = field(default_factory=lambda: np.zeros((AXES, 2, 2)))
    _time: float | None = None
    _outliers: int = 0

    @property
    def tracking(self) -> bool:
        return self._time is not None

    @property
    def velocity(self) -> np.ndarray:
        return self._state[:, 1].copy()

    def update(self, position: np.ndarray, time_s: float) -> None:
        """Fold in a measured position taken at `time_s` (seconds)."""
        position = np.asarray(position, dtype=np.float64)
        if self._time is None or time_s - self._time > self.forget_after_s:
            self._start(position, time_s)
            return
        dt = time_s - self._time
        if dt <= 0:
            return
        if np.linalg.norm(position - self.predict(time_s)) > self.outlier_distance:
            self._outliers += 1
            if self._outliers >= self.outliers_to_restart:
                self._start(position, time_s)
            return
        self._outliers = 0
        self._advance(dt)
        measurement_variance = self.measurement_noise**2
        for axis in range(AXES):
            covariance = self._covariance[axis]
            innovation = position[axis] - self._state[axis, 0]
            innovation_variance = covariance[0, 0] + measurement_variance
            gain = covariance[:, 0] / innovation_variance
            self._state[axis] += gain * innovation
            self._covariance[axis] = covariance - np.outer(gain, covariance[0, :])
        self._limit_speed()
        self._time = time_s

    def predict(self, time_s: float) -> np.ndarray:
        """Expected position at `time_s`, without changing the filter."""
        if self._time is None:
            raise RuntimeError("No measurement yet")
        dt = max(0.0, time_s - self._time)
        return self._state[:, 0] + self._state[:, 1] * dt

    def forget(self) -> None:
        self._time = None

    def _start(self, position: np.ndarray, time_s: float) -> None:
        self._state[:, 0] = position
        self._state[:, 1] = 0.0
        # Position is known to measurement accuracy; velocity is unknown.
        self._covariance[:] = np.diag([self.measurement_noise**2, self.max_speed**2])
        self._time = time_s
        self._outliers = 0

    def _advance(self, dt: float) -> None:
        transition = np.array([[1.0, dt], [0.0, 1.0]])
        # Process noise for random acceleration (discrete white-noise model).
        process = self.acceleration_noise**2 * np.array(
            [[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]
        )
        for axis in range(AXES):
            self._state[axis] = transition @ self._state[axis]
            self._covariance[axis] = (
                transition @ self._covariance[axis] @ transition.T + process
            )

    def _limit_speed(self) -> None:
        speed = np.linalg.norm(self._state[:, 1])
        if speed > self.max_speed:
            self._state[:, 1] *= self.max_speed / speed
