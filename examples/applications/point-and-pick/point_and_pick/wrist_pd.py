from dataclasses import dataclass, field

import numpy as np

AIM_JOINTS = (0, 3)
MAX_SPEED_RAD_S = 0.25
MAX_EXCURSION_RAD = np.radians(30)
MAX_FRAME_AGE_S = 0.35
MIN_TOOL_HEIGHT_M = 0.08


def prepare_start(
    start: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    safe = start.copy()
    for joint in AIM_JOINTS:
        safe[joint] = np.clip(
            start[joint], lower[joint] + np.radians(4), upper[joint] - np.radians(4)
        )
    if np.max(np.abs(safe - start)) > np.radians(10):
        raise ValueError(
            "wrist is too far outside its aiming range; use a safe watch pose"
        )
    return safe


@dataclass
class WristPD:
    start: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    kp: float = 2.0
    kd: float = 0.15
    _time: float | None = None
    _error: np.ndarray | None = None
    _goal: np.ndarray | None = None
    _derivative: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def step(self, desired: np.ndarray, measured: np.ndarray, now: float) -> np.ndarray:
        if not np.all(np.isfinite([*desired, *measured, now])):
            raise ValueError("non-finite wrist control input")
        dt = 0.05 if self._time is None else now - self._time
        if not 0 < dt <= MAX_FRAME_AGE_S:
            raise ValueError("wrist control frame is repeated, out of order or stale")
        error = (desired - measured)[list(AIM_JOINTS)]
        if self._error is not None:
            derivative = (error - self._error) / dt
            alpha = dt / (0.08 + dt)
            self._derivative += alpha * (derivative - self._derivative)
        velocity = np.clip(
            self.kp * error + self.kd * self._derivative,
            -MAX_SPEED_RAD_S,
            MAX_SPEED_RAD_S,
        )
        goal = self.start.copy()
        previous = measured if self._goal is None else self._goal
        for index, joint in enumerate(AIM_JOINTS):
            # WHY: Accumulate velocity into the setpoint so small corrections
            # can overcome servo deadband, while bounding lead over feedback.
            wanted = np.clip(
                previous[joint] + velocity[index] * min(dt, 0.1),
                measured[joint] - 0.06,
                measured[joint] + 0.06,
            )
            goal[joint] = np.clip(
                wanted,
                max(self.lower[joint] + 0.02, self.start[joint] - MAX_EXCURSION_RAD),
                min(self.upper[joint] - 0.02, self.start[joint] + MAX_EXCURSION_RAD),
            )
        self._time, self._error = now, error
        self._goal = goal.copy()
        return goal


def framed(
    box: tuple[int, int, int, int],
    size: tuple[int, int],
    aim: tuple[float, float],
) -> bool:
    x1, y1, x2, y2 = box
    width, height = size
    return (
        x1 >= 0.02 * width
        and x2 <= 0.98 * width
        and y1 >= 0.02 * height
        and y2 <= 0.98 * height
        and abs((x1 + x2) / 2 - aim[0]) <= 0.04 * width
        and abs((y1 + y2) / 2 - aim[1]) <= 0.04 * height
    )
