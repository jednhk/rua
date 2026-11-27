"""Remember recent arm joints so a camera frame can be matched to the pose that took it.

Station camera frames arrive about 0.5-0.8 s after they were captured. Aiming
from the arm's *current* joints with an old frame would over-correct and
oscillate; aiming from the joints *at capture time* does not.
"""

import asyncio
import bisect
from collections import deque

import numpy as np

from hebbian_rua import StationClient

HISTORY_SECONDS = 3.0
POLL_SECONDS = 0.03


class StateHistory:
    def __init__(self) -> None:
        self._times: deque[float] = deque()
        self._joints: deque[np.ndarray] = deque()
        self.failure: BaseException | None = None
        """Set if `follow` stopped on an error; callers must check it."""

    def add(self, time_s: float, joints: list[float]) -> None:
        if self._times and time_s <= self._times[-1]:
            return
        self._times.append(time_s)
        self._joints.append(np.asarray(joints, dtype=np.float64))
        while self._times and self._times[0] < time_s - HISTORY_SECONDS:
            self._times.popleft()
            self._joints.popleft()

    def joints_at(self, time_s: float) -> np.ndarray | None:
        """Joints at `time_s`, interpolated; None if outside the remembered window."""
        if not self._times or not self._times[0] <= time_s <= self._times[-1] + 0.1:
            return None
        times = list(self._times)
        index = bisect.bisect_left(times, time_s)
        if index == 0:
            return self._joints[0].copy()
        if index >= len(times):
            return self._joints[-1].copy()
        before, after = times[index - 1], times[index]
        weight = (time_s - before) / (after - before)
        return (1 - weight) * self._joints[index - 1] + weight * self._joints[index]

    async def follow(self, station: StationClient, arm: str) -> None:
        """Record the arm's joints until cancelled."""
        try:
            while True:
                state = await station.arm(arm).state()
                if state.sampled_unix_nano is not None and state.measured_joints:
                    sampled_ns = int(state.sampled_unix_nano.root)
                    self.add(sampled_ns / 1e9, state.measured_joints)
                await asyncio.sleep(POLL_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.failure = error
            raise
