"""Keep a hand centred in the wrist camera: predict where it is going, aim there.

Each frame's palm position becomes a world point (seen from the arm pose at
capture time), a Kalman filter predicts where it will be `lookahead_s` from now,
and the camera is turned towards that point with pan and wrist flex only.
Goals go to a joint stream; anything with a `set_goal` method works, so a dry
run can pass a stand-in that ignores them.
"""

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from point_and_pick.camera_aim import CameraAimer
from point_and_pick.hand_detector import Hand
from point_and_pick.motion_predictor import MotionPredictor


class GoalSink(Protocol):
    def set_goal(self, joints: np.ndarray) -> None: ...


@dataclass(frozen=True)
class FollowStep:
    goal: np.ndarray
    predicted_px: tuple[float, float]
    """Where the hand is expected to be, in this frame's image."""
    speed_m_s: float


class HandFollower:
    def __init__(self, aimer: CameraAimer, sink: GoalSink, lookahead_s: float) -> None:
        self._aimer = aimer
        self._sink = sink
        self._lookahead_s = lookahead_s
        self._predictor = MotionPredictor()

    @property
    def stopped_reason(self) -> str | None:
        """Why the goal stream ended (for example a safety trip), if it has."""
        return getattr(self._sink, "ended", None)

    def follow(
        self, hand: Hand, joints_at_capture: np.ndarray, captured: float
    ) -> FollowStep:
        seen = self._aimer.point_seen_at(hand.palm_center_px, joints_at_capture)
        self._predictor.update(seen, captured)
        aim_at = (
            self._predictor.predict(time.time() + self._lookahead_s)
            if self._lookahead_s > 0
            else seen
        )
        goal = self._aimer.joints_to_aim_at(aim_at, joints_at_capture)
        self._sink.set_goal(goal)
        return FollowStep(
            goal=goal,
            predicted_px=self._aimer.pixel_of(aim_at, joints_at_capture),
            speed_m_s=float(np.linalg.norm(self._predictor.velocity)),
        )
