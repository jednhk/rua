"""What the hand is doing, from its landmarks: open, closed, curled or pointing,
and whether it is being held still on purpose.

These are quick local cues. Whether the hand holds an object, and which, needs
the vision model (see `object_finder.ObjectFinder.decide_hand_intent`); the
cues here decide when it's worth asking.

Thresholds use the same finger extension score as pointing (tip-to-wrist over
knuckle-to-wrist, from MediaPipe's metric hand). Measured on one real hand: an
open hand scored 1.4-1.9 on every finger, a fist 0.75-1.0.
"""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from point_and_pick.camera_intrinsics import CameraIntrinsics
from point_and_pick.hand_detector import Hand
from point_and_pick.pointing import (
    finger_extensions,
    hand_pose_in_camera,
    pointing_check,
)

OPEN_MIN = 1.3
"""Every finger at least this extended: an open hand."""
CLOSED_MAX = 1.05
"""Every finger at most this extended: a closed hand (fist, or wrapped round
something small)."""
STEADY_SECONDS = 2.0
STEADY_MOTION = 0.25
"""How far the palm may drift while steady, as a fraction of the hand's size."""


DOWN_IN_CAMERA = (0.0, 1.0, 0.0)
"""World "down" in the camera frame for a level camera (image y points down)."""
FACING_DOWN_MAX_DEG = 50.0
"""A palm whose outward direction is within this of straight down faces down."""


class HandPose(StrEnum):
    POINTING = "pointing"
    OPEN = "open"
    CLOSED = "closed"
    CURLED = "curled"
    """In between: fingers partly bent, as when holding something larger."""


def classify_pose(hand: Hand) -> HandPose:
    if pointing_check(hand)[0]:
        return HandPose.POINTING
    extensions = list(finger_extensions(hand.world_landmarks_m).values())
    if min(extensions) >= OPEN_MIN:
        return HandPose.OPEN
    if max(extensions) <= CLOSED_MAX:
        return HandPose.CLOSED
    return HandPose.CURLED


def palm_direction(hand: Hand, intrinsics: CameraIntrinsics) -> np.ndarray | None:
    """The unit vector out of the palm, in the camera frame, or None.

    The palm plane runs through the wrist and the index and pinky knuckles; its
    normal is rotated into the camera frame with the hand's pose (solvePnP).
    Which side of the plane is the palm depends on which hand it is, so the sign
    follows MediaPipe's handedness label. Checked on one real, unmirrored
    laptop frame: a right hand pointing palm-down, labelled "Right", came out
    pointing straight down. Check the other hand and palm-up on screen before
    relying on it.
    """
    pose = hand_pose_in_camera(hand, intrinsics)
    if pose is None:
        return None
    points = hand.world_landmarks_m
    normal = np.cross(points[5] - points[0], points[17] - points[0])
    length = np.linalg.norm(normal)
    if length < 1e-9:
        return None
    outward = (normal if hand.handedness == "Right" else -normal) / length
    return pose[:3, :3] @ outward


def palm_facing(
    hand: Hand,
    intrinsics: CameraIntrinsics,
    down_in_camera: tuple[float, float, float] = DOWN_IN_CAMERA,
) -> str:
    """ "down", "up", "toward camera", "away" or "sideways": where the palm faces."""
    direction = palm_direction(hand, intrinsics)
    if direction is None:
        return "unknown"
    down = np.asarray(down_in_camera, dtype=np.float64)
    down /= np.linalg.norm(down)
    limit = np.cos(np.radians(FACING_DOWN_MAX_DEG))
    if direction @ down >= limit:
        return "down"
    if direction @ -down >= limit:
        return "up"
    if direction[2] <= -limit:
        return "toward camera"
    if direction[2] >= limit:
        return "away"
    return "sideways"


def hand_box(hand: Hand, margin: float = 0.6) -> tuple[int, int, int, int]:
    """A box around the hand, widened by `margin` of its size on every side, so
    an object held in or resting on it is included."""
    xs, ys = hand.landmarks_px[:, 0], hand.landmarks_px[:, 1]
    width, height = xs.max() - xs.min(), ys.max() - ys.min()
    pad = margin * max(width, height)
    return (
        int(xs.min() - pad),
        int(ys.min() - pad),
        int(xs.max() + pad),
        int(ys.max() + pad),
    )


@dataclass
class HandSteadiness:
    """Whether the hand has held one pose, nearly still, for `steady_seconds`."""

    steady_seconds: float = STEADY_SECONDS
    _pose: HandPose | None = None
    _since: float | None = None
    _anchor: np.ndarray | None = field(default=None, repr=False)

    def update(self, hand: Hand | None, pose: HandPose | None, now: float) -> bool:
        if hand is None or pose is None:
            self.reset()
            return False
        palm = np.array(hand.palm_center_px)
        size = float(np.ptp(hand.landmarks_px, axis=0).max())
        moved = (
            self._anchor is not None
            and np.linalg.norm(palm - self._anchor) > STEADY_MOTION * size
        )
        if pose != self._pose or moved or self._since is None:
            self._pose, self._since, self._anchor = pose, now, palm
            return False
        return now - self._since >= self.steady_seconds

    def held_seconds(self, now: float) -> float:
        return 0.0 if self._since is None else now - self._since

    def reset(self) -> None:
        self._pose = self._since = self._anchor = None
