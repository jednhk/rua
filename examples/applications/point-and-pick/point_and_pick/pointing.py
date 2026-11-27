"""Recognize an index-finger point and find where it lands on the table.

How the 3D ray is found from one camera: MediaPipe gives each hand landmark
twice, in pixels and in metres around the hand's centre. Fitting one to the other
(OpenCV solvePnP, as for the calibration board) gives the hand's pose relative
to the camera. The finger's line, carried into the world frame with the wrist
camera calibration, is the pointing ray; the table is the plane Z = height.

Expect a few centimetres of error per 30 cm of reach: MediaPipe's metric hand is
an average hand, and people don't point exactly along their finger.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from point_and_pick.camera_intrinsics import CameraIntrinsics
from point_and_pick.hand_detector import Hand
from point_and_pick.rigid_transforms import Matrix4

WRIST = 0
INDEX = (5, 6, 7, 8)  # MCP, PIP, DIP, tip
FINGERS = {  # (knuckle/MCP, tip); the thumb plays no part in pointing
    "index": (5, 8),
    "middle": (9, 12),
    "ring": (13, 16),
    "pinky": (17, 20),
}
MAX_REACH_M = 1.5

# Extension = |tip - wrist| / |knuckle - wrist|, measured two ways:
# - 3D, from MediaPipe's metric hand: works at any hand angle, but its depth is noisy.
# - 2D, from the image: no depth noise, but a finger pointing at the camera looks short.
# A point is accepted if either view shows it. Thresholds come from one real hand:
#   point:     3D index 1.14-1.43, others 0.64-0.84 | 2D index 1.97-2.53, others 1.1-1.5
#   fist:      3D index 0.75-0.79, others 0.78-0.99 | 2D index ~1.7, others 2.1-2.5
#   open hand: 3D index 1.4-1.6, others 1.5-1.9 | 2D index ~2.1, others 2.4-2.6
# The finger scores are shown on screen so they can be retuned.
INDEX_EXTENDED = 1.1
OTHERS_CURLED = 1.5
INDEX_LEAD = 0.3
"""How much more extended the index must be than the most extended other finger."""
INDEX_EXTENDED_2D = 1.9
INDEX_LEAD_2D = 0.6
RELEASE_SLACK = 0.1
"""Looser thresholds once pointing, so a noisy frame doesn't drop the gesture."""
FRAMES_TO_SWITCH = 3


@dataclass(frozen=True)
class Ray:
    origin: NDArray[np.float64]
    direction: NDArray[np.float64]
    """Unit vector."""


def finger_extensions(points: NDArray[np.float64]) -> dict[str, float]:
    """Extension per finger from 21 landmarks (3D metres or 2D pixels)."""
    wrist = points[WRIST]
    return {
        name: float(
            np.linalg.norm(points[tip] - wrist)
            / max(np.linalg.norm(points[knuckle] - wrist), 1e-6)
        )
        for name, (knuckle, tip) in FINGERS.items()
    }


def _points(
    ext: dict[str, float], extended: float, curled: float | None, lead: float
) -> bool:
    others = max(ext["middle"], ext["ring"], ext["pinky"])
    return (
        ext["index"] >= extended
        and (curled is None or others <= curled)
        and ext["index"] - others >= lead
    )


def pointing_check(hand: Hand, slack: float = 0.0) -> tuple[bool, str]:
    """Whether this one frame shows an index-finger point, and the finger scores.

    `slack` loosens every threshold (used to keep an existing point alive).
    """
    ext3 = finger_extensions(hand.world_landmarks_m)
    ext2 = finger_extensions(hand.landmarks_px)
    pointing = _points(
        ext3, INDEX_EXTENDED - slack, OTHERS_CURLED + slack, INDEX_LEAD - slack
    ) or _points(ext2, INDEX_EXTENDED_2D - slack, None, INDEX_LEAD_2D - slack)
    scores = (
        f"3D idx {ext3['index']:.2f} others {max(ext3['middle'], ext3['ring'], ext3['pinky']):.2f}"
        f" | 2D idx {ext2['index']:.2f} others {max(ext2['middle'], ext2['ring'], ext2['pinky']):.2f}"
    )
    return pointing, scores


class PointingClassifier:
    """Frame-to-frame pointing decision with hysteresis.

    The gesture switches on after `FRAMES_TO_SWITCH` pointing frames in a row,
    and off after as many non-pointing frames, judged with `RELEASE_SLACK`
    looser thresholds while on.
    """

    def __init__(self) -> None:
        self.pointing = False
        self._streak = 0

    def update(self, hand: Hand | None) -> tuple[bool, str]:
        if hand is None:
            self.pointing, self._streak = False, 0
            return False, "no hand"
        looks_pointing, scores = pointing_check(
            hand, RELEASE_SLACK if self.pointing else 0.0
        )
        if looks_pointing == self.pointing:
            self._streak = 0
        else:
            self._streak += 1
            if self._streak >= FRAMES_TO_SWITCH:
                self.pointing, self._streak = looks_pointing, 0
        return self.pointing, scores


def hand_pose_in_camera(hand: Hand, intrinsics: CameraIntrinsics) -> Matrix4 | None:
    """camera_from_hand: the hand's landmark frame in the camera frame, or None."""
    found, rotation_vector, translation = cv2.solvePnP(
        hand.world_landmarks_m.astype(np.float64),
        hand.landmarks_px.astype(np.float64),
        intrinsics.camera_matrix,
        intrinsics.distortion,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not found or translation[2, 0] <= 0:
        return None
    pose = np.eye(4)
    pose[:3, :3], _ = cv2.Rodrigues(rotation_vector)
    pose[:3, 3] = translation.reshape(3)
    return pose


def pointing_ray(
    hand: Hand, intrinsics: CameraIntrinsics, world_from_camera: Matrix4
) -> Ray | None:
    """The ray along the index finger, from its tip, in the world frame."""
    camera_from_hand = hand_pose_in_camera(hand, intrinsics)
    if camera_from_hand is None:
        return None
    world_from_hand = world_from_camera @ camera_from_hand
    finger = hand.world_landmarks_m[list(INDEX)]
    finger_world = (world_from_hand[:3, :3] @ finger.T).T + world_from_hand[:3, 3]
    # Fit a line through all four index points: steadier than two of them.
    center = finger_world.mean(axis=0)
    _, _, axes = np.linalg.svd(finger_world - center)
    direction = axes[0]
    if direction @ (finger_world[-1] - finger_world[0]) < 0:
        direction = -direction  # from knuckle towards fingertip
    return Ray(origin=finger_world[-1], direction=direction / np.linalg.norm(direction))


def table_point(ray: Ray, table_height_m: float = 0.0) -> NDArray[np.float64] | None:
    """Where the ray meets the table plane, or None if it never does nearby."""
    if ray.direction[2] >= -1e-3:
        return None  # pointing level or upwards
    distance = (table_height_m - ray.origin[2]) / ray.direction[2]
    if distance <= 0 or distance > MAX_REACH_M:
        return None
    return ray.origin + distance * ray.direction
