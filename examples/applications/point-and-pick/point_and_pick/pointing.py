"""Recognize an index-finger point and find where it lands on the table.

How the 3D ray is found from one camera: MediaPipe gives each hand landmark
twice, in pixels and in metres around the hand's centre. Fitting one to the other
(OpenCV solvePnP, as for the calibration board) gives the hand's pose relative
to the camera. The finger's line, carried into the world frame with the wrist
camera calibration, is the pointing ray; the table is the plane Z = height.

Expect a few centimetres of error per 30 cm of reach: MediaPipe's metric hand is
an average hand, and people don't point exactly along their finger.
"""

import itertools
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


def pointing_ray_2d(
    hand: Hand,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Return `(fingertip_px, unit_direction_px)` along the 2D index finger.

    In any pinhole image a straight 3D ray projects to a straight 2D line, so
    fitting the index finger's 4 joints (MCP -> PIP -> DIP -> TIP) in pixel
    space works even on an uncalibrated phone scene camera.
    """
    finger_px = hand.landmarks_px[list(INDEX)].astype(np.float64)
    span = finger_px[-1] - finger_px[0]
    if float(np.linalg.norm(span)) < 4.0:
        return None
    center = finger_px.mean(axis=0)
    _, _, axes = np.linalg.svd(finger_px - center)
    direction = axes[0]
    if float(direction @ span) < 0.0:
        direction = -direction
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return None
    return finger_px[-1].copy(), (direction / norm).astype(np.float64)


def draw_index_ray(
    image_bgr: NDArray[np.uint8],
    hand: Hand,
    *,
    locked: bool = False,
    progress: float = 0.0,
) -> NDArray[np.uint8]:
    """Return a copy of `image_bgr` with a ray shooting from the index fingertip."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    ray_2d = pointing_ray_2d(hand)
    color = (80, 255, 110) if locked else (0, 225, 255)
    outline = (15, 15, 15)

    # Highlight the index finger chain (MCP -> PIP -> DIP -> TIP) so the ray's
    # origin on the hand is unmistakable to both operator and vision model.
    idx_pts = [
        (round(float(hand.landmarks_px[i, 0])), round(float(hand.landmarks_px[i, 1])))
        for i in INDEX
    ]
    for a, b in itertools.pairwise(idx_pts):
        cv2.line(canvas, a, b, outline, 5, cv2.LINE_AA)
        cv2.line(canvas, a, b, (255, 200, 60), 2, cv2.LINE_AA)

    if ray_2d is None:
        return canvas

    tip, direction = ray_2d
    reach = 2.0 * float(np.hypot(width, height))
    far = tip + reach * direction
    p0 = (round(float(tip[0])), round(float(tip[1])))
    p1 = (round(float(far[0])), round(float(far[1])))
    visible, c0, c1 = cv2.clipLine((0, 0, width, height), p0, p1)
    if visible:
        cv2.line(canvas, c0, c1, outline, 6, cv2.LINE_AA)
        cv2.line(canvas, c0, c1, color, 3, cv2.LINE_AA)

    cv2.circle(canvas, p0, 7, outline, -1, cv2.LINE_AA)
    cv2.circle(canvas, p0, 5, color, -1, cv2.LINE_AA)
    clamped = min(1.0, max(0.0, progress))
    if locked:
        cv2.circle(canvas, p0, 14, color, 2, cv2.LINE_AA)
    elif clamped > 0.02:
        cv2.ellipse(
            canvas,
            p0,
            (14, 14),
            -90.0,
            0.0,
            360.0 * clamped,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas
