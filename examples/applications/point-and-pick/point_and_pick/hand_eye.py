"""Hand-eye calibration: where the wrist camera sits on the tool.

Every view shows the same board, which never moves. For each view we know
`world_from_tool` (from the arm's joints) and `camera_from_board` (from the
image). The unknown `tool_from_camera` is the one transform that makes all views
agree on where the board is:

    world_from_board = world_from_tool @ tool_from_camera @ camera_from_board

OpenCV offers several solvers. We run all of them and keep the one whose result
best predicts the board corners in every image.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from point_and_pick.camera_intrinsics import CameraIntrinsics, project_points
from point_and_pick.charuco_board import BoardDetection
from point_and_pick.rigid_transforms import (
    Matrix3,
    Matrix4,
    invert,
    make_transform,
    rotation_angle_degrees,
)

SOLVERS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


@dataclass(frozen=True)
class HandEyeResult:
    solver: str
    tool_from_camera: Matrix4
    world_from_board: Matrix4
    """The board's pose, averaged over all views."""
    board_position_spread_mm: float
    """RMS distance of each view's board origin from the average. Lower is better."""
    board_rotation_spread_deg: float
    """Largest angle between one view's board orientation and the average."""
    end_to_end_error_px: float
    """RMS pixel error when board corners are predicted from arm pose alone."""


def solve_hand_eye(
    world_from_tool: Sequence[Matrix4],
    camera_from_board: Sequence[Matrix4],
    detections: Sequence[BoardDetection],
    intrinsics: CameraIntrinsics,
) -> HandEyeResult:
    candidates = []
    for name, method in SOLVERS.items():
        try:
            tool_from_camera = _run_solver(world_from_tool, camera_from_board, method)
        except cv2.error:
            continue
        candidates.append(
            _evaluate(
                name,
                tool_from_camera,
                world_from_tool,
                camera_from_board,
                detections,
                intrinsics,
            )
        )
    if not candidates:
        raise RuntimeError("Every hand-eye solver failed; capture more varied views")
    return min(candidates, key=lambda result: result.end_to_end_error_px)


def largest_tool_rotation_deg(world_from_tool: Sequence[Matrix4]) -> float:
    """How different the most different two tool orientations are.

    Hand-eye calibration needs the tool to rotate between views, ideally about
    different axes. Views that only translate leave the answer undetermined.
    """
    return max(
        (
            rotation_angle_degrees(a[:3, :3], b[:3, :3])
            for a, b in combinations(world_from_tool, 2)
        ),
        default=0.0,
    )


def _run_solver(
    world_from_tool: Sequence[Matrix4],
    camera_from_board: Sequence[Matrix4],
    method: int,
) -> Matrix4:
    # OpenCV names: "gripper2base" is world_from_tool, "target2cam" is
    # camera_from_board and the answer "cam2gripper" is tool_from_camera.
    rotation, translation = cv2.calibrateHandEye(
        [pose[:3, :3] for pose in world_from_tool],
        [pose[:3, 3] for pose in world_from_tool],
        [pose[:3, :3] for pose in camera_from_board],
        [pose[:3, 3] for pose in camera_from_board],
        method=method,
    )
    return make_transform(rotation, translation.reshape(3))


def _evaluate(
    solver: str,
    tool_from_camera: Matrix4,
    world_from_tool: Sequence[Matrix4],
    camera_from_board: Sequence[Matrix4],
    detections: Sequence[BoardDetection],
    intrinsics: CameraIntrinsics,
) -> HandEyeResult:
    world_from_camera = [pose @ tool_from_camera for pose in world_from_tool]
    board_per_view = [
        camera_pose @ board_pose
        for camera_pose, board_pose in zip(
            world_from_camera, camera_from_board, strict=True
        )
    ]
    world_from_board = _average_pose(board_per_view)

    origin_offsets = [pose[:3, 3] - world_from_board[:3, 3] for pose in board_per_view]
    position_spread_m = np.sqrt(np.mean(np.sum(np.square(origin_offsets), axis=1)))
    rotation_spread = max(
        rotation_angle_degrees(pose[:3, :3], world_from_board[:3, :3])
        for pose in board_per_view
    )

    squared_errors = []
    for camera_pose, detection in zip(world_from_camera, detections, strict=True):
        camera_from_board_predicted = invert(camera_pose) @ world_from_board
        predicted = project_points(
            intrinsics, camera_from_board_predicted, detection.object_points
        )
        squared_errors.extend(np.sum((predicted - detection.image_points) ** 2, axis=1))

    return HandEyeResult(
        solver=solver,
        tool_from_camera=tool_from_camera,
        world_from_board=world_from_board,
        board_position_spread_mm=float(position_spread_m * 1000),
        board_rotation_spread_deg=rotation_spread,
        end_to_end_error_px=float(np.sqrt(np.mean(squared_errors))),
    )


def _average_pose(poses: Sequence[Matrix4]) -> Matrix4:
    mean_translation = np.mean([pose[:3, 3] for pose in poses], axis=0)
    return make_transform(
        _average_rotation([pose[:3, :3] for pose in poses]), mean_translation
    )


def _average_rotation(rotations: Sequence[Matrix3]) -> Matrix3:
    # The closest rotation matrix to the arithmetic mean, via SVD.
    u, _, vt = np.linalg.svd(np.sum(rotations, axis=0))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation
