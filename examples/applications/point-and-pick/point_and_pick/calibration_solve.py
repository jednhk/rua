"""Turn a capture session into a wrist-camera calibration and a readable report."""

from dataclasses import dataclass

import numpy as np

from point_and_pick.camera_intrinsics import calibrate_intrinsics
from point_and_pick.capture_session import CaptureSession
from point_and_pick.charuco_board import BoardFinder, BoardSpec
from point_and_pick.hand_eye import largest_tool_rotation_deg, solve_hand_eye
from point_and_pick.wrist_camera import WristCameraCalibration

MINIMUM_VIEWS = 6
RECOMMENDED_VIEWS = 12
RECOMMENDED_TOOL_ROTATION_DEG = 30.0

# (good below, acceptable below) for each quality measure.
THRESHOLDS = {
    "intrinsics_rms_px": (0.5, 1.0),
    "end_to_end_error_px": (3.0, 6.0),
    "board_position_spread_mm": (3.0, 6.0),
}


@dataclass(frozen=True)
class SolveReport:
    calibration: WristCameraCalibration
    lines: list[str]
    acceptable: bool


def solve_session(
    session: CaptureSession, board: BoardSpec | None = None
) -> SolveReport:
    finder = BoardFinder(board or session.board)
    detections, poses, used_views, skipped = [], [], [], []
    image_size = None
    for view in session.views:
        image = session.image(view)
        image_size = (image.shape[1], image.shape[0])
        detection = finder.find(image)
        if detection is None:
            skipped.append(view.image_file)
            continue
        detections.append(detection)
        poses.append(view.tool.world_from_tool)
        used_views.append(view)

    if len(detections) < MINIMUM_VIEWS or image_size is None:
        raise ValueError(
            f"Only {len(detections)} views show the board; capture at least "
            f"{MINIMUM_VIEWS} (about {RECOMMENDED_VIEWS} is better)"
        )

    intrinsics_result = calibrate_intrinsics(detections, image_size)
    hand_eye = solve_hand_eye(
        poses,
        intrinsics_result.camera_from_board,
        detections,
        intrinsics_result.intrinsics,
    )
    tool_rotation = largest_tool_rotation_deg(poses)
    camera_offset_mm = float(np.linalg.norm(hand_eye.tool_from_camera[:3, 3]) * 1000)
    board_height_mm = float(hand_eye.world_from_board[2, 3] * 1000)

    quality: dict[str, float | int | str] = {
        "views_used": len(detections),
        "intrinsics_rms_px": intrinsics_result.rms_error_px,
        "end_to_end_error_px": hand_eye.end_to_end_error_px,
        "board_position_spread_mm": hand_eye.board_position_spread_mm,
        "board_rotation_spread_deg": hand_eye.board_rotation_spread_deg,
        "largest_tool_rotation_deg": tool_rotation,
        "board_height_mm": board_height_mm,
        "solver": hand_eye.solver,
        "session": session.directory.name,
    }
    calibration = WristCameraCalibration(
        camera=session.camera,
        intrinsics=intrinsics_result.intrinsics,
        tool_from_camera=hand_eye.tool_from_camera,
        quality=quality,
    )

    lines = [
        f"Views: {len(detections)} used, {len(skipped)} without a board "
        f"{skipped if skipped else ''}".rstrip(),
        f"Image: {image_size[0]}x{image_size[1]}, field of view "
        f"{intrinsics_result.intrinsics.horizontal_fov_degrees:.0f}° x "
        f"{intrinsics_result.intrinsics.vertical_fov_degrees:.0f}°",
        _graded(
            "Lens fit (RMS)", intrinsics_result.rms_error_px, "px", "intrinsics_rms_px"
        ),
        _graded(
            "Arm-pose prediction (RMS)",
            hand_eye.end_to_end_error_px,
            "px",
            "end_to_end_error_px",
        ),
        _graded(
            "Board position agreement",
            hand_eye.board_position_spread_mm,
            "mm",
            "board_position_spread_mm",
        ),
        f"Board orientation agreement: {hand_eye.board_rotation_spread_deg:.1f}°",
        f"Camera is {camera_offset_mm:.0f} mm from the tool point (solver: {hand_eye.solver})",
        f"Board height in world: {board_height_mm:.1f} mm "
        "(close to 0 plus the board's thickness if it lies on the table)",
    ]
    if len(detections) < RECOMMENDED_VIEWS:
        lines.append(
            f"! Fewer than {RECOMMENDED_VIEWS} views: add more for a steadier result"
        )
    if tool_rotation < RECOMMENDED_TOOL_ROTATION_DEG:
        lines.append(
            f"! The tool only rotated {tool_rotation:.0f}° across views: tilt and roll "
            f"the wrist more (aim for {RECOMMENDED_TOOL_ROTATION_DEG:.0f}°+)"
        )
    if camera_offset_mm > 150:
        lines.append("! The camera seems too far from the tool: check the square size")
    worst_views = sorted(
        zip(intrinsics_result.per_view_error_px, used_views, strict=True),
        key=lambda pair: pair[0],
        reverse=True,
    )[:3]
    lines.append(
        "Worst views: "
        + ", ".join(f"{view.image_file} {error:.2f} px" for error, view in worst_views)
    )

    acceptable = all(
        float(quality[name]) < limits[1] for name, limits in THRESHOLDS.items()
    )
    return SolveReport(calibration=calibration, lines=lines, acceptable=acceptable)


def _graded(label: str, value: float, unit: str, threshold: str) -> str:
    good, acceptable = THRESHOLDS[threshold]
    grade = "good" if value < good else "acceptable" if value < acceptable else "POOR"
    return f"{label}: {value:.2f} {unit} ({grade})"
