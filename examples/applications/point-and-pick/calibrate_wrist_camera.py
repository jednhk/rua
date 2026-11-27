"""Calibrate the SO-101 wrist camera: lens intrinsics and its mount on the tool.

Steps (see README.md for details):

    board    write a printable ChArUco board
    capture  hold the arm still in varied poses looking at the board to save views
             (add --board-on-screen to show the board on this computer's display)
    solve    compute the calibration from the latest capture (capture runs it too)
    check    live view that draws where the calibration predicts the tool point

The script only reads arm state and camera frames. It never moves the arm, so
move it by hand (torque off, support it) or with the viewer's manual controls.
"""

import time
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from cyclopts import App, Parameter
from numpy.typing import NDArray
from point_and_pick.auto_capture import AutoCapture
from point_and_pick.calibration_solve import MINIMUM_VIEWS, SolveReport, solve_session
from point_and_pick.capture_session import CaptureSession, latest_session
from point_and_pick.charuco_board import (
    BoardDetection,
    BoardFinder,
    BoardSpec,
    draw_detection,
    write_printable_board,
)
from point_and_pick.rigid_transforms import make_transform, rotation_from_rodrigues
from point_and_pick.screen_board import ScreenBoard
from point_and_pick.station_frames import (
    PosedFrame,
    ToolPose,
    grab_frame,
    grab_posed_frame,
)
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

APP_DIRECTORY = Path(__file__).resolve().parent
CALIBRATION_DIRECTORY = APP_DIRECTORY / "calibration"
SESSIONS_DIRECTORY = CALIBRATION_DIRECTORY / "sessions"
CALIBRATION_FILE = CALIBRATION_DIRECTORY / "wrist_camera.json"
WINDOW = "wrist camera calibration"

command_line = App(help=__doc__, version_flags=())

ArmOption = Annotated[
    str | None,
    Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
]
CameraOption = Annotated[str, Parameter(help="Name of the station's wrist camera.")]
SquareOption = Annotated[
    float | None,
    Parameter(help="Square side measured on the printout or screen, in millimetres."),
]


@command_line.command
def board(
    *,
    output: Annotated[Path, Parameter(help="Where to write the PNG.")] = (
        CALIBRATION_DIRECTORY / "charuco_board.png"
    ),
) -> None:
    """Write the ChArUco board as a PNG to print at 100% scale."""
    spec = BoardSpec()
    write_printable_board(spec, output)
    print(f"Wrote {output}")
    print(
        f"Print at 100% ('actual size'), glue it flat to something stiff, then measure "
        f"one square. It should be {spec.square_length_m * 1000:.0f} mm; pass what you "
        "measure as --square-mm."
    )


@command_line.command
async def capture(
    *,
    camera: CameraOption,
    square_mm: SquareOption = None,
    board_on_screen: Annotated[
        bool,
        Parameter(help="Show the board full-screen on this computer instead of paper."),
    ] = False,
    auto_save: Annotated[
        bool,
        Parameter(
            name="--auto",
            negative="--no-auto",
            help="Save a view when the arm holds still in a new pose (SPACE also works).",
        ),
    ] = True,
    requested_arm: ArmOption = None,
) -> None:
    """Capture board views with their arm poses, then solve."""
    load_environment()
    spec = _board_spec(square_mm)
    finder = BoardFinder(spec)
    screen = ScreenBoard(spec) if board_on_screen else None
    auto = AutoCapture() if auto_save else None
    if screen is not None and square_mm is None:
        print(
            f"Each square is {screen.square_px} px on screen. Measure one with a "
            "ruler while the board is shown; you will be asked for it at the end."
        )

    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        session = CaptureSession.start(SESSIONS_DIRECTORY, arm, camera, spec)
        print(f"Saving views to {session.directory}")
        print("Hold the arm still in a new pose to save" if auto else "SPACE: save")
        print("Q: finish")
        try:
            while True:
                frame = await grab_posed_frame(station, arm, camera)
                image = (
                    frame.image_bgr if frame else (await grab_frame(station, camera))[1]
                )
                detection = finder.find(image) if frame else None
                now = time.time()
                auto_ready = auto.ready(frame, now) if auto else False

                lines, color = _capture_status(
                    frame, detection, len(session.views), auto, now
                )
                preview = draw_detection(image, detection) if detection else image
                if screen is not None:
                    screen.show(lines, color, preview)
                else:
                    _show(preview, lines, color)

                key = cv2.waitKey(1) & 0xFF
                if frame and detection and (key == ord(" ") or auto_ready):
                    view = session.add(frame)
                    if auto:
                        auto.saved(frame)
                    print(f"Saved {view.image_file} ({detection.corner_count} corners)")
                if key in (ord("q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()

    if len(session.views) < MINIMUM_VIEWS:
        print(f"Only {len(session.views)} views saved; need {MINIMUM_VIEWS}+ to solve.")
        return
    if square_mm is None and board_on_screen:
        # Blocking input is fine here: the station connection is already closed.
        square_mm = float(input("Measured square size on screen, in mm: "))  # noqa: ASYNC250
        spec = spec.with_measured_square(square_mm / 1000)
    _solve_and_save(session, spec)


def _capture_status(
    frame: PosedFrame | None,
    detection: BoardDetection | None,
    view_count: int,
    auto: AutoCapture | None,
    now: float,
) -> tuple[list[str], tuple[int, int, int]]:
    if frame is None:
        return [f"views: {view_count}", "Arm moving: hold it still"], (0, 165, 255)
    if detection is None:
        return [
            f"views: {view_count}",
            "Board not found",
            "Clearly in view? The image may be mirrored",
        ], (0, 0, 255)
    lines = [f"views: {view_count}", f"{detection.corner_count} corners"]
    if auto is None:
        lines.append("SPACE to save")
    elif not auto.is_new_pose(frame.tool.world_from_tool):
        lines.append("Already have this pose: move on")
    else:
        lines.append(f"Hold still... {auto.seconds_held(now):.1f} s")
    return lines, (0, 200, 0)


@command_line.command
def solve(
    *,
    session: Annotated[
        Path | None, Parameter(help="Session folder. Defaults to the latest.")
    ] = None,
    square_mm: SquareOption = None,
) -> None:
    """Re-run the calibration on a saved capture session."""
    loaded = CaptureSession.load(session or latest_session(SESSIONS_DIRECTORY))
    spec = (
        loaded.board
        if square_mm is None
        else loaded.board.with_measured_square(square_mm / 1000)
    )
    _solve_and_save(loaded, spec)


@command_line.command
async def check(
    *,
    camera: CameraOption,
    square_mm: SquareOption = None,
    requested_arm: ArmOption = None,
) -> None:
    """Live view: a cross where the calibration says the tool point is.

    The cross should sit between the fingertips in every pose. If the board is
    in view, its origin is also given in world coordinates.
    """
    load_environment()
    calibration = WristCameraCalibration.load(CALIBRATION_FILE)
    finder = BoardFinder(_board_spec(square_mm))
    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        print("Q: quit")
        try:
            while True:
                frame = await grab_posed_frame(station, arm, camera)
                if frame is None:
                    _, image = await grab_frame(station, camera)
                    _show(image, ["Arm moving"], (0, 165, 255))
                else:
                    calibration.check_image_size(frame.image_bgr)
                    image = frame.image_bgr.copy()
                    tool_pixel = calibration.project_world_points(
                        frame.tool, np.array([frame.tool.position_m])
                    )[0]
                    _draw_cross(image, tool_pixel)
                    lines = ["Cross = predicted tool point"]
                    detection = finder.find(frame.image_bgr)
                    if detection is not None:
                        origin_mm = _board_origin_in_world(
                            calibration, frame.tool, detection
                        )
                        lines.append(
                            "Board origin (world, mm): "
                            + ", ".join(f"{value:.0f}" for value in origin_mm)
                        )
                    _show(image, lines, (0, 200, 0))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()


def _board_spec(square_mm: float | None) -> BoardSpec:
    spec = BoardSpec()
    return spec if square_mm is None else spec.with_measured_square(square_mm / 1000)


def _solve_and_save(session: CaptureSession, spec: BoardSpec) -> None:
    report: SolveReport = solve_session(session, spec)
    print()
    print("\n".join(report.lines))
    report.calibration.save(CALIBRATION_FILE)
    print()
    print(f"Saved {CALIBRATION_FILE}")
    if not report.acceptable:
        print("Quality is POOR: capture again with more varied, steadier views.")


def _board_origin_in_world(
    calibration: WristCameraCalibration, tool: ToolPose, detection: BoardDetection
) -> NDArray[np.float64]:
    _, rotation_vector, translation = cv2.solvePnP(
        detection.object_points,
        detection.image_points,
        calibration.intrinsics.camera_matrix,
        calibration.intrinsics.distortion,
    )
    camera_from_board = make_transform(
        rotation_from_rodrigues(rotation_vector), translation
    )
    world_from_board = calibration.world_from_camera(tool) @ camera_from_board
    return world_from_board[:3, 3] * 1000


def _draw_cross(image: NDArray[np.uint8], pixel: NDArray[np.float64]) -> None:
    center = (round(float(pixel[0])), round(float(pixel[1])))
    cv2.drawMarker(image, center, (255, 0, 255), cv2.MARKER_CROSS, 30, 2)


def _show(
    image: NDArray[np.uint8], lines: list[str], color: tuple[int, int, int]
) -> None:
    annotated = image.copy()
    for row, text in enumerate(lines):
        cv2.putText(
            annotated,
            text,
            (10, 25 + 25 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    cv2.imshow(WINDOW, annotated)


if __name__ == "__main__":
    command_line()
