"""Calibrate a fixed scene camera (a phone over LiveKit, a webcam) to the robot.

Steps, with the station running and the wrist camera already calibrated:

    lens   hold the ChArUco board in front of the scene camera at varied angles
           and distances; steady views are saved, then the lens is solved
    place  lay the board flat on the table where both cameras see it and leave
           it there; hold the arm still in a few poses with the wrist camera
           seeing the board. Each pose places the board in the robot frame (wrist
           calibration + arm pose), the scene camera sees the same board, and so
           the scene camera's pose in the robot frame follows. Poses are averaged.
    check  live scene view with the robot's axes, a table grid and the tool
           point drawn on it: they should sit where the real ones are

The result, calibration/<camera>_camera.json, is what agent_arm.py loads for
`--scene-camera <camera>` (world_from_camera plus the lens). The camera must
not move afterwards: if it does, run `place` again (the lens stays valid
unless the zoom or resolution changes).

Nothing here moves the arm: move it by hand (torque off, support it) or with
the viewer's manual controls. Scene frames are not time-synchronised with the
arm, so views are only taken with the arm and the board still.
"""

import json
import time
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from cyclopts import App, Parameter
from numpy.typing import NDArray
from point_and_pick.auto_capture import AutoCapture
from point_and_pick.camera_intrinsics import (
    CameraIntrinsics,
    calibrate_intrinsics,
    fit_to_size,
    project_points,
    reprojection_error_px,
)
from point_and_pick.charuco_board import (
    BoardDetection,
    BoardFinder,
    BoardSpec,
    draw_detection,
)
from point_and_pick.hand_eye import _average_pose
from point_and_pick.rigid_transforms import (
    invert,
    make_transform,
    rotation_angle_degrees,
    rotation_from_rodrigues,
)
from point_and_pick.station_frames import decode_jpeg, grab_posed_frame, tool_pose_of
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

APP_DIRECTORY = Path(__file__).resolve().parent
CALIBRATION_DIRECTORY = APP_DIRECTORY / "calibration"
WRIST_CALIBRATION = CALIBRATION_DIRECTORY / "wrist_camera.json"
WINDOW = "scene camera calibration"

LENS_VIEWS = 15
LENS_MIN_VIEWS = 8
STEADY_PX = 2.0
"""A board view counts as steady if its corners moved less than this (mean)
between two frames: held by hand, a moving board blurs."""
NEW_VIEW_PX = 60.0
NEW_VIEW_SCALE = 0.15
"""A lens view is new if the board's centre moved this far, or its size changed
by this share, from every saved view."""
PLACE_MIN_SAMPLES = 3
OUTLIER_FACTOR = 2.5
OUTLIER_MIN_MM = 10.0
BOARD_ON_TABLE_MM = 15.0
"""The board's origin, seen by the wrist camera, should be this close to the
table height; more means the wrist calibration or the board is off."""

command_line = App(help=__doc__, version_flags=())

CameraOption = Annotated[
    str,
    Parameter(help="The scene camera's station name, e.g. phone_scene."),
]
SquareOption = Annotated[
    float | None,
    Parameter(help="Square side measured on the printout, in millimetres."),
]
ArmOption = Annotated[
    str | None,
    Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
]


def calibration_file(camera: str) -> Path:
    return CALIBRATION_DIRECTORY / f"{camera}_camera.json"


@command_line.command
async def lens(
    *,
    camera: CameraOption,
    square_mm: SquareOption = None,
    views: int = LENS_VIEWS,
) -> None:
    """Solve the scene camera's lens from the board held at varied angles."""
    load_environment()
    finder = BoardFinder(_board_spec(square_mm))
    saved: list[BoardDetection] = []
    size: tuple[int, int] | None = None
    previous: BoardDetection | None = None
    print("Hold the board in front of the camera; tilt it 20-45 degrees in")
    print("different directions, near and far, and near the image edges.")
    print("Hold still for a moment to save a view. Q: finish early.")
    async with StationClient() as station:
        try:
            while len(saved) < views:
                image = decode_jpeg((await station.camera_jpeg(camera)).jpeg)
                if size is not None:
                    try:
                        image = fit_to_size(image, *size)
                    except ValueError as error:
                        raise SystemExit(f"{error}. Start again.") from None
                height, width = image.shape[:2]
                size = (width, height)
                detection = finder.find(image)
                status, color = "No board", (0, 0, 255)
                if detection is not None:
                    steady = previous is not None and _steady(previous, detection)
                    new = _new_view(detection, saved)
                    if steady and new:
                        saved.append(detection)
                        print(f"Saved view {len(saved)}/{views}")
                    status = (
                        "Move to a new angle"
                        if not new
                        else "Hold still..."
                        if not steady
                        else "Saved"
                    )
                    color = (0, 200, 0) if new else (0, 165, 255)
                previous = detection
                preview = draw_detection(image, detection) if detection else image
                _show(preview, [f"{status}   views {len(saved)}/{views}"], color)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()
    if len(saved) < LENS_MIN_VIEWS or size is None:
        print(f"Only {len(saved)} views; need {LENS_MIN_VIEWS}+. Run it again.")
        return
    result = calibrate_intrinsics(saved, size)
    intrinsics = result.intrinsics
    path = calibration_file(camera)
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(
        {
            "camera": camera,
            "image_width": intrinsics.image_width,
            "image_height": intrinsics.image_height,
            "camera_matrix": intrinsics.camera_matrix.tolist(),
            "distortion": intrinsics.distortion.tolist(),
            "lens": {
                "views": len(saved),
                "rms_error_px": round(result.rms_error_px, 3),
                "horizontal_fov_deg": round(intrinsics.horizontal_fov_degrees, 1),
                "solved_unix_s": round(time.time()),
            },
        }
    )
    # A new lens invalidates a pose solved with the old one.
    data.pop("world_from_camera", None)
    data.pop("placement", None)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    grade = (
        "GOOD"
        if result.rms_error_px < 1.0
        else "OK"
        if result.rms_error_px < 2.0
        else "POOR"
    )
    print(
        f"Lens: {intrinsics.image_width}x{intrinsics.image_height}, "
        f"{intrinsics.horizontal_fov_degrees:.1f} deg wide, reprojection "
        f"{result.rms_error_px:.2f} px ({grade}). Saved {path}"
    )
    print(f"Next: lay the board flat on the table and run `place --camera {camera}`.")


@command_line.command
async def place(
    *,
    camera: CameraOption,
    wrist_camera: Annotated[
        str, Parameter(help="The wrist camera's station name.")
    ] = "wrist",
    square_mm: SquareOption = None,
    wrist_calibration: Path = WRIST_CALIBRATION,
    requested_arm: ArmOption = None,
    seconds: Annotated[
        float | None,
        Parameter(help="Finish by itself after this long (else press Q)."),
    ] = None,
) -> None:
    """Place the scene camera in the robot frame from a board on the table."""
    load_environment()
    path = calibration_file(camera)
    if not path.exists() or "camera_matrix" not in json.loads(path.read_text()):
        raise SystemExit(
            f"No lens for {camera} yet: run `lens --camera {camera}` first."
        )
    data = json.loads(path.read_text())
    scene_lens = _intrinsics(data)
    wrist = WristCameraCalibration.load(wrist_calibration)
    finder = BoardFinder(_board_spec(square_mm))
    auto = AutoCapture(hold_seconds=1.0, min_rotation_deg=10.0, min_translation_mm=30.0)
    samples: list[NDArray[np.float64]] = []
    board_heights: list[float] = []
    scene_errors: list[float] = []
    print("Lay the board flat on the table where the scene camera sees it, and")
    print("don't touch it. Hold the arm still with the wrist camera seeing the")
    print(f"board, in {PLACE_MIN_SAMPLES}-6 different poses. Q: finish.")
    async with StationClient() as station:
        started = time.time()
        last_status = 0.0
        arm = await station.resolve_arm_name(requested_arm)
        try:
            while True:
                frame = await grab_posed_frame(station, arm, wrist_camera)
                raw = decode_jpeg((await station.camera_jpeg(camera)).jpeg)
                scene = _fit(raw, scene_lens)
                in_scene = _find_at_full_size(finder, raw, scene_lens)
                in_wrist = finder.find(frame.image_bgr) if frame else None
                now = time.time()
                ready = auto.ready(frame, now) and in_scene and in_wrist
                lines = [
                    f"scene: {'board' if in_scene else 'NO BOARD'}   "
                    f"wrist: {'board' if in_wrist else 'no board' if frame else 'arm moving'}"
                    f"   samples {len(samples)}"
                ]
                if now - last_status >= 1.0:
                    last_status = now
                    print(
                        f"status: wrist frame {'ok' if frame else 'none'}, held "
                        f"{auto.seconds_held(now):.1f}s, scene corners "
                        f"{in_scene.corner_count if in_scene else 0}, wrist corners "
                        f"{in_wrist.corner_count if in_wrist else 0}, samples {len(samples)}",
                        flush=True,
                    )
                if ready:
                    assert frame is not None
                    assert in_scene
                    assert in_wrist
                    world_from_board = wrist.world_from_camera(
                        frame.tool
                    ) @ _board_pose(wrist.intrinsics, in_wrist)
                    scene_from_board = _board_pose(scene_lens, in_scene)
                    samples.append(world_from_board @ invert(scene_from_board))
                    board_heights.append(float(world_from_board[2, 3]) * 1000)
                    scene_errors.append(
                        reprojection_error_px(scene_lens, in_scene, scene_from_board)
                    )
                    auto.saved(frame)
                    print(
                        f"Sample {len(samples)}: board origin at "
                        f"{np.round(world_from_board[:3, 3] * 1000).astype(int).tolist()} mm"
                    )
                preview = draw_detection(scene, in_scene) if in_scene else scene
                _show(preview, lines, (0, 200, 0) if in_scene else (0, 0, 255))
                if seconds is not None and time.time() - started > seconds:
                    break
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()
    if len(samples) < PLACE_MIN_SAMPLES:
        print(f"Only {len(samples)} samples; need {PLACE_MIN_SAMPLES}+. Run it again.")
        return
    all_samples = list(samples)
    samples, board_heights, dropped = _drop_outliers(samples, board_heights)
    if dropped:
        print(f"Dropped {len(dropped)} outlier sample(s): {[i + 1 for i in dropped]}")
    world_from_camera = _average_pose(samples)
    spread_mm = max(
        float(np.linalg.norm(s[:3, 3] - world_from_camera[:3, 3])) * 1000
        for s in samples
    )
    spread_deg = max(
        rotation_angle_degrees(s[:3, :3], world_from_camera[:3, :3]) for s in samples
    )
    data["world_from_camera"] = world_from_camera.tolist()
    data["placement"] = {
        "samples": len(samples),
        "dropped_samples": [i + 1 for i in dropped],
        "all_samples_world_from_camera": [x.tolist() for x in all_samples],
        "camera_position_mm": np.round(world_from_camera[:3, 3] * 1000)
        .astype(int)
        .tolist(),
        "spread_mm": round(spread_mm, 1),
        "spread_deg": round(spread_deg, 2),
        "board_height_mm": [round(h, 1) for h in board_heights],
        "scene_reprojection_px": round(float(np.mean(scene_errors)), 2),
        "solved_unix_s": round(time.time()),
    }
    path.write_text(json.dumps(data, indent=2))
    print()
    print(f"Scene camera at {data['placement']['camera_position_mm']} mm (robot frame)")
    print(f"Spread between samples: {spread_mm:.0f} mm, {spread_deg:.1f} deg")
    print(
        f"Board height seen by the wrist camera: {[round(h) for h in board_heights]} mm"
    )
    if spread_mm > 15 or spread_deg > 1.5:
        print("POOR: the samples disagree. Check the board didn't move, then redo.")
    if max(abs(h) for h in board_heights) > BOARD_ON_TABLE_MM:
        print("Check: the board should be at table height (0 mm); the wrist")
        print("calibration or the arm's calibration may be off.")
    print(f"Saved {path}. Check it: `check --camera {camera}`.")


@command_line.command
async def check(
    *,
    camera: CameraOption,
    requested_arm: ArmOption = None,
) -> None:
    """Live scene view with the robot's axes, a table grid and the tool point."""
    load_environment()
    data = json.loads(calibration_file(camera).read_text())
    if "world_from_camera" not in data:
        raise SystemExit(f"{camera} has no placement yet: run `place` first.")
    intrinsics = _intrinsics(data)
    camera_from_world = invert(np.array(data["world_from_camera"], dtype=float))
    grid = [
        (np.array([x, y0, 0.0]), np.array([x, y1, 0.0]))
        for x in np.arange(0.0, 0.401, 0.05)
        for y0, y1 in [(-0.25, 0.25)]
    ] + [
        (np.array([0.0, y, 0.0]), np.array([0.4, y, 0.0]))
        for y in np.arange(-0.25, 0.251, 0.05)
    ]
    print("Grid: 5 cm squares on the table. Axes from the robot's base: red +X")
    print("(forward), green +Y (robot's left), blue +Z (up). Magenta: tool point.")
    print("Q: quit")
    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        try:
            while True:
                image = _fit(
                    decode_jpeg((await station.camera_jpeg(camera)).jpeg), intrinsics
                ).copy()

                def pixel(point: NDArray[np.float64]) -> tuple[int, int]:
                    u, v = project_points(
                        intrinsics, camera_from_world, np.array([point])
                    )[0]
                    return round(float(u)), round(float(v))

                for start, end in grid:
                    cv2.line(image, pixel(start), pixel(end), (200, 200, 200), 1)
                origin = np.zeros(3)
                for axis, color in (
                    ((0.1, 0, 0), (0, 0, 255)),
                    ((0, 0.1, 0), (0, 200, 0)),
                    ((0, 0, 0.1), (255, 0, 0)),
                ):
                    cv2.arrowedLine(
                        image, pixel(origin), pixel(np.array(axis)), color, 3
                    )
                tool = tool_pose_of(await station.arm(arm).state())
                if tool is not None:
                    cv2.drawMarker(
                        image,
                        pixel(np.array(tool.position_m)),
                        (255, 0, 255),
                        cv2.MARKER_CROSS,
                        30,
                        2,
                    )
                _show(
                    image,
                    ["Lines should lie on the table; cross on the fingertips"],
                    (0, 200, 0),
                )
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            cv2.destroyAllWindows()


def _drop_outliers(
    samples: list[NDArray[np.float64]], heights: list[float]
) -> tuple[list[NDArray[np.float64]], list[float], list[int]]:
    """Drop the sample furthest from the average while it is far worse than the
    rest (more than OUTLIER_FACTOR times the median distance, and over
    OUTLIER_MIN_MM), keeping PLACE_MIN_SAMPLES. One bad view (the board's
    height read 23 mm off where the others read 0-9) tilted the average 3.7
    degrees; at 66 cm that moves table positions by centimetres."""
    keep = list(range(len(samples)))
    while len(keep) > PLACE_MIN_SAMPLES:
        mean = _average_pose([samples[i] for i in keep])
        # Position, plus the angle as the shift it causes at the table (~0.6 m away).
        distance = [
            float(np.linalg.norm(samples[i][:3, 3] - mean[:3, 3])) * 1000
            + np.radians(rotation_angle_degrees(samples[i][:3, :3], mean[:3, :3])) * 600
            for i in keep
        ]
        worst = int(np.argmax(distance))
        median = float(np.median(distance))
        if distance[worst] < max(OUTLIER_FACTOR * median, OUTLIER_MIN_MM):
            break
        keep.pop(worst)
    dropped = [i for i in range(len(samples)) if i not in keep]
    return [samples[i] for i in keep], [heights[i] for i in keep], dropped


def _board_spec(square_mm: float | None) -> BoardSpec:
    spec = BoardSpec()
    return spec if square_mm is None else spec.with_measured_square(square_mm / 1000)


def _intrinsics(data: dict) -> CameraIntrinsics:
    return CameraIntrinsics(
        image_width=data["image_width"],
        image_height=data["image_height"],
        camera_matrix=np.array(data["camera_matrix"], dtype=float),
        distortion=np.array(data["distortion"], dtype=float),
    )


def _fit(image: NDArray[np.uint8], intrinsics: CameraIntrinsics) -> NDArray[np.uint8]:
    """The frame at the lens's size (LiveKit switches resolution; same shape only)."""
    try:
        return fit_to_size(image, intrinsics.image_width, intrinsics.image_height)
    except ValueError as error:
        raise SystemExit(f"{error}. Turn it back, or run `lens` again.") from None


def _find_at_full_size(
    finder: BoardFinder, raw: NDArray[np.uint8], intrinsics: CameraIntrinsics
) -> BoardDetection | None:
    """Find the board in the frame as sent, then scale its corners to the lens's
    size: shrinking a 960x540 frame to a 640x360 lens first lost corners on a
    board far from the camera (8 found, the minimum)."""
    detection = finder.find(raw)
    if detection is None:
        return None
    scale = intrinsics.image_width / raw.shape[1]
    return BoardDetection(
        corner_ids=detection.corner_ids,
        object_points=detection.object_points,
        image_points=(detection.image_points * scale).astype(np.float32),
    )


def _board_pose(
    intrinsics: CameraIntrinsics, detection: BoardDetection
) -> NDArray[np.float64]:
    """camera_from_board for one detection."""
    _, rotation, translation = cv2.solvePnP(
        detection.object_points,
        detection.image_points,
        intrinsics.camera_matrix,
        intrinsics.distortion,
    )
    return make_transform(rotation_from_rodrigues(rotation), translation.reshape(3))


def _steady(before: BoardDetection, after: BoardDetection) -> bool:
    common, a, b = np.intersect1d(
        before.corner_ids, after.corner_ids, return_indices=True
    )
    if len(common) < 8:
        return False
    moved = np.linalg.norm(before.image_points[a] - after.image_points[b], axis=1)
    return float(moved.mean()) < STEADY_PX


def _new_view(detection: BoardDetection, saved: list[BoardDetection]) -> bool:
    centre = detection.image_points.mean(axis=0)
    size = float(np.ptp(detection.image_points, axis=0).max())
    for other in saved:
        other_centre = other.image_points.mean(axis=0)
        other_size = float(np.ptp(other.image_points, axis=0).max())
        if (
            np.linalg.norm(centre - other_centre) < NEW_VIEW_PX
            and abs(size - other_size) / other_size < NEW_VIEW_SCALE
        ):
            return False
    return True


def _show(
    image: NDArray[np.uint8], lines: list[str], color: tuple[int, int, int]
) -> None:
    annotated = image.copy()
    for row, text in enumerate(lines):
        cv2.putText(
            annotated,
            text,
            (10, 30 + 30 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
    cv2.imshow(WINDOW, annotated)


if __name__ == "__main__":
    command_line()
