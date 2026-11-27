"""Step 3b: point along a line; the arm searches the line for the object.

1. Hold the arm in a watch pose (upper arm raised and forward, wrist well away
   from the shoulder, camera facing you) and press Enter to power it.
2. Point at something. The camera follows your hand meanwhile (pan and wrist
   flex only), keeping it above the gripper fingers. The pointing line can go
   in any direction: it doesn't have to meet the table.
3. With high detection and tracking confidence, hold the line steady for
   1.5 seconds. It locks, following stops, and the search starts automatically.
4. First the wrist camera pivots upward by 15 degrees. The arm then looks
   along the line: it stays where it is and turns the camera
   (pan and wrist flex) through up to six stops from just past your fingertip
   to where the line meets the table, taking a photo at each with the line
   drawn on it. The line doesn't need to come within the arm's reach. Only if
   turning can't see any of it does the arm move to look poses instead.
5. One vision-model call looks at all the photos and names the first object the
   line runs into. The arm returns to that stop and shows the box (saved under
   runs/).
6. The arm goes straight back to where it last saw your hand and follows it
   again, ready for the next point. Press Q in the camera window to finish.

With --dry-run nothing is powered: it locks the line and plans the sweep.
"""

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from calibrate_wrist_camera import CALIBRATION_FILE
from cyclopts import App, Parameter
from numpy.typing import NDArray
from point_and_pick.arm_power import offer_release, power_on
from point_and_pick.camera_aim import (
    CameraAimer,
    aim_pixel_at_height,
    upward_camera_pivot,
)
from point_and_pick.hand_detector import HandDetector
from point_and_pick.hand_follower import HandFollower
from point_and_pick.joint_stream import JointStream, StreamEnded
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.line_sweep import (
    SweepStop,
    line_length,
    plan_gaze_sweep,
    plan_sweep,
)
from point_and_pick.object_finder import LineAnswer, ObjectFinder, Provider
from point_and_pick.pointing import Ray, pointing_check
from point_and_pick.pointing_lock import RAY_ANGLE_LIMIT_DEG, RAY_ORIGIN_LIMIT_M
from point_and_pick.pointing_view import (
    PointingTracker,
    draw_ray,
    new_frames,
    put_status,
)
from point_and_pick.state_history import StateHistory
from point_and_pick.station_frames import tool_pose_of
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import Lease

CAMERA_WINDOW = "find target: camera"
MAP_WINDOW = "find target: table from above"
RUNS_DIRECTORY = Path(__file__).resolve().parent / "runs"
HAND_CONFIDENCE = 0.85
STABLE_SECONDS = 1.5
MAX_FRAME_GAP_SECONDS = 0.5
SETTLE_SECONDS = 0.3

command_line = App(help=__doc__, version_flags=())


@dataclass(frozen=True)
class Settings:
    camera: str
    move_speed_rad_s: float
    follow: bool
    follow_speed_rad_s: float
    lookahead_s: float
    hand_at: float


@dataclass(frozen=True)
class SweepPhoto:
    stop: SweepStop
    image: NDArray[np.uint8]
    """As captured, without drawing."""
    with_line: NDArray[np.uint8]
    """With the pointing line drawn, as sent to the model."""


class Cancelled(Exception):
    """The user pressed Q."""


@command_line.default
async def main(
    *,
    camera: Annotated[str, Parameter(help="Name of the station's wrist camera.")],
    provider: Annotated[
        Provider, Parameter(help="Vision model provider for the box.")
    ] = "openai",
    model: Annotated[
        str | None, Parameter(help="Model ID. Defaults to the provider's default.")
    ] = None,
    max_speed_deg: Annotated[
        float, Parameter(help="Joint speed cap for sweep moves, degrees per second.")
    ] = 30.0,
    follow: Annotated[
        bool,
        Parameter(
            negative="--no-follow",
            help="Turn the camera to keep your hand in view while you point.",
        ),
    ] = True,
    follow_speed_deg: Annotated[
        float, Parameter(help="Joint speed cap while following, degrees per second.")
    ] = 60.0,
    hand_at: Annotated[
        float,
        Parameter(
            help="Where to keep the palm, as a fraction of image height from the top. "
            "The gripper fingers cover the bottom of the image."
        ),
    ] = 0.3,
    predict_ms: Annotated[
        float,
        Parameter(help="How far ahead the hand-following aims (0: no prediction)."),
    ] = 150.0,
    dry_run: Annotated[
        bool,
        Parameter(help="Lock the line and plan the sweep without powering the arm."),
    ] = False,
    requested_arm: Annotated[
        str | None,
        Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
    ] = None,
) -> None:
    load_environment()
    calibration = WristCameraCalibration.load(CALIBRATION_FILE)
    detector = HandDetector(min_confidence=HAND_CONFIDENCE)
    finder = ObjectFinder(provider, model)
    settings = Settings(
        camera=camera,
        move_speed_rad_s=float(np.radians(max_speed_deg)),
        follow=follow,
        follow_speed_rad_s=float(np.radians(follow_speed_deg)),
        lookahead_s=predict_ms / 1000,
        hand_at=hand_at,
    )

    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        history = StateHistory()
        history_task = asyncio.create_task(history.follow(station, arm))
        try:
            if dry_run:
                await _dry_run(station, arm, calibration, detector, history, settings)
                return
            print(
                "With torque off, hold the arm in a watch pose: upper arm raised and "
                "forward, wrist well away from the shoulder, camera facing where you "
                "will stand and point."
            )
            input("Hold it there and press Enter to power the arm... ")  # noqa: ASYNC250
            await _powered_run(
                station, arm, calibration, detector, history, finder, settings
            )
        finally:
            history_task.cancel()
            detector.close()
            cv2.destroyAllWindows()


async def _dry_run(
    station: StationClient,
    arm: str,
    calibration: WristCameraCalibration,
    detector: HandDetector,
    history: StateHistory,
    settings: Settings,
) -> None:
    tracker = await _tracker(station, arm, calibration, detector, history)
    print("Dry run: nothing moves. Point along a line. Q to cancel.")
    try:
        ray = await _lock_line(station, settings.camera, tracker, None)
    except Cancelled:
        return
    _print_line(ray)
    current = np.asarray((await station.arm(arm).state()).measured_joints)
    raised = upward_camera_pivot(calibration, tracker.kinematics, current)
    print("Before the sweep: pivot the wrist camera upward by 15 deg.")
    stops = await _plan_stops(station, arm, tracker, calibration, ray, raised)
    _print_stops(stops)


async def _powered_run(
    station: StationClient,
    arm: str,
    calibration: WristCameraCalibration,
    detector: HandDetector,
    history: StateHistory,
    finder: ObjectFinder,
    settings: Settings,
) -> None:
    try:
        async with station.holding_lease(
            "point and pick: find target", required_cameras=[settings.camera]
        ) as lease:
            await power_on(station, arm)
            while True:
                try:
                    await _one_search(
                        station,
                        lease,
                        arm,
                        calibration,
                        detector,
                        history,
                        finder,
                        settings,
                    )
                except Cancelled:
                    break
                print("Point again, or press Q in the camera window to finish.")
    except StreamEnded as ended:
        print(f"Stopped: {ended}")
    finally:
        await offer_release(station, arm)


async def _one_search(
    station: StationClient,
    lease: Lease,
    arm: str,
    calibration: WristCameraCalibration,
    detector: HandDetector,
    history: StateHistory,
    finder: ObjectFinder,
    settings: Settings,
) -> None:
    tracker = await _tracker(station, arm, calibration, detector, history)
    print("Point steadily for 1.5 seconds to start the search. Q to finish.")
    if settings.follow:
        start = np.asarray((await station.arm(arm).state()).measured_joints)
        aimer = CameraAimer(
            calibration,
            tracker.kinematics,
            start,
            aim_pixel=aim_pixel_at_height(calibration, settings.hand_at),
        )
        async with JointStream(
            station, lease, arm, start, settings.follow_speed_rad_s
        ) as stream:
            follower = HandFollower(aimer, stream, settings.lookahead_s)
            ray = await _lock_line(station, settings.camera, tracker, follower)
        # Leaving the stream stopped the arm: it holds where it last saw the hand.
    else:
        ray = await _lock_line(station, settings.camera, tracker, None)
    hand_pose = list((await station.arm(arm).state()).measured_joints)
    _print_line(ray)

    raised = upward_camera_pivot(calibration, tracker.kinematics, np.asarray(hand_pose))
    if not await _move(
        lease, arm, raised.tolist(), settings, "pivot camera upward by 15 deg"
    ):
        raise StreamEnded("The upward camera pivot did not complete as requested")
    await _settled_frame(station, settings.camera, history)
    stops = await _plan_stops(station, arm, tracker, calibration, ray)
    _print_stops(stops)
    if stops:
        photos = await _sweep(
            station, lease, arm, calibration, history, tracker, ray, stops, settings
        )
        if photos:
            print(
                f"Asking {finder.provider} ({finder.model}) about {len(photos)} photos..."
            )
            answer = await finder.find_along_line([photo.with_line for photo in photos])
            if answer.found is not None and answer.image_index != len(photos) - 1:
                best = photos[answer.image_index]
                await _move(
                    lease, arm, best.stop.plan.joints, settings, "back to the object"
                )
            _report(photos, answer)

    # Straight back to where the hand was last seen, ready for the next point.
    await _move(lease, arm, hand_pose, settings, "back to where it last saw your hand")


async def _plan_stops(
    station: StationClient,
    arm: str,
    tracker: PointingTracker,
    calibration: WristCameraCalibration,
    ray: Ray,
    current: np.ndarray | None = None,
) -> list[SweepStop]:
    """Look along the line by turning the camera; travel only if that sees nothing."""
    if current is None:
        current = np.asarray((await station.arm(arm).state()).measured_joints)
    stops = plan_gaze_sweep(tracker.kinematics, calibration, ray, current)
    if stops:
        return stops
    print("Turning the camera can't see along that line; trying look poses instead.")
    return await plan_sweep(station, arm, tracker.kinematics, calibration, ray)


async def _tracker(
    station: StationClient,
    arm: str,
    calibration: WristCameraCalibration,
    detector: HandDetector,
    history: StateHistory,
) -> PointingTracker:
    state = await station.arm(arm).state()
    kinematics = ArmKinematics.matching(state.measured_joints, tool_pose_of(state))
    return PointingTracker(calibration, kinematics, history, detector)


async def _lock_line(
    station: StationClient,
    camera: str,
    tracker: PointingTracker,
    follower: HandFollower | None,
) -> Ray:
    tracker.ray_lock.reset()
    stable_since: float | None = None
    stable_ray: Ray | None = None
    previous_capture: float | None = None
    async for image, captured in new_frames(station, camera):
        if previous_capture is not None and (
            captured - previous_capture > MAX_FRAME_GAP_SECONDS
        ):
            tracker.ray_lock.reset()
            stable_since = stable_ray = None
        previous_capture = captured
        frame = tracker.process(image, captured)
        if follower is not None:
            if follower.stopped_reason is not None:
                raise StreamEnded(follower.stopped_reason)
            if frame.hand is not None and frame.joints is not None:
                follower.follow(frame.hand, frame.joints, captured)
        candidate = frame.locked_ray
        if frame.hand is None or not pointing_check(frame.hand)[0]:
            tracker.ray_lock.reset()
            candidate = None
        if candidate is None:
            stable_since = stable_ray = None
        elif stable_ray is None or (
            np.linalg.norm(candidate.origin - stable_ray.origin) > RAY_ORIGIN_LIMIT_M
            or np.degrees(
                np.arccos(np.clip(candidate.direction @ stable_ray.direction, -1, 1))
            )
            > RAY_ANGLE_LIMIT_DEG
        ):
            stable_since, stable_ray = captured, candidate
        held = 0.0 if stable_since is None else captured - stable_since
        tracker.annotate(image, frame)
        status = "pointing" if frame.ray is not None else frame.status
        put_status(
            image, f"{status}   steady: {held:.1f}/{STABLE_SECONDS:.1f} s   Q: finish"
        )
        cv2.imshow(CAMERA_WINDOW, image)
        cv2.imshow(MAP_WINDOW, tracker.table_map(frame, None))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise Cancelled
        if candidate is not None and held >= STABLE_SECONDS:
            return candidate
    raise Cancelled


async def _sweep(
    station: StationClient,
    lease: Lease,
    arm: str,
    calibration: WristCameraCalibration,
    history: StateHistory,
    tracker: PointingTracker,
    ray: Ray,
    stops: list[SweepStop],
    settings: Settings,
) -> list[SweepPhoto]:
    photos: list[SweepPhoto] = []
    line_end = ray.origin + line_length(ray) * ray.direction
    for number, stop in enumerate(stops, start=1):
        label = (
            f"stop {number}/{len(stops)}, {stop.distance_m * 100:.0f} cm along the line"
        )
        if not await _move(lease, arm, stop.plan.joints, settings, label):
            break
        image, joints = await _settled_frame(station, settings.camera, history)
        world_from_camera = (
            tracker.kinematics.world_from_tool(joints) @ calibration.tool_from_camera
        )
        with_line = image.copy()
        draw_ray(with_line, calibration, world_from_camera, ray, line_end)
        photos.append(SweepPhoto(stop, image, with_line))
        shown = with_line.copy()
        put_status(shown, label)
        cv2.imshow(CAMERA_WINDOW, shown)
        cv2.waitKey(1)
    return photos


async def _settled_frame(
    station: StationClient, camera: str, history: StateHistory
) -> tuple[NDArray[np.uint8], np.ndarray]:
    settled_at = time.time() + SETTLE_SECONDS
    async for image, captured in new_frames(station, camera):
        joints = history.joints_at(captured)
        if captured >= settled_at and joints is not None:
            return image, joints
    raise RuntimeError("The camera stopped delivering frames")


async def _move(
    lease: Lease, arm: str, joints: list[float], settings: Settings, label: str
) -> bool:
    print(f"Moving: {label}")
    result = await lease.arm(arm).move_to_joints(
        joints, max_joint_speed=settings.move_speed_rad_s
    )
    if not result.completed or result.was_limited:
        print(f"  the move did not complete: {result.outcome} {result.detail}")
    return result.completed and not result.was_limited


def _print_line(ray: Ray) -> None:
    origin = np.round(ray.origin * 1000).astype(int)
    direction = np.round(ray.direction, 2)
    print(f"Line locked: from fingertip {origin} mm, direction {direction}")


def _print_stops(stops: list[SweepStop]) -> None:
    if not stops:
        print(
            "The camera can't see along that line from here, even by moving. "
            "Point so the line passes in front of the camera."
        )
        return
    print(f"Sweep plan: {len(stops)} stops")
    for stop in stops:
        x, y, z = stop.point_m * 1000
        print(
            f"  {stop.distance_m * 100:3.0f} cm along: looking at "
            f"({x:+.0f}, {y:+.0f}, {z:+.0f}) mm from {stop.plan.description}"
        )


def _report(photos: list[SweepPhoto], answer: LineAnswer) -> None:
    RUNS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stem = RUNS_DIRECTORY / time.strftime("%Y%m%d-%H%M%S")
    for index, photo in enumerate(photos):
        cv2.imwrite(f"{stem}-stop{index}.jpg", photo.with_line)
    if answer.found is not None:
        photo = photos[answer.image_index]
        shown = photo.image.copy()
        x1, y1, x2, y2 = answer.found.box_px
        cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 3)
        put_status(shown, f"{answer.found.label}   ({answer.seconds:.1f} s)")
        cv2.imwrite(f"{stem}-result.jpg", shown)
        cv2.imshow(CAMERA_WINDOW, shown)
        cv2.waitKey(1)
        print(
            f"Found: {answer.found.label} at stop {answer.image_index + 1}, "
            f"box {answer.found.box_px} ({answer.seconds:.1f} s)"
        )
    else:
        print(f"Nothing found along the line: {answer.reason} ({answer.seconds:.1f} s)")
    Path(f"{stem}.json").write_text(
        json.dumps(
            {
                "stops": [
                    {
                        "distance_m": photo.stop.distance_m,
                        "point_m": photo.stop.point_m.tolist(),
                        "pose": photo.stop.plan.description,
                    }
                    for photo in photos
                ],
                "image_index": answer.image_index,
                "found": None if answer.found is None else answer.found.__dict__,
                "reason": answer.reason,
                "seconds": answer.seconds,
                "model_answer": answer.raw,
            },
            indent=2,
        )
    )
    print(f"Saved {stem}-*.jpg")


if __name__ == "__main__":
    command_line()
