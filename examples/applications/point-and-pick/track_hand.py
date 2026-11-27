"""Step 2: the wrist camera follows your hand.

MediaPipe finds your hand in each wrist-camera frame, and the arm turns
shoulder_pan and wrist_flex so the palm moves to the image centre. No other joint
moves, so the tool stays where you put it and the camera only looks around.

Press Q in the preview window to stop. The arm stops and holds on exit.
"""

import asyncio
import time
from typing import Annotated

import cv2
import numpy as np
from calibrate_wrist_camera import CALIBRATION_FILE
from cyclopts import App, Parameter
from numpy.typing import NDArray
from point_and_pick.arm_power import offer_release, power_on
from point_and_pick.camera_aim import (
    PAN,
    WRIST_FLEX,
    AimLimits,
    CameraAimer,
    aim_pixel_at_height,
)
from point_and_pick.hand_detector import Hand, HandDetector, draw_hand
from point_and_pick.hand_follower import HandFollower
from point_and_pick.joint_stream import JointStream, StreamEnded
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.state_history import StateHistory
from point_and_pick.station_frames import decode_jpeg, tool_pose_of
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

WINDOW = "hand tracking"

command_line = App(help=__doc__, version_flags=())


@command_line.default
async def main(
    *,
    camera: Annotated[str, Parameter(help="Name of the station's wrist camera.")],
    max_speed_deg: Annotated[
        float, Parameter(help="Joint speed cap while tracking, degrees per second.")
    ] = 30.0,
    pan_limit_deg: Annotated[
        float, Parameter(help="Largest pan turn from the start pose, either way.")
    ] = 60.0,
    tilt_limit_deg: Annotated[
        float,
        Parameter(help="Largest wrist-flex tilt from the start pose, either way."),
    ] = 35.0,
    hand_at: Annotated[
        float,
        Parameter(
            help="Where to keep the palm, as a fraction of image height from the top. "
            "The gripper fingers cover the bottom of the image."
        ),
    ] = 0.3,
    predict_ms: Annotated[
        float,
        Parameter(
            help="Aim where the hand will be this long after now (Kalman "
            "prediction), covering the arm's own lag. 0 turns prediction off."
        ),
    ] = 150.0,
    dry_run: Annotated[
        bool,
        Parameter(help="Show the moves it would make without powering the arm."),
    ] = False,
    requested_arm: Annotated[
        str | None,
        Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
    ] = None,
) -> None:
    load_environment()
    calibration = WristCameraCalibration.load(CALIBRATION_FILE)
    detector = HandDetector()
    limits = AimLimits(
        pan=np.radians(pan_limit_deg), wrist_flex=np.radians(tilt_limit_deg)
    )
    lookahead_s = predict_ms / 1000

    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        if dry_run:
            await _dry_run(
                station,
                arm,
                camera,
                calibration,
                detector,
                limits,
                lookahead_s,
                hand_at,
            )
            return
        print(
            "With torque off, hold the arm in a 'watch pose': upper arm raised and "
            "forward, wrist well away from the shoulder, camera facing where you "
            "will stand, with room to turn either way."
        )
        # The lease is not held yet, so blocking on the terminal is harmless.
        input("Hold it there and press Enter to power the arm... ")  # noqa: ASYNC250

        history = StateHistory()
        history_task = asyncio.create_task(history.follow(station, arm))
        try:
            async with station.holding_lease(
                "point and pick: hand tracking", required_cameras=[camera]
            ) as lease:
                start = await _power_and_read_pose(station, arm)
                state = await station.arm(arm).state()
                kinematics = ArmKinematics.matching(start, tool_pose_of(state))
                aimer = CameraAimer(
                    calibration,
                    kinematics,
                    start,
                    limits,
                    aim_pixel=aim_pixel_at_height(calibration, hand_at),
                )
                print("Tracking. Move your hand in front of the camera; Q to stop.")
                async with JointStream(
                    station, lease, arm, start, np.radians(max_speed_deg)
                ) as stream:
                    await _track(
                        station,
                        camera,
                        detector,
                        history,
                        aimer,
                        stream,
                        start,
                        lookahead_s,
                    )
        except StreamEnded as ended:
            print(f"Stopped: {ended}")
        finally:
            history_task.cancel()
            detector.close()
            cv2.destroyAllWindows()
            await offer_release(station, arm)


class _NoMotion:
    """Stands in for JointStream in a dry run: goals are shown, never sent."""

    ended: str | None = None

    def set_goal(self, joints: np.ndarray) -> None:
        pass


async def _dry_run(
    station: StationClient,
    arm: str,
    camera: str,
    calibration: WristCameraCalibration,
    detector: HandDetector,
    limits: AimLimits,
    lookahead_s: float,
    hand_at: float,
) -> None:
    state = await station.arm(arm).state()
    start = np.asarray(state.measured_joints)
    kinematics = ArmKinematics.matching(start, tool_pose_of(state))
    aimer = CameraAimer(
        calibration,
        kinematics,
        start,
        limits,
        aim_pixel=aim_pixel_at_height(calibration, hand_at),
    )
    history = StateHistory()
    history_task = asyncio.create_task(history.follow(station, arm))
    print(
        "Dry run: nothing moves. The overlay shows the turn it would make. Q to stop."
    )
    try:
        await _track(
            station, camera, detector, history, aimer, _NoMotion(), start, lookahead_s
        )
    finally:
        history_task.cancel()
        detector.close()
        cv2.destroyAllWindows()


async def _power_and_read_pose(station: StationClient, arm: str) -> np.ndarray:
    await power_on(station, arm)
    return np.asarray((await station.arm(arm).state()).measured_joints)


async def _track(
    station: StationClient,
    camera: str,
    detector: HandDetector,
    history: StateHistory,
    aimer: CameraAimer,
    stream: "JointStream | _NoMotion",
    start: np.ndarray,
    lookahead_s: float,
) -> None:
    last_captured = 0.0
    goal = start
    follower = HandFollower(aimer, stream, lookahead_s)
    while stream.ended is None:
        if history.failure is not None:
            raise RuntimeError("Lost the arm's joint history") from history.failure
        snapshot = await station.camera_jpeg(camera)
        captured = (
            snapshot.captured_at_unix_ns / 1e9
            if snapshot.captured_at_unix_ns is not None
            else snapshot.retrieved_between_unix_seconds[0]
        )
        if captured <= last_captured:
            await asyncio.sleep(0.01)  # same frame as last time
            continue
        last_captured = captured

        image = decode_jpeg(snapshot.jpeg)
        hand = detector.find(image, captured)
        joints_then = history.joints_at(captured)
        predicted_px = None
        if hand is None:
            status = "no hand: holding"
        elif joints_then is None:
            status = "hand, but no arm pose for this frame yet: holding"
        else:
            step = follower.follow(hand, joints_then, captured)
            goal, predicted_px = step.goal, step.predicted_px
            status = (
                f"hand: following, predicting ({step.speed_m_s:.2f} m/s)"
                if lookahead_s > 0
                else "hand: following"
            )
        # Without a new goal the newest one stays in force: the arm holds.

        _show(
            image,
            hand,
            predicted_px,
            aimer.aim_pixel,
            status,
            goal,
            start,
            time.time() - captured,
        )
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            return
    print(f"The station ended the stream: {stream.ended}")


def _show(
    image: NDArray[np.uint8],
    hand: Hand | None,
    predicted_px: tuple[float, float] | None,
    aim_px: tuple[float, float],
    status: str,
    goal: np.ndarray,
    start: np.ndarray,
    frame_age_s: float,
) -> None:
    # Where the palm is kept: above the gripper fingers.
    cv2.drawMarker(
        image,
        (round(aim_px[0]), round(aim_px[1])),
        (255, 255, 255),
        cv2.MARKER_CROSS,
        40,
        1,
    )
    if hand is not None:
        draw_hand(image, hand)
    if predicted_px is not None and all(np.isfinite(predicted_px)):
        # Where the hand is expected to be; the camera aims here.
        center = (round(predicted_px[0]), round(predicted_px[1]))
        cv2.circle(image, center, 18, (0, 220, 255), 3)
    pan = np.degrees(goal[PAN] - start[PAN])
    tilt = np.degrees(goal[WRIST_FLEX] - start[WRIST_FLEX])
    lines = [
        f"{status}   frame age {frame_age_s * 1000:.0f} ms",
        f"pan {pan:+.0f} deg   tilt {tilt:+.0f} deg (from start)   Q: stop",
    ]
    for row, text in enumerate(lines):
        cv2.putText(
            image,
            text,
            (10, 30 + 30 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
    cv2.imshow(WINDOW, image)


if __name__ == "__main__":
    command_line()
