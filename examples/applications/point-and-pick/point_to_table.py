"""Step 3a: point at the table with your index finger and see where it lands.

Nothing moves. Hold or power the arm so the wrist camera sees your hand, then
point at a spot on the table. The camera view shows the pointing ray; a top-down
map shows the robot base, the camera, your fingertip and the table point. After
the point holds steady for a moment it locks and is printed in robot
coordinates (millimetres, +X forward from the base, +Y to the robot's left).

Check accuracy by pointing at something whose position you know.
"""

import asyncio
from typing import Annotated

import cv2
import numpy as np
from calibrate_wrist_camera import CALIBRATION_FILE
from cyclopts import App, Parameter
from numpy.typing import NDArray
from point_and_pick.hand_detector import HandDetector
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.pointing_view import PointingTracker, new_frames, put_status
from point_and_pick.state_history import StateHistory
from point_and_pick.station_frames import tool_pose_of
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment

CAMERA_WINDOW = "pointing: camera"
MAP_WINDOW = "pointing: table from above"

command_line = App(help=__doc__, version_flags=())


@command_line.default
async def main(
    *,
    camera: Annotated[str, Parameter(help="Name of the station's wrist camera.")],
    table_height_mm: Annotated[
        float,
        Parameter(help="Height above the table plane to intersect (object tops)."),
    ] = 0.0,
    requested_arm: Annotated[
        str | None,
        Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
    ] = None,
) -> None:
    load_environment()
    calibration = WristCameraCalibration.load(CALIBRATION_FILE)
    detector = HandDetector()
    last_locked: NDArray[np.float64] | None = None

    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        state = await station.arm(arm).state()
        kinematics = ArmKinematics.matching(state.measured_joints, tool_pose_of(state))
        history = StateHistory()
        history_task = asyncio.create_task(history.follow(station, arm))
        tracker = PointingTracker(
            calibration, kinematics, history, detector, table_height_mm / 1000
        )
        print("Point at the table with your index finger. Q to quit.")
        try:
            async for image, captured in new_frames(station, camera):
                frame = tracker.process(image, captured)
                if frame.locked is not None and (
                    last_locked is None
                    or np.linalg.norm(frame.locked - last_locked) > 0.03
                ):
                    last_locked = frame.locked
                    x, y, _ = frame.locked * 1000
                    print(
                        f"Locked: X {x:+.0f} mm, Y {y:+.0f} mm "
                        f"({np.hypot(x, y):.0f} mm from the base)"
                    )
                tracker.annotate(image, frame)
                progress = (
                    "LOCKED"
                    if frame.locked is not None
                    else f"{tracker.lock.progress:.0%}"
                )
                put_status(image, f"{frame.status}   hold: {progress}   Q: quit")
                cv2.imshow(CAMERA_WINDOW, image)
                cv2.imshow(MAP_WINDOW, tracker.table_map(frame, last_locked))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
        finally:
            history_task.cancel()
            detector.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    command_line()
