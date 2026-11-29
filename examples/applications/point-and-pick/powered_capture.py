"""Wrist-camera calibration views from powered poses (the arm holds itself still).

Moves the arm through varied poses aimed at the ChArUco board on the table, waits
until it is still, and saves each view that shows enough of the board into a
calibration session that `calibrate_wrist_camera.py solve` reads. Hand-held views
were too noisy on this arm (see HANDOFF.md), hence powered poses.

Every pose is previewed first; moves run at 0.5 rad/s and stop on any refusal,
limit or trip. Ctrl+C stops the arm (it holds its pose).

    PYTHONPATH=. uv run ... python powered_capture.py --board-x 0.27 --board-y -0.04
"""

import argparse
import asyncio
import itertools
import math
import random
import time

import numpy as np
from calibrate_wrist_camera import SESSIONS_DIRECTORY
from point_and_pick.calibration_solve import MINIMUM_VIEWS
from point_and_pick.capture_session import CaptureSession
from point_and_pick.charuco_board import BoardFinder, BoardSpec
from point_and_pick.station_frames import grab_posed_frame

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
)

SPEED = 0.5
SETTLE_S = 1.2
MIN_CORNERS = 8


def joint_offsets() -> list[tuple[str, list[float]]]:
    """Joint-space variations around the base pose: a 5-joint arm can only tilt the jaws
    in the vertical plane through the base, so vary pan, flex (tilt), roll and reach."""
    combos = list(
        itertools.product((-12, 0, 12), (-25, -12, 0, 8), (-40, 0, 40), (0, 1))
    )
    picked = sorted(
        random.Random(0).sample(combos, 24)
    )  # 24 of 72, every roll and tilt represented
    out = []
    for pan, flex, roll, reach in picked:
        lift, elbow = (-8, 8) if reach else (0, 0)
        name = f"pan{pan:+} flex{flex:+} roll{roll:+} reach{reach}"
        out.append((name, [math.radians(v) for v in (pan, lift, elbow, flex, roll)]))
    return out


async def base_joints(
    station: StationClient, arm: str, board: np.ndarray
) -> np.ndarray:
    target = [
        float(board[0] - 0.07),
        float(board[1]),
        0.085,
    ]  # jaws-down tops out near 0.09 m
    preview = await station.arm(arm).preview_pose(
        target,
        GraspOrientation(approach=NamedApproach.down, jaw_yaw_radians=math.pi / 2),
    )
    pose = getattr(getattr(preview, "outcome", None), "pose", None)
    if pose is None or not getattr(
        getattr(preview, "outcome", None), "within_tolerance", False
    ):
        raise SystemExit(
            f"base pose {np.round(np.array(target) * 1000)} mm not reachable: {preview}"
        )
    return np.array(pose.joints[:5])


async def main(args: argparse.Namespace) -> None:
    board = np.array([args.board_x, args.board_y, 0.0])
    finder = BoardFinder(BoardSpec())
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        state = await station.arm(arm).state()
        if state.active_trip or state.mode != ArmMode.holding:
            raise SystemExit(
                f"arm must be enabled and holding without a trip ({state.mode}, {state.active_trip})"
            )
        if args.replay:
            # Same physical poses as an earlier session; joint readings shift only by
            # the zero corrections applied since (setup.toml offsets).
            replayed = CaptureSession.load(SESSIONS_DIRECTORY / args.replay)
            shift = np.array([0, 0, 0, args.flex_shift, 0])
            plan = [
                (f"replay {v.image_file}", np.array(v.joints_rad[:5]) + shift)
                for v in replayed.views
            ]
            # extra roll variety around the same poses
            plan += [
                (
                    f"replay {v.image_file} roll{r:+}",
                    np.array(v.joints_rad[:5]) + shift + [0, 0, 0, 0, math.radians(r)],
                )
                for v, r in zip(replayed.views[::3], itertools.cycle((-35, 35)))
            ]
        else:
            base = await base_joints(station, arm, board)
            print("base joints deg", np.round(np.degrees(base), 1))
            plan = [(name, base + np.array(offset)) for name, offset in joint_offsets()]
        if args.dry_run:
            for name, joints in plan:
                print(f"  {name:32} {np.round(np.degrees(joints), 1)}")
            print(
                f"{len(plan)} poses; the station checks each move (collision, table, limits)"
            )
            return
        session = CaptureSession.start(SESSIONS_DIRECTORY, arm, "wrist", BoardSpec())
        print(f"saving views to {session.directory}")
        async with station.holding_lease("powered calibration capture") as lease:
            for name, joints in plan:
                gripper = (await station.arm(arm).state()).measured_joints
                target = [float(v) for v in joints] + list(
                    gripper[5:]
                )  # keep any extra joints as they are
                result = await lease.arm(arm).move_to_joints(
                    target[: len(gripper)], max_joint_speed=SPEED
                )
                if result.outcome.value in ("tripped", "faulted", "interrupted"):
                    raise SystemExit(
                        f"{name}: {result.outcome} {result.detail}; stopping"
                    )
                if not result.completed:
                    print(f"  skip {name}: {result.outcome} {result.detail}")
                    continue
                arrived = time.time()
                await asyncio.sleep(SETTLE_S)
                frame = await grab_posed_frame(station, arm, "wrist")
                if frame is None or frame.captured_unix_s < arrived + 0.3:
                    print(f"  skip {name}: arm not still / stale frame")
                    continue
                detection = finder.find(frame.image_bgr)
                corners = detection.corner_count if detection else 0
                if corners < MIN_CORNERS:
                    print(f"  skip {name}: board not seen ({corners} corners)")
                    continue
                view = session.add(frame)
                print(
                    f"  saved {view.image_file} at {name}: {corners} corners",
                    flush=True,
                )
            await lease.arm(arm).move_to_joints(
                [float(v) for v in plan[0][1]], max_joint_speed=SPEED
            )
        print(f"{len(session.views)} views saved (need {MINIMUM_VIEWS}+)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--board-x", type=float, default=0.27)
    parser.add_argument("--board-y", type=float, default=-0.04)
    parser.add_argument(
        "--dry-run", action="store_true", help="preview every pose; no motion"
    )
    parser.add_argument("--replay", help="session folder name whose poses to repeat")
    parser.add_argument(
        "--flex-shift",
        type=float,
        default=0.0,
        help="rad added to wrist_flex readings of the replayed session",
    )
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:

        async def stop() -> None:
            async with StationClient() as station:
                await station.arm(await station.resolve_arm_name(None)).stop()

        asyncio.run(stop())
        print("\ninterrupted: arm stopped and holding")
