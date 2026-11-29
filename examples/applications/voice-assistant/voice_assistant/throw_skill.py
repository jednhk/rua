"""Calibrated dynamic throwing skill for SO-101 arms on RUA.

Can be invoked in two ways:
1. By the Astra arm-control harness (`_AstraRobotTools`) via the `throw_held_object`
   tool after Astra visually locates and grasps an object.
2. Directly from the CLI (`python -m voice_assistant.throw_skill ...`) for standalone
   calibration and testing.

All built-in throw profiles keep `elbow_flex` stationary away from `-0.15 rad` to avoid
mechanical gear skipping on that joint while delivering smooth, repeatable launches.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.station_client import Arm, Lease

THROW_HELD_OBJECT_TOOL = "throw_held_object"
ThrowStyle = Literal["sidearm", "wrist_flick", "overhand_2j"]

# Calibrated safe joint bounds with margin for SO-101
PAN_MIN_RAD = -1.65
PAN_MAX_RAD = 1.85

# Camera-on-top lateral roll (+1.57 rad) for upright/in-plane motions; side roll (0.0)
# for sidearm horizontal throws so jaws open vertically without clipping the object.
CAMERA_TOP_ROLL = 1.57
SIDEARM_ROLL = 0.0

# Safe forward-looking pose (camera on top, elbow locked at +0.30) to inspect landing.
LOOK_FORWARD_JOINTS: tuple[float, float, float, float, float] = (
    0.0,
    -0.55,
    0.30,
    0.95,
    CAMERA_TOP_ROLL,
)
HANDOFF_JOINTS: tuple[float, float, float, float, float] = (
    0.0,
    -0.15,
    0.25,
    0.35,
    SIDEARM_ROLL,
)
# Table-level pickup pose (tip at x~26cm, z~2.0cm) keeping elbow_flex locked at +0.25
# and wrist_roll at 0.0 so pickup -> lift -> sidearm throw never moves elbow_flex.
TABLE_PICKUP_JOINTS: tuple[float, float, float, float, float] = (
    0.0,
    0.14,
    0.25,
    1.00,
    SIDEARM_ROLL,
)
TABLE_LIFT_JOINTS: tuple[float, float, float, float, float] = (
    0.0,
    -0.15,
    0.25,
    0.90,
    SIDEARM_ROLL,
)


class ThrowHeldObjectArguments(BaseModel):
    """Arguments accepted by the `throw_held_object` arm skill tool."""

    model_config = ConfigDict(extra="forbid")

    heading_deg: float = Field(
        default=0.0,
        ge=-35.0,
        le=35.0,
        description=(
            "Target throw direction in degrees relative to straight ahead (+X). "
            "0 = straight ahead, positive = left (+Y), negative = right (-Y)."
        ),
    )
    distance_cm: float = Field(
        default=48.0,
        ge=30.0,
        le=95.0,
        description=(
            "Target landing distance in cm from the arm base. "
            "Sidearm covers ~38-55 cm cleanly; use overhand_2j for ~65-95 cm."
        ),
    )
    style: ThrowStyle = Field(
        default="sidearm",
        description=(
            "Throwing motion style. ALWAYS use 'sidearm' (default, live-calibrated for "
            "~40-55 cm with zero backswing) for all normal throws and tosses. "
            "Do NOT choose 'wrist_flick' or 'overhand_2j' unless the user explicitly "
            "asks for a wrist flick or overhand throw."
        ),
    )
    release_offset_ms: float = Field(
        default=0.0,
        ge=-80.0,
        le=80.0,
        description=(
            "Optional fine adjustment to mid-swing gripper release timing in ms. "
            "For sidearm, positive delays release (aims slightly left), negative aims right."
        ),
    )


@dataclass(frozen=True)
class ThrowProfile:
    """Hardcoded, servo-constrained joint trajectory + timed gripper release."""

    style: ThrowStyle
    heading_deg: float
    distance_cm: float
    windup: tuple[float, float, float, float, float]
    follow_through: tuple[float, float, float, float, float]
    swing_speed: float
    swing_acceleration: float
    swing_jerk: float
    release_delay_s: float
    release_opening: float = 1.0
    release_gripper_speed: float = 5.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def plan_throw(
    heading_deg: float = 0.0,
    distance_cm: float = 48.0,
    *,
    style: ThrowStyle = "sidearm",
    release_offset_ms: float = 0.0,
    max_station_speed: float = 5.0,
    max_station_acceleration: float = 30.0,
) -> ThrowProfile:
    """Compute a calibrated, servo-constrained ThrowProfile from target aim & distance."""
    heading_deg = _clamp(heading_deg, -35.0, 35.0)
    distance_cm = _clamp(distance_cm, 30.0, 95.0)
    release_offset_ms = _clamp(release_offset_ms, -80.0, 80.0)
    gripper_speed = min(5.0, max_station_speed)

    # On SO-101 URDF, negative shoulder_pan turns LEFT (+Y), positive turns RIGHT (-Y).
    heading_pan_shift = -math.radians(heading_deg)

    if style == "sidearm":
        # Live-calibrated Sidearm #3 (pan + shoulder_lift + wrist_flex, elbow locked +0.25):
        # At speed=4.0, accel=17.0, pan +1.76 -> -0.09, release=230ms lands ~48cm dead-center.
        # At speed=4.6, accel=21.0, release=215ms lands ~50-53cm.
        desired_pan_start = 1.76 + heading_pan_shift
        pan_start = _clamp(desired_pan_start, 0.80, PAN_MAX_RAD)
        # If heading requested further right than PAN_MAX_RAD, compensate via earlier release.
        clipped_pan_rad = desired_pan_start - pan_start
        pan_end = _clamp(pan_start - 1.85, PAN_MIN_RAD, 0.50)

        frac = _clamp((distance_cm - 38.0) / 16.0, 0.0, 1.0)
        raw_speed = 3.4 + frac * 1.2  # 3.4 -> 4.6 rad/s
        swing_speed = min(raw_speed, max_station_speed)
        swing_accel = min(14.0 + frac * 7.0, max_station_acceleration)  # 14 -> 21 rad/s^2

        # Interpolate calibrated release lead time: 255ms @ 3.4, 230ms @ 4.0, 212ms @ 4.6
        base_release_ms = 230.0 - (swing_speed - 4.0) * 30.0
        # Earlier release (~15ms per 0.1 rad clipped right) if pan_start saturated
        pan_trim_ms = -clipped_pan_rad * 150.0
        release_s = max(0.05, (base_release_ms + pan_trim_ms + release_offset_ms) / 1000.0)

        return ThrowProfile(
            style="sidearm",
            heading_deg=heading_deg,
            distance_cm=distance_cm,
            windup=(round(pan_start, 4), 0.05, 0.25, 1.05, SIDEARM_ROLL),
            follow_through=(round(pan_end, 4), -0.55, 0.25, -0.75, SIDEARM_ROLL),
            swing_speed=round(swing_speed, 3),
            swing_acceleration=round(swing_accel, 2),
            swing_jerk=250.0,
            release_delay_s=round(release_s, 4),
            release_gripper_speed=round(gripper_speed, 3),
        )

    if style == "wrist_flick":
        # Gentle forward-planted pure wrist flick (elbow locked +0.30, shoulder locked +0.05).
        pan = _clamp(heading_pan_shift, PAN_MIN_RAD, PAN_MAX_RAD)
        swing_speed = min(3.1, max_station_speed)
        swing_accel = min(12.0, max_station_acceleration)
        release_s = max(0.05, (360.0 + release_offset_ms) / 1000.0)

        return ThrowProfile(
            style="wrist_flick",
            heading_deg=heading_deg,
            distance_cm=distance_cm,
            windup=(round(pan, 4), 0.05, 0.30, 1.52, CAMERA_TOP_ROLL),
            follow_through=(round(pan, 4), 0.05, 0.30, -1.10, CAMERA_TOP_ROLL),
            swing_speed=round(swing_speed, 3),
            swing_acceleration=round(swing_accel, 2),
            swing_jerk=180.0,
            release_delay_s=round(release_s, 4),
            release_gripper_speed=round(gripper_speed, 3),
        )

    # style == "overhand_2j": long-range straight overhand (shoulder_lift + wrist_flex,
    # elbow locked safely at -0.50 rad away from -0.15, min link height ~16 cm).
    pan = _clamp(heading_pan_shift, PAN_MIN_RAD, PAN_MAX_RAD)
    frac = _clamp((distance_cm - 65.0) / 30.0, 0.0, 1.0)
    swing_speed = min(3.6 + frac * 1.0, max_station_speed)  # 3.6 -> 4.6 rad/s
    swing_accel = min(16.0 + frac * 5.0, max_station_acceleration)
    base_release_ms = 140.0 - (swing_speed - 4.0) * 25.0
    release_s = max(0.03, (base_release_ms + release_offset_ms) / 1000.0)

    return ThrowProfile(
        style="overhand_2j",
        heading_deg=heading_deg,
        distance_cm=distance_cm,
        windup=(round(pan, 4), -1.45, -0.50, -1.45, CAMERA_TOP_ROLL),
        follow_through=(round(pan, 4), 0.35, -0.50, 0.35, CAMERA_TOP_ROLL),
        swing_speed=round(swing_speed, 3),
        swing_acceleration=round(swing_accel, 2),
        swing_jerk=250.0,
        release_delay_s=round(release_s, 4),
        release_gripper_speed=round(gripper_speed, 3),
    )


async def _sample_peaks_until_done(
    arm: Arm, move_task: asyncio.Task[Any]
) -> tuple[list[float], list[float]]:
    peak_speeds = [0.0] * 5
    peak_efforts = [0.0] * 5
    while not move_task.done():
        snap = await arm.state()
        for i, v in enumerate((snap.measured_joint_velocities or ())[:5]):
            peak_speeds[i] = max(peak_speeds[i], abs(float(v)))
        for i, e in enumerate((snap.measured_joint_efforts or ())[:5]):
            peak_efforts[i] = max(peak_efforts[i], abs(float(e)))
        await asyncio.sleep(0.03)
    return peak_speeds, peak_efforts


def _stage_failure(
    stage: str, outcome: str, detail: object, profile: ThrowProfile
) -> dict[str, Any]:
    return {
        "ok": False,
        "stage": stage,
        "outcome": outcome,
        "detail": detail,
        "profile": asdict(profile),
    }


async def execute_throw(
    station: StationClient,
    lease: Lease,
    arm_name: str,
    profile: ThrowProfile,
    *,
    windup_speed: float = 1.0,
    windup_acceleration: float = 7.0,
    hold_before_swing_s: float = 0.30,
    return_to_look_pose: bool = True,
    require_held_object: bool = False,
) -> dict[str, Any]:
    """Execute a planned throw under an active lease and return structured telemetry."""
    arm = station.arm(arm_name)
    leased_arm = lease.arm(arm_name)

    start_state = await arm.state()
    initial_opening = float(start_state.gripper_opening or 0.0)
    if require_held_object and (initial_opening < 0.01 or initial_opening > 0.90):
        return _stage_failure(
            "preflight",
            "no_object_detected",
            (
                f"Gripper opening is {initial_opening:.2f}; securely grasp the object "
                "before calling throw_held_object."
            ),
            profile,
        )

    # If rolling wrist by > 1 rad, lift smoothly in front first so the camera clears links.
    if (
        start_state.measured_joints
        and abs(start_state.measured_joints[4] - profile.windup[4]) > 1.0
    ):
        prep_pose = [
            float(start_state.measured_joints[0]),
            -0.25,
            0.25,
            0.40,
            profile.windup[4],
        ]
        prep_result = await leased_arm.move_to_joints(
            prep_pose,
            max_joint_speed=windup_speed,
            max_joint_acceleration=windup_acceleration,
        )
        if prep_result.outcome != "completed":
            return _stage_failure(
                "prep",
                str(prep_result.outcome),
                getattr(prep_result, "detail", None),
                profile,
            )

    windup_result = await leased_arm.move_to_joints(
        list(profile.windup),
        max_joint_speed=windup_speed,
        max_joint_acceleration=windup_acceleration,
    )
    if windup_result.outcome != "completed":
        return _stage_failure(
            "windup",
            str(windup_result.outcome),
            getattr(windup_result, "detail", None),
            profile,
        )

    await asyncio.sleep(hold_before_swing_s)

    t_start = time.monotonic()

    async def _timed_release() -> tuple[float, float, Any]:
        if profile.release_delay_s > 0:
            await asyncio.sleep(profile.release_delay_s)
        t_cmd = time.monotonic() - t_start
        grip_res = await leased_arm.set_gripper(
            profile.release_opening,
            max_joint_speed=profile.release_gripper_speed,
        )
        t_done = time.monotonic() - t_start
        return t_cmd, t_done, grip_res

    move_task = asyncio.create_task(
        leased_arm.move_to_joints(
            list(profile.follow_through),
            max_joint_speed=profile.swing_speed,
            max_joint_acceleration=profile.swing_acceleration,
            max_joint_jerk=profile.swing_jerk,
        )
    )
    release_task = asyncio.create_task(_timed_release())

    try:
        peak_speeds, peak_efforts = await _sample_peaks_until_done(arm, move_task)
        move_result = await move_task
        if move_result.outcome != "completed" and not release_task.done():
            release_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await release_task
            rel_cmd_s, rel_done_s, rel_outcome = 0.0, 0.0, "cancelled"
        else:
            rel_cmd_s, rel_done_s, rel_result = await release_task
            rel_outcome = str(rel_result.outcome)
    except BaseException:
        for task in (move_task, release_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(move_task, release_task, return_exceptions=True)
        raise

    swing_s = time.monotonic() - t_start

    returned_to_look_pose = False
    if return_to_look_pose and move_result.outcome == "completed":
        await asyncio.sleep(0.30)
        look_result = await leased_arm.move_to_joints(
            list(LOOK_FORWARD_JOINTS),
            max_joint_speed=0.9,
            max_joint_acceleration=6.0,
        )
        returned_to_look_pose = look_result.outcome == "completed"

    final_state = await arm.state()
    return {
        "ok": move_result.outcome == "completed",
        "stage": "swing",
        "outcome": str(move_result.outcome),
        "detail": getattr(move_result, "detail", None),
        "release_outcome": rel_outcome,
        "returned_to_look_pose": returned_to_look_pose,
        "swing_ms": round(swing_s * 1000),
        "release_cmd_ms": round(rel_cmd_s * 1000),
        "release_done_ms": round(rel_done_s * 1000),
        "initial_gripper_opening": round(initial_opening, 3),
        "final_gripper_opening": round(float(final_state.gripper_opening or 0.0), 3),
        "peak_joint_speeds_rad_s": [round(v, 2) for v in peak_speeds],
        "peak_joint_efforts_pct": [round(e, 1) for e in peak_efforts],
        "profile": asdict(profile),
    }


async def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="Standalone SO-101 throwing skill CLI")
    parser.add_argument("--server", default="http://127.0.0.1:8792")
    parser.add_argument("--arm", default=None)
    parser.add_argument(
        "--style", choices=["sidearm", "wrist_flick", "overhand_2j"], default="sidearm"
    )
    parser.add_argument("--heading", type=float, default=0.0)
    parser.add_argument("--distance", type=float, default=48.0)
    parser.add_argument("--release-offset-ms", type=float, default=0.0)
    parser.add_argument(
        "--stage-pickup",
        action="store_true",
        help="Move arm to open table-level pickup pose (elbow locked at +0.25) and exit",
    )
    parser.add_argument(
        "--close-grip",
        action="store_true",
        help="Close gripper on already-placed item before throwing",
    )
    parser.add_argument(
        "--lift-before-throw",
        action="store_true",
        help="Lift cleanly off the table after closing gripper (keeps elbow locked at +0.25)",
    )
    parser.add_argument(
        "--reopen-handoff",
        action="store_true",
        help="Park at open hand-off pose after throwing",
    )
    parser.add_argument(
        "--return-pickup",
        action="store_true",
        help="Return to open table-level pickup pose after throwing",
    )
    args = parser.parse_args()

    async with StationClient(args.server) as station:
        arm_name = await station.resolve_arm_name(args.arm)
        arm = station.arm(arm_name)
        station_state = await station.state()
        if (await arm.state()).mode == ArmMode.disabled:
            await arm.enable()

        async with station.holding_lease("throw-skill-cli") as lease:
            la = lease.arm(arm_name)

            if args.stage_pickup:
                cur = await arm.state()
                if cur.measured_joints and abs(cur.measured_joints[4] - SIDEARM_ROLL) > 1.0:
                    await la.move_to_joints(
                        list(TABLE_LIFT_JOINTS),
                        max_joint_speed=0.9,
                        max_joint_acceleration=6.0,
                    )
                await la.set_gripper(0.95, max_joint_speed=3.5)
                res = await la.move_to_joints(
                    list(TABLE_PICKUP_JOINTS),
                    max_joint_speed=0.8,
                    max_joint_acceleration=5.0,
                )
                print("Staged at TABLE_PICKUP_JOINTS:", res.outcome)
                return

            profile = plan_throw(
                heading_deg=args.heading,
                distance_cm=args.distance,
                style=args.style,
                release_offset_ms=args.release_offset_ms,
                max_station_speed=station_state.max_joint_speed,
            )
            print("Planned profile:", profile)

            if args.close_grip:
                await la.set_gripper(0.05, max_joint_speed=2.5)
                await asyncio.sleep(0.25)

            if args.lift_before_throw:
                lift_res = await la.move_to_joints(
                    list(TABLE_LIFT_JOINTS),
                    max_joint_speed=0.9,
                    max_joint_acceleration=6.0,
                )
                if lift_res.outcome != "completed":
                    print("Lift failed:", lift_res)
                    return

            result = await execute_throw(
                station,
                lease,
                arm_name,
                profile,
                return_to_look_pose=not (args.reopen_handoff or args.return_pickup),
            )
            print("Result:", result)

            if args.reopen_handoff:
                await la.move_to_joints(
                    list(HANDOFF_JOINTS), max_joint_speed=0.9, max_joint_acceleration=6.0
                )
                await la.set_gripper(0.95, max_joint_speed=4.0)
            elif args.return_pickup:
                await la.move_to_joints(
                    list(TABLE_LIFT_JOINTS), max_joint_speed=0.9, max_joint_acceleration=6.0
                )
                await la.set_gripper(0.95, max_joint_speed=4.0)
                await la.move_to_joints(
                    list(TABLE_PICKUP_JOINTS), max_joint_speed=0.8, max_joint_acceleration=5.0
                )


if __name__ == "__main__":
    asyncio.run(_run_cli())
