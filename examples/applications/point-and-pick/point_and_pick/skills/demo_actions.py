"""Interactive demo skills merged from `mintie/point-and-pick-demo` for the GUI & agent.

Brings the interactive real-time capabilities from `demo.py` / `fast_pick.py`
into typed, safety-checked RUA `Skill`s that work in both the MuJoCo simulator
and the physical SO-101:
  - `WaveHi`: raises the wrist camera to look forward, follows a waving hand
    using only `shoulder_pan` and `wrist_flex` (rule R6: never reaches toward
    the person), and returns to the observe pose 2 s after the hand leaves.
  - `PointAtItem`: locates a named object (reusing cached workspace sightings
    with 0 vision calls when fresh), hovers the closed fingertips ~3 cm above
    it to point it out, pauses briefly, and returns to the observe pose.
  - `GiveToHand`: picks up a named object (`auto_pick`: top for short/flat,
    side for tall) and places it gently onto the operator's open palm
    (`PlaceOnHand` at 0.25 rad/s, with a top-down skin-region fallback when
    MediaPipe misses an open palm from straight above).
  - `run_idle_breath`: smooth 25 Hz cosine breathing (`±5 mm` Z, `4.5 s` period)
    via `JointStream` while idle at the observe pose; cancels with zero latency
    as soon as any command arrives.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
import uuid
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PosePreviewCandidate,
    PreviewPose,
    PreviewProjected,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from point_and_pick.camera_aim import AimLimits, CameraAimer, aim_pixel_at_height
from point_and_pick.hand_detector import HandDetector
from point_and_pick.joint_stream import JointStream, StreamEnded
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.object_finder import FINGER_REGION_1280
from point_and_pick.skills.arm import ArmContext, Located, Target
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.drop import _plan_drop
from point_and_pick.skills.grasp import (
    HELD_MIN_OPENING,
    _gripper,
    _measured_opening,
    _recent_sighting,
)
from point_and_pick.skills.handover import PlaceOnHand
from point_and_pick.skills.survey import find_located
from point_and_pick.station_frames import (
    camera_jpeg_with_retry,
    decode_jpeg,
    tool_pose_of,
)
from point_and_pick.workspace import go_high

HI_CANDIDATES: tuple[tuple[tuple[float, float, float], float], ...] = (
    ((0.16, 0.0, 0.20), 70.0),
    ((0.17, 0.0, 0.19), 60.0),
    ((0.18, 0.0, 0.17), 50.0),
    ((0.20, 0.0, 0.15), 40.0),
)
HI_GONE_S = 2.0
HI_STREAM_SPEED_RAD_S = 1.1
POINT_CLEARANCE_M = 0.03
HAND_PLANE_Z_M = 0.035
HAND_WAIT_POLL_S = 0.25
BOB_AMPLITUDE_M = 0.005
BOB_PERIOD_S = 4.5
BOB_STREAM_SPEED_RAD_S = 0.45


def skin_palm_px(image_bgr: NDArray[np.uint8]) -> tuple[float, float] | None:
    """Fallback palm pixel finder in YCrCb space when MediaPipe misses a top-down hand."""
    height, width = image_bgr.shape[:2]
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(
        ycrcb,
        np.array([45, 133, 77], dtype=np.uint8),
        np.array([255, 175, 128], dtype=np.uint8),
    )
    # Mask out the gripper's own soft finger region at the bottom of the wrist frame.
    sx, sy = width / 1280.0, height / 720.0
    fx1 = int(FINGER_REGION_1280[0] * sx)
    fy1 = int(FINGER_REGION_1280[1] * sy)
    fx2 = int(FINGER_REGION_1280[2] * sx)
    fy2 = int(FINGER_REGION_1280[3] * sy)
    mask[max(0, fy1) : min(height, fy2), max(0, fx1) : min(width, fx2)] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    min_area = 0.012 * width * height
    max_area = 0.45 * width * height
    if not (min_area <= area <= max_area):
        return None
    moments = cv2.moments(largest)
    if moments["m00"] <= 1e-3:
        return None
    return (
        float(moments["m10"] / moments["m00"]),
        float(moments["m01"] / moments["m00"]),
    )


def detect_hand_pixel(
    detector: HandDetector | None, image_bgr: NDArray[np.uint8], now_s: float
) -> tuple[tuple[float, float], str] | None:
    """Return `(palm_px, source)` from MediaPipe, falling back to YCrCb skin contour."""
    if detector is not None:
        with contextlib.suppress(Exception):
            hand = detector.find(image_bgr, now_s)
            if hand is not None:
                px = hand.palm_center_px
                return (float(px[0]), float(px[1])), "mediapipe"
    skin = skin_palm_px(image_bgr)
    if skin is not None:
        return skin, "skin"
    return None


class WaveHiInput(SkillInput):
    max_seconds: float = Field(
        18.0,
        ge=3.0,
        le=60.0,
        description="Maximum seconds to watch for a wave before returning to observe.",
    )


class WaveHi(Skill[WaveHiInput]):
    name = "wave_hi"
    description = (
        "Greet the operator: raise the wrist camera to look forward, follow their "
        "waving hand using only shoulder_pan and wrist_flex (never reaching toward "
        "them), and return to the observe pose 2 s after their hand leaves."
    )
    input_model = WaveHiInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: WaveHiInput) -> SkillResult:
        ctx = self._ctx
        watch_joints = await _solve_hi_watch_pose(ctx)
        if watch_joints is not None:
            failed = await ctx.travel(watch_joints)
            if failed is not None:
                return failed
        else:
            failed = await go_high(ctx, keep_turn=True)
            if failed is not None:
                return failed

        state = await ctx.station.arm(ctx.arm).state()
        tool = tool_pose_of(state)
        if tool is None:
            return SkillResult.error("station reported no tool pose for wave_hi")
        start_list = [float(v) for v in state.measured_joints[:5]]
        start_joints = np.asarray(start_list, dtype=float)
        try:
            kinematics = ArmKinematics.matching(start_list, tool)
        except Exception as exc:
            return SkillResult.error(f"could not load SO-101 URDF kinematics: {exc}")

        aimer = CameraAimer(
            ctx.calibration,
            kinematics,
            start_joints,
            limits=AimLimits(pan=math.radians(55), wrist_flex=math.radians(30)),
            gain=0.45,
            target_distance_m=0.45,
            aim_pixel=aim_pixel_at_height(ctx.calibration, 0.40),
        )
        detector: HandDetector | None = None
        with contextlib.suppress(Exception):
            detector = HandDetector()
        try:
            seen_hand, source_used = await _follow_wave_loop(
                ctx, aimer, detector, start_joints, args.max_seconds
            )
        finally:
            if detector is not None:
                detector.close()

        await go_high(ctx, keep_turn=False)
        return SkillResult(
            {
                "stage_reached": "greeted",
                "saw_hand": seen_hand,
                "detector": source_used,
            }
        )


async def _solve_hi_watch_pose(ctx: ArmContext) -> list[float] | None:
    candidates = []
    for (x, y, z), tilt_deg in HI_CANDIDATES:
        rad = math.radians(tilt_deg)
        orient = GraspOrientation(
            approach=ApproachDirection([math.sin(rad), 0.0, -math.cos(rad)]),
            jaw_yaw_radians=math.pi / 2,
        )
        candidates.append(
            PosePreviewCandidate(
                id=str(uuid.uuid4()),
                pose=PreviewPose(position=[x, y, z], orientation=orient),
            )
        )
    resp = await ctx.station.arm(ctx.arm).preview_poses(candidates)
    for res in resp.results:
        ans = res.answer
        if isinstance(ans, PreviewProjected):
            outcome = ans.projection.outcome
            if isinstance(outcome, ProjectedPoseOutcome):
                err = outcome.pose.position_error_meters or 0.0
                if outcome.within_tolerance or err <= 0.008:
                    return [float(v) for v in outcome.pose.joints[:5]]
    return None


async def _follow_wave_loop(
    ctx: ArmContext,
    aimer: CameraAimer,
    detector: HandDetector | None,
    start_joints: NDArray[np.float64],
    max_seconds: float,
) -> tuple[bool, str | None]:
    seen_at: float | None = None
    source_used: str | None = None
    current = start_joints.copy()
    smoothed: NDArray[np.float64] | None = None
    t0 = time.monotonic()
    with contextlib.suppress(StreamEnded):
        async with JointStream(
            ctx.station, ctx.lease, ctx.arm, list(current), HI_STREAM_SPEED_RAD_S
        ) as stream:
            while (time.monotonic() - t0) < max_seconds:
                snap = await camera_jpeg_with_retry(ctx.station, ctx.camera)
                image = decode_jpeg(snap.jpeg)
                now = time.monotonic()
                found = await asyncio.to_thread(detect_hand_pixel, detector, image, now)
                if found is None:
                    if seen_at is not None and (now - seen_at) >= HI_GONE_S:
                        break
                    await asyncio.sleep(0.04)
                    continue
                palm_px, src = found
                seen_at = now
                source_used = src
                px_vec = np.asarray(palm_px, dtype=float)
                smoothed = px_vec if smoothed is None else 0.5 * smoothed + 0.5 * px_vec
                measured = np.asarray(
                    (await ctx.station.arm(ctx.arm).state()).measured_joints[:5],
                    dtype=float,
                )
                current = aimer.joints_to_center(
                    (float(smoothed[0]), float(smoothed[1])), measured
                )
                stream.set_goal(list(current))
                await asyncio.sleep(0.03)
    return seen_at is not None, source_used


class PointAtItemInput(SkillInput):
    target: Target = Field(description="Object to point at (by label).")
    hold_seconds: float = Field(
        1.0,
        ge=0.2,
        le=5.0,
        description="Seconds to hold the pointing hover above the object.",
    )


class PointAtItem(Skill[PointAtItemInput]):
    name = "point_at_item"
    description = (
        "Answer 'which one is X?' / 'where is X?' physically: locate X (using "
        "cached sightings when fresh), hover the closed fingertips ~3 cm above it "
        "to point it out, pause briefly, and return to the observe pose."
    )
    input_model = PointAtItemInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: PointAtItemInput) -> SkillResult:
        if args.target.label is None:
            return SkillResult.error("give target.label for point_at_item")
        ctx = self._ctx
        failed = await go_high(ctx, keep_turn=True)
        if failed is not None:
            return failed
        joints = await ctx.joints()
        located: Located | None = _recent_sighting(ctx, args.target, joints)
        if located is None:
            searched = await find_located(ctx, args.target.label)
            if isinstance(searched, SkillResult):
                return searched
            located, _ = searched

        base_xy = located.best_point_m
        if base_xy is None:
            return SkillResult.error(
                "object ray did not intersect table", label=located.label
            )
        held = await _measured_opening(ctx)
        if held is None or held < HELD_MIN_OPENING:
            await _gripper(ctx, 0.05)

        obj_h = located.best_height_m or 0.025
        point_xyz = np.array(
            [
                float(base_xy[0]),
                float(base_xy[1]),
                float(min(0.14, max(0.025, obj_h + POINT_CLEARANCE_M))),
            ]
        )
        plan = await _plan_drop(ctx, "top", point_xyz)
        if isinstance(plan, str):
            return SkillResult.error(plan, label=located.label)
        path, lift, _ = plan
        failed = await ctx.travel(path[0])
        if failed is None:
            for step_joints in path[1:]:
                failed = await ctx.move(step_joints)
                if failed is not None:
                    break
        if failed is not None:
            return failed

        await asyncio.sleep(args.hold_seconds)
        await ctx.move(lift)
        await go_high(ctx, keep_turn=True)
        return SkillResult(
            {
                "stage_reached": "pointed",
                "label": located.label,
                "pointed_mm": [round(float(v) * 1000) for v in point_xyz],
            }
        )


class GiveToHandInput(SkillInput):
    target: Target = Field(description="Object to pick up and hand to the operator.")
    pick_kind: Literal["auto", "top", "side"] = Field(
        "auto",
        description="Grasp direction: 'auto' chooses top for short/flat and side for tall objects.",
    )
    wait_hand_seconds: float = Field(
        15.0,
        ge=1.0,
        le=45.0,
        description="Seconds to wait at the observe pose for the operator's open palm.",
    )


class GiveToHand(Skill[GiveToHandInput]):
    name = "give_to_hand"
    description = (
        "Pick up `target` and hand it to the operator ('give me X' / 'hand me X'): "
        "picks the object, verifies it is held, waits at the observe pose for an "
        "open palm in the wrist view, lowers slowly (0.25 rad/s), and releases."
    )
    input_model = GiveToHandInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: GiveToHandInput) -> SkillResult:
        if args.target.label is None:
            return SkillResult.error("give target.label for give_to_hand")
        from point_and_pick.skills.sequence import auto_pick

        chosen_kind = None if args.pick_kind == "auto" else args.pick_kind
        picked = await auto_pick(self._ctx, args.target.label, kind=chosen_kind)
        if picked.is_error or picked.halt or picked.interrupted:
            return picked
        if not picked.data.get("probably_holding"):
            return SkillResult(
                {
                    "error": f"lifted {args.target.label!r}, but nothing appears held; skipped handover",
                    "pick": picked.data,
                },
                is_error=True,
                cameras=picked.cameras,
            )

        failed = await go_high(self._ctx, keep_turn=False)
        if failed is not None:
            return failed
        if self._ctx.motion_log is not None:
            self._ctx.motion_log(
                f"Holding {args.target.label!r} — hold your open palm steady under the wrist camera..."
            )

        placer = PlaceOnHand(self._ctx)
        deadline = time.monotonic() + args.wait_hand_seconds
        last_res: SkillResult | None = None
        while time.monotonic() < deadline:
            res = await placer.call({})
            if not res.is_error or res.halt or res.interrupted:
                if not res.is_error:
                    return SkillResult(
                        {
                            "stage_reached": "given_to_hand",
                            "given": args.target.label,
                            "palm_mm": res.data.get("palm_mm"),
                            "release_mm": res.data.get("release_mm"),
                        }
                    )
                return res
            last_res = res
            if "can't see a hand" not in str(res.data.get("error", "")):
                return res
            await asyncio.sleep(HAND_WAIT_POLL_S)
        return last_res or SkillResult.error("timed out waiting for an open hand")


async def run_idle_breath(ctx: ArmContext) -> None:
    """Smooth 25 Hz cosine idle breathing (±5 mm Z) at the observe pose (`mintie` port).

    Cancelling this task exits `JointStream` immediately so incoming commands
    experience zero extra latency.
    """
    state = await ctx.station.arm(ctx.arm).state()
    if state.tool is None:
        return
    base_pos = list(state.tool.position)
    base_quat = list(state.tool.quaternion)
    orient = QuaternionOrientation(quaternion=base_quat)
    candidates = [
        PosePreviewCandidate(
            id=str(uuid.uuid4()),
            pose=PreviewPose(
                position=[base_pos[0], base_pos[1], base_pos[2] + dz],
                orientation=orient,
            ),
        )
        for dz in (-BOB_AMPLITUDE_M, BOB_AMPLITUDE_M)
    ]
    resp = await ctx.station.arm(ctx.arm).preview_poses(candidates)
    ends: list[NDArray[np.float64]] = []
    for res in resp.results:
        ans = res.answer
        if not isinstance(ans, PreviewProjected):
            return
        outcome = ans.projection.outcome
        if not isinstance(outcome, ProjectedPoseOutcome):
            return
        err = outcome.pose.position_error_meters or 0.0
        if not outcome.within_tolerance and err > 0.005:
            return
        ends.append(np.asarray(outcome.pose.joints[:5], dtype=float))
    low, high = ends
    start = np.asarray(state.measured_joints[:5], dtype=float)
    with contextlib.suppress(StreamEnded):
        async with JointStream(
            ctx.station, ctx.lease, ctx.arm, list(start), BOB_STREAM_SPEED_RAD_S
        ) as stream:
            t0 = time.monotonic()
            while True:
                elapsed = time.monotonic() - t0
                breath = 0.5 - 0.5 * math.cos(2.0 * math.pi * elapsed / BOB_PERIOD_S)
                goal = low + breath * (high - low)
                fade = min(1.0, elapsed / 1.0)
                fade = fade * fade * (3.0 - 2.0 * fade)
                blended = start + fade * (goal - start)
                stream.set_goal([float(v) for v in blended])
                await asyncio.sleep(0.04)
