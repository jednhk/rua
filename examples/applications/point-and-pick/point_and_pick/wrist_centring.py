import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from point_and_pick.camera_aim import AimLimits, CameraAimer, aim_pixel_at_height
from point_and_pick.joint_stream import JointStream, StreamEnded
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.look_pose import plan_look_pose
from point_and_pick.skills.arm import ArmContext, Located, Plan, Target, locate
from point_and_pick.skills.base import SkillResult
from point_and_pick.state_history import StateHistory
from point_and_pick.wrist_pd import (
    MAX_EXCURSION_RAD,
    MAX_FRAME_AGE_S,
    MAX_SPEED_RAD_S,
    MIN_TOOL_HEIGHT_M,
    WristPD,
    framed,
    prepare_start,
)
from point_and_pick.wrist_tracker import MIN_CONFIDENCE


@dataclass(frozen=True)
class CentringRequest:
    target: Target
    dry_run: bool = True
    plan_id: str | None = None


class WristCentring:
    name = "wrist_centring_internal"

    def __init__(
        self, ctx: ArmContext, log: Callable[[str], None] | None = None
    ) -> None:
        self.ctx = ctx
        self.log = log or (lambda _: None)
        self._acquired: Located | None = None

    async def centre(self, found: Located) -> Located | SkillResult:
        lens = self.ctx.calibration.intrinsics
        if framed(
            found.box_px,
            (lens.image_width, lens.image_height),
            aim_pixel_at_height(self.ctx.calibration, 0.4),
        ):
            return found
        self._acquired = found
        target = Target(label=found.label)
        self.log("PD: centring inside the pick skill")
        preview = await self._run(CentringRequest(target))
        if preview.is_error or preview.halt:
            return preview
        result = await self._run(
            CentringRequest(target, dry_run=False, plan_id=str(preview.data["plan_id"]))
        )
        if result.is_error or result.halt:
            return result
        if self.ctx.last_located is None:
            return SkillResult.error("PD finished without a current wrist sighting")
        return self.ctx.last_located[1]

    def _aimer(self, kin: ArmKinematics, start: np.ndarray) -> CameraAimer:
        return CameraAimer(
            self.ctx.calibration,
            kin,
            start,
            AimLimits(
                pan=MAX_EXCURSION_RAD,
                wrist_flex=MAX_EXCURSION_RAD,
                step=MAX_EXCURSION_RAD,
            ),
            gain=1.0,
            target_distance_m=0.25,
            aim_pixel=aim_pixel_at_height(self.ctx.calibration, 0.4),
        )

    async def _run(self, args: CentringRequest) -> SkillResult:
        ctx = self.ctx
        joints = await ctx.joints()
        key = args.target.key()
        if not args.dry_run:
            plan = ctx.plans.take(args.plan_id, self.name, key, joints)
            if isinstance(plan, str):
                return SkillResult.error(plan)
            return await self._execute(
                str(plan.payload["label"]),
                np.array(plan.payload["prepare"], dtype=float),
            )
        found = self._acquired
        if found is None:
            return SkillResult.error("automatic centring needs an acquired wrist box")
        if ctx.tracker is None or ctx.tracker.failure:
            return SkillResult.error(
                "wrist tracker is unavailable; no PD motion is allowed"
            )
        kin = await ctx.kinematics()
        original = np.array(joints)
        try:
            start = prepare_start(original, kin.lower, kin.upper)
        except ValueError as error:
            return SkillResult.error(str(error))
        if (
            np.max(np.abs(start - original)) > 0.001
            or kin.world_from_tool(start.tolist())[2, 3] < MIN_TOOL_HEIGHT_M
        ):
            if found.best_point_m is None:
                return SkillResult.error(
                    "no wrist position is available to prepare a watch pose"
                )
            watch = await plan_look_pose(
                ctx.station,
                ctx.arm,
                kin,
                ctx.calibration,
                found.best_point_m,
                joint_margin_rad=np.radians(4),
            )
            if watch is None:
                return SkillResult.error(
                    "no safe watch pose has enough room for wrist PD"
                )
            start = np.array(watch.joints)
        failure = self._guard_pose(kin, start)
        if failure is not None:
            return failure
        aimer = self._aimer(kin, start)
        x1, y1, x2, y2 = found.box_px
        seen = aimer.point_seen_at(((x1 + x2) / 2, (y1 + y2) / 2), original)
        goal = np.clip(
            aimer.joints_to_aim_at(seen, start), kin.lower + 0.02, kin.upper - 0.02
        )
        failure = self._guard_pose(kin, goal)
        if failure is not None:
            return failure
        plan_id = ctx.plans.add(
            Plan(
                self.name,
                key,
                joints,
                time.time(),
                {"label": found.label, "prepare": start.tolist()},
            )
        )
        point = kin.world_from_tool(goal.tolist())[:3, 3]
        return SkillResult(
            {
                "plan_id": plan_id,
                "located": found.summary(),
                "controller": "wrist PD (Kp=2.0, Kd=0.15), no model calls during motion",
                "prepare_aim_joints_deg": np.degrees(start - original)
                .round(2)
                .tolist(),
                "steps": [
                    {
                        "step": 0,
                        "action": "move to the previewed raised watch pose if needed; roll separately before travelling",
                        "tool_mm": [
                            round(v * 1000)
                            for v in kin.world_from_tool(start.tolist())[:3, 3]
                        ],
                        "speed_rad_s": MAX_SPEED_RAD_S,
                        "expected": "a raised wrist view with joint margin for PD; gripper unchanged",
                    },
                    {
                        "step": 1,
                        "action": "centre with pan and wrist flex only, then stop and verify the full object",
                        "tool_mm": [round(v * 1000) for v in point],
                        "speed_rad_s": MAX_SPEED_RAD_S,
                        "expected": "full object near image centre, 40% down from the top",
                    },
                ],
                "max_excursion_deg": 30,
                "timeout_s": 15,
                "note": "nothing moved; run with dry_run=false and this plan_id",
            },
            cameras={"wrist": found.frame.jpeg},
        )

    def _guard_pose(self, kin: ArmKinematics, goal: np.ndarray) -> SkillResult | None:
        pose = kin.world_from_tool(goal.tolist())
        if pose[2, 3] < MIN_TOOL_HEIGHT_M:
            return SkillResult.error(
                "PD aiming would lower the tool below 80 mm; raise to a safe watch pose first"
            )
        if np.any(goal < kin.lower + 0.02) or np.any(goal > kin.upper - 0.02):
            return SkillResult.error("PD aiming is too near a joint limit")
        return None

    async def _execute(self, label: str, start: np.ndarray) -> SkillResult:
        ctx = self.ctx
        if ctx.tracker is None or ctx.tracker.label != label:
            return SkillResult.error(
                "the target tracker changed; make a new tracking dry run"
            )
        current = np.array(await ctx.joints())
        if np.max(np.abs(start - current)) > 0.001:
            self.log("PD: moving to the previewed raised watch pose before feedback")
            failed = await ctx.travel(start.tolist(), max_speed_rad_s=MAX_SPEED_RAD_S)
            if failed is not None:
                return failed
            current = np.array(await ctx.joints())
            limits = await ctx.kinematics()
            if np.any(current < limits.lower + 0.02) or np.any(
                current > limits.upper - 0.02
            ):
                return SkillResult.error(
                    "the aiming joints did not reach the safe watch range"
                )
            start = current
            acquired = await locate(ctx, Target(label=label))
            if isinstance(acquired, str):
                return SkillResult.error(
                    f"watch pose reached but wrist reacquisition failed: {acquired}"
                )
            label = acquired.label
        kin = await ctx.kinematics()
        aimer = self._aimer(kin, start)
        history = StateHistory()
        history_task = asyncio.create_task(history.follow(ctx.station, ctx.arm))
        self.log(
            f"PD: centring {label}; pan/wrist flex only, speed <= {MAX_SPEED_RAD_S} rad/s"
        )
        try:
            await asyncio.sleep(0.15)
            async with JointStream(
                ctx.station, ctx.lease, ctx.arm, start.tolist(), MAX_SPEED_RAD_S
            ) as stream:
                failure = await self._control(label, start, kin, aimer, history, stream)
            if failure is not None:
                return failure
            stopped = await ctx.station.arm(ctx.arm).state()
            if stopped.active_trip or stopped.fault or stopped.interlocks:
                return SkillResult(
                    {"error": "arm stopped on a protection during PD tracking"},
                    is_error=True,
                    halt=True,
                )
            found = await locate(ctx, Target(label=label))
            if isinstance(found, str):
                return SkillResult.error(
                    f"PD stopped, but final wrist verification failed: {found}"
                )
            lens = ctx.calibration.intrinsics
            if not framed(
                found.box_px, (lens.image_width, lens.image_height), aimer.aim_pixel
            ):
                return SkillResult.error(
                    "PD centred the tracked region, but the full object needs a new tracking plan",
                    located=found.summary(),
                )
            self.log("PD: centred and stopped; full object verified in wrist view")
            return SkillResult(
                {
                    "centred": True,
                    "controller": "wrist PD",
                    "located": found.summary(),
                    "next": "make a fresh pick dry run from this pose",
                },
                cameras={"wrist": found.frame.jpeg},
            )
        except StreamEnded as error:
            return SkillResult(
                {"error": f"PD stream ended: {error}"}, is_error=True, halt=True
            )
        finally:
            history_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await history_task

    async def _control(
        self,
        label: str,
        start: np.ndarray,
        kin: ArmKinematics,
        aimer: CameraAimer,
        history: StateHistory,
        stream: JointStream,
    ) -> SkillResult | None:
        ctx = self.ctx
        tracker = ctx.tracker
        assert tracker is not None
        controller = WristPD(start, kin.lower, kin.upper)
        last_sequence = -1
        last_captured = 0.0
        deadline = time.monotonic() + 15
        settled_since: float | None = None
        last_log = 0.0
        lens = ctx.calibration.intrinsics
        while time.monotonic() < deadline:
            if history.failure or tracker.failure or stream.ended:
                return SkillResult.error(
                    "PD stopped: camera, joint history or stream failed"
                )
            sample = tracker.sample
            if sample is None or tracker.label != label:
                return SkillResult.error("PD stopped: target tracking was lost")
            age = time.time() - sample.captured_unix_s
            if not -0.05 <= age <= MAX_FRAME_AGE_S:
                return SkillResult.error(
                    "PD stopped: wrist camera frame is stale",
                    frame_age_ms=round(age * 1000),
                )
            if (
                sample.sequence == last_sequence
                or sample.captured_unix_s <= last_captured
            ):
                await asyncio.sleep(0.01)
                continue
            tracked = sample.state
            if tracked.lost or tracked.rejected or tracked.score < MIN_CONFIDENCE:
                return SkillResult.error(
                    "PD stopped: target tracker is not confident",
                    confidence=round(tracked.score, 3),
                    likeness=round(tracked.likeness, 3),
                    reason=tracked.rejected,
                )
            captured_joints = history.joints_at(sample.captured_unix_s)
            if captured_joints is None:
                await asyncio.sleep(0.02)
                continue
            state = await ctx.station.arm(ctx.arm).state()
            if (
                state.active_trip
                or state.fault
                or state.interlocks
                or str(state.mode) not in ("holding", "moving")
            ):
                return SkillResult(
                    {"error": "PD stopped: arm is not ready", "mode": str(state.mode)},
                    is_error=True,
                    halt=True,
                )
            current = np.array(state.measured_joints)
            if np.max(np.abs((current - start)[[1, 2, 4]])) > 0.035:
                return SkillResult.error("PD stopped: a non-aiming joint moved")
            x1, y1, x2, y2 = tracked.box
            pixel = ((x1 + x2) / 2, (y1 + y2) / 2)
            seen = aimer.point_seen_at(pixel, captured_joints)
            desired = aimer.joints_to_aim_at(seen, current)
            goal = controller.step(desired, current, time.monotonic())
            failure = self._guard_pose(kin, goal)
            if failure is not None:
                return failure
            stream.set_goal(goal.tolist())
            now = time.monotonic()
            aligned = framed(
                tracked.box, (lens.image_width, lens.image_height), aimer.aim_pixel
            )
            settled_since = (settled_since or now) if aligned else None
            if settled_since is not None and now - settled_since >= 0.5:
                return None
            if now - last_log >= 0.5:
                error = np.array(pixel) - aimer.aim_pixel
                self.log(
                    f"PD: image error {error[0]:+.0f}, {error[1]:+.0f} px; confidence {tracked.score:.2f}; frame {age * 1000:.0f} ms"
                )
                last_log = now
            last_sequence, last_captured = sample.sequence, sample.captured_unix_s
            await asyncio.sleep(0.01)
        return SkillResult.error(
            "PD tracking timed out; arm stopped, no grasp attempted"
        )
