"""`look_at`: aim the wrist camera at an object the scene camera can see.

Needs a scene camera calibrated to the robot. The scene camera boxes the
object (then tightens the box on a crop) and places it in the robot frame;
the wrist camera is turned at it using only shoulder pan and wrist flex (as
when following a hand: the tool doesn't travel). Then the wrist camera boxes
it again. Once acquired there, subsequent item searches and grasp refinement
use only the wrist camera; the phone remains a preview.

Moves the arm, so it runs as a dry run first (the turn, in degrees, and a
plan_id), then the real run with that plan_id.
"""

import time

import numpy as np

from point_and_pick.camera_aim import AimLimits, CameraAimer
from point_and_pick.look_pose import plan_look_pose
from point_and_pick.skills.arm import (
    CONTACT_SPEED_RAD_S,
    ROLL_FIRST_RAD,
    WRIST_ROLL,
    ArmContext,
    Plan,
    Target,
    find_in_scene,
    locate,
)
from point_and_pick.skills.base import Skill, SkillInput, SkillResult

LOOK_LIMITS = AimLimits(pan=np.radians(100), wrist_flex=np.radians(70), step=np.pi)
"""How far one look may turn pan and wrist flex from where the arm is."""
DEFAULT_HALF_HEIGHT_M = 0.02
"""Aim this high above the table point when the scene camera gives no height."""
EDGE_MARGIN = 0.1
TURN_CLEARANCE_M = 0.05
"""A turn is only used if the fingertips stay this high above the table."""
"""The aimed-at point must land this far inside the image (fraction)."""


class LookAtInput(SkillInput):
    target: Target
    dry_run: bool = True
    plan_id: str | None = None


class LookAt(Skill[LookAtInput]):
    name = "look_at"
    description = (
        "Turn the wrist camera to look at an object the scene camera sees (by "
        "item number or label): turning only the shoulder and wrist if that "
        "frames it, else moving to a look pose. Then "
        "acquires it in the wrist view, then disables further phone item searches. "
        "Use only before wrist acquisition; afterwards use locate or a pick skill. Dry run first "
        "(dry_run=true: nothing moves; returns the turn and a plan_id), then "
        "dry_run=false with that plan_id."
    )
    input_model = LookAtInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: LookAtInput) -> SkillResult:
        ctx = self._ctx
        if ctx.scene is None:
            return SkillResult.error(
                "no scene camera calibrated to the robot",
                hint="use overview_n_turn with a direction instead",
            )
        joints = await ctx.joints()
        key = args.target.key()
        if not args.dry_run:
            return await self._execute(args, key, joints)

        description = self._description(args.target)
        if description is None:
            return SkillResult.error(
                "give the item number or a label (a box needs no look)"
            )
        seen = await find_in_scene(ctx, description)
        if isinstance(seen, str):
            return SkillResult.error(seen)
        if seen.table_point_m is None:
            return SkillResult(
                {"error": "the scene camera can't place it on the table"},
                is_error=True,
                cameras={"scene": seen.jpeg},
            )
        point = seen.table_point_m + np.array(
            [0.0, 0.0, (seen.height_m or 2 * DEFAULT_HALF_HEIGHT_M) / 2]
        )
        state = await ctx.station.arm(ctx.arm).state()
        kinematics = await ctx.kinematics()
        aimer = CameraAimer(
            ctx.calibration,
            kinematics,
            np.array(joints),
            limits=LOOK_LIMITS,
            gain=1.0,
        )
        turned = aimer.joints_to_aim_at(point, np.array(state.measured_joints))
        pixel = aimer.pixel_of(point, turned)
        width = ctx.calibration.intrinsics.image_width
        height = ctx.calibration.intrinsics.image_height
        in_view = (
            EDGE_MARGIN * width < pixel[0] < (1 - EDGE_MARGIN) * width
            and EDGE_MARGIN * height < pixel[1] < (1 - EDGE_MARGIN) * height
        )
        how = "turn"
        lowest = _lowest_tool_height(kinematics, np.array(joints), turned)
        if not in_view or lowest < TURN_CLEARANCE_M:
            # Too far round for a turn alone, or the fingertips would sweep
            # low over the table (from the folded pose a turn pushed a block
            # into a ball): reposition the arm to a look pose that frames it
            # (station-checked, after rising clear), as a pick's hover does.
            look = await plan_look_pose(
                ctx.station, ctx.arm, await ctx.kinematics(), ctx.calibration, point
            )
            if look is None:
                return SkillResult(
                    {
                        "error": "no reachable pose sees it from here",
                        "scene_position_mm": _mm(point),
                        "hint": "it may be out of reach; try overview_n_turn",
                    },
                    is_error=True,
                    cameras={"scene": seen.jpeg},
                )
            turned, pixel, how = (
                np.array(look.joints),
                look.target_pixel,
                look.description,
            )
        change = np.degrees(np.subtract(turned, joints))
        plan_id = ctx.plans.add(
            Plan(
                self.name,
                key,
                joints,
                time.time(),
                {"joints": [float(j) for j in turned], "label": seen.label},
            )
        )
        return SkillResult(
            {
                "plan_id": plan_id,
                "scene_label": seen.label,
                "scene_position_mm": _mm(point),
                "scene_height_mm": None
                if seen.height_m is None
                else round(seen.height_m * 1000),
                "steps": [
                    {
                        "step": 1,
                        "action": (
                            f"turn the shoulder {change[0]:+.0f} deg and the "
                            f"wrist {change[3]:+.0f} deg"
                            if how == "turn"
                            else f"move to a look pose: {how} (a turn alone "
                            "doesn't frame it)"
                            + (
                                f"; rolls the wrist {change[WRIST_ROLL]:+.0f} deg "
                                "first, on its own"
                                if abs(np.radians(change[WRIST_ROLL])) > ROLL_FIRST_RAD
                                else ""
                            )
                        ),
                        "speed_rad_s": CONTACT_SPEED_RAD_S,
                        "expected": f"{seen.label} near pixel "
                        f"({pixel[0]:.0f}, {pixel[1]:.0f})",
                    },
                    {
                        "step": 2,
                        "action": "acquire it in the wrist view; stop phone item searches",
                    },
                ],
                "note": "nothing moved; run again with dry_run=false and this plan_id",
            },
            cameras={"scene": seen.jpeg},
        )

    async def _execute(
        self, args: LookAtInput, key: str, joints: list[float]
    ) -> SkillResult:
        ctx = self._ctx
        plan = ctx.plans.take(args.plan_id, self.name, key, joints)
        if isinstance(plan, str):
            return SkillResult.error(plan)
        for step in (ctx.clear_of_table, lambda: ctx.travel(plan.payload["joints"])):  # type: ignore[arg-type]
            failed = await step()
            if failed is not None:
                return failed
        found = await locate(ctx, Target(label=str(plan.payload["label"])), rebox=True)
        if isinstance(found, str):
            return SkillResult.error(
                f"turned, but the wrist camera doesn't see it: {found}"
            )
        return SkillResult(
            {"in_wrist_view": True, **found.summary()},
            cameras={"wrist": found.frame.jpeg},
        )

    def _description(self, target: Target) -> str | None:
        if target.label is not None:
            return target.label
        if target.item is not None and self._ctx.memory is not None:
            item = self._ctx.memory.item(target.item)
            return None if item is None else item.label
        return None


def _lowest_tool_height(
    kinematics: object, start: np.ndarray, end: np.ndarray
) -> float:
    """Lowest tool point (the fingertips) along a straight joint-space move."""
    heights = [
        float(kinematics.world_from_tool(start + k / 10 * (end - start))[2, 3])  # type: ignore[attr-defined]
        for k in range(11)
    ]
    return min(heights)


def _mm(point: np.ndarray) -> list[int]:
    return [round(v * 1000) for v in point]
