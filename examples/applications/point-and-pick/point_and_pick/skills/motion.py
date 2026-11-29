"""The arm skills: `locate`, `overview_n_turn` and `track_n_pick`.

`locate` identifies an object and returns its box without moving the arm.
The other two move in two calls: a dry run (nothing
moves; returns a plan table and a `plan_id`), then the real run quoting that
plan (see `arm.PlanStore`). Every move is capped at 0.5 rad/s and checked
before the next step; a trip, fault or interruption halts.

`track_n_pick` currently goes as far as hovering above the object and checking
it is where the plan expected. Centring, descending, gripping and the camera
check after lifting are the next stage of the plan and are not built yet; the
skill says so in its result rather than pretending.
"""

import json
import time
from typing import Any, cast

import numpy as np
from pydantic import Field

from point_and_pick.look_pose import plan_look_pose
from point_and_pick.overview_pose import plan_overview_pose
from point_and_pick.skills.arm import (
    CONTACT_SPEED_RAD_S,
    ArmContext,
    Located,
    Plan,
    Target,
    locate,
)
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.station_frames import tool_pose_of

VIEW_MATCH_FRACTION = 0.2
"""After hovering, the object must be within this fraction of the image
diagonal of where the plan predicted, or the view doesn't match the plan."""


class LocateInput(SkillInput):
    target: Target


class LocateSkill(Skill[LocateInput]):
    name = "locate"
    description = (
        "Identify a target in the wrist image and return its box, table position "
        "and wrist image. Read only: no PD or arm motion. For a pickup, call the "
        "chosen pick skill directly; it owns its internal PD and grasp."
    )
    input_model = LocateInput

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: LocateInput) -> SkillResult:
        found = await locate(self._ctx, args.target)
        if isinstance(found, str):
            return SkillResult.error(found, in_wrist_view=False)
        return SkillResult(
            {"in_wrist_view": True, **found.summary()},
            cameras={"wrist": found.frame.jpeg},
        )


class OverviewInput(SkillInput):
    direction_deg: float = Field(
        ge=-120,
        le=120,
        description=(
            "Turn in the robot's own frame, from where the wrist faces now: "
            "+ = the robot's right, - = its left (as seen standing behind the "
            "robot). If you only know the side, give +-30 and let it step."
        ),
    )
    target: Target | None = Field(None, description="What to look for, if anything.")
    max_steps: int = Field(
        2, ge=0, le=5, description="Further steps the same way if it isn't seen."
    )
    step_deg: float = Field(20, ge=5, le=45)
    dry_run: bool = True
    plan_id: str | None = None


class OverviewNTurn(Skill[OverviewInput]):
    name = "overview_n_turn"
    description = (
        "Raise the wrist camera, tilt it up a little and turn to look in a "
        "direction, stepping further that way until the target is seen. Call "
        "with dry_run=true first (nothing moves; returns the planned steps and "
        "a plan_id), then with dry_run=false and that plan_id."
    )
    input_model = OverviewInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: OverviewInput) -> SkillResult:
        ctx = self._ctx
        key = json.dumps(
            args.model_dump(exclude={"dry_run", "plan_id"}), sort_keys=True
        )
        joints = await ctx.joints()
        if not args.dry_run:
            return await self._execute(args, key, joints)

        state = await ctx.station.arm(ctx.arm).state()
        tool = tool_pose_of(state)
        if tool is None:
            return SkillResult.error("the station reports no tool pose")
        start = np.arctan2(tool.position_m[1], tool.position_m[0])
        side = 1.0 if args.direction_deg >= 0 else -1.0
        steps = []
        for k in range(args.max_steps + 1):
            # + is the robot's right: clockwise from above, a smaller heading.
            turn = args.direction_deg + side * args.step_deg * k
            plan = await plan_overview_pose(
                ctx.station, ctx.arm, start - np.radians(turn)
            )
            if plan is None:
                break
            steps.append(
                {
                    "step": k + 1,
                    "turn_deg": round(turn),
                    "tool_mm": plan.tool_position_mm,
                    "pose": plan.description,
                    "within_tolerance": plan.within_tolerance,
                    "speed_rad_s": CONTACT_SPEED_RAD_S,
                    "expected": (
                        f"look for {_describe(args.target)}"
                        if args.target
                        else "take a wrist photo"
                    ),
                    "joints": [round(j, 4) for j in plan.joints],
                }
            )
        if not steps:
            return SkillResult.error("no reachable overview pose in that direction")
        plan_id = ctx.plans.add(
            Plan(self.name, key, joints, time.time(), {"steps": steps})
        )
        return SkillResult(
            {
                "plan_id": plan_id,
                "steps": steps,
                "note": "nothing moved; run again with dry_run=false and this plan_id",
            }
        )

    async def _execute(
        self, args: OverviewInput, key: str, joints: list[float]
    ) -> SkillResult:
        ctx = self._ctx
        plan = ctx.plans.take(args.plan_id, self.name, key, joints)
        if isinstance(plan, str):
            return SkillResult.error(plan)
        failed = await ctx.clear_of_table()
        if failed is not None:
            return failed
        for step in cast(list[dict[str, Any]], plan.payload["steps"]):
            failed = await ctx.travel(step["joints"])
            if failed is not None:
                return SkillResult(
                    {**failed.data, "at_step": step["step"]},
                    is_error=True,
                    halt=failed.halt,
                    interrupted=failed.interrupted,
                )
            if args.target is None:
                frame = await ctx.wrist_frame()
                return SkillResult(
                    {"turned_deg": step["turn_deg"]}, cameras={"wrist": frame.jpeg}
                )
            found = await locate(ctx, args.target)
            if isinstance(found, Located):
                return SkillResult(
                    {"found": True, "turned_deg": step["turn_deg"], **found.summary()},
                    cameras={"wrist": found.frame.jpeg},
                )
        frame = await ctx.wrist_frame()
        return SkillResult(
            {
                "found": False,
                "turned_deg": cast(list[dict[str, Any]], plan.payload["steps"])[-1][
                    "turn_deg"
                ],
            },
            cameras={"wrist": frame.jpeg},
        )


class TrackNPickInput(SkillInput):
    target: Target
    dry_run: bool = True
    plan_id: str | None = None


class TrackNPick(Skill[TrackNPickInput]):
    name = "track_n_pick"
    description = (
        "Pick up a target the wrist camera can see. Call with dry_run=true first: "
        "it finds the target, plans a hover pose above it and returns the plan "
        "table and a plan_id (nothing moves). Then call with dry_run=false and "
        "that plan_id. Currently stops at the hover pose after checking the "
        "object is where planned; grasping is not built yet."
    )
    input_model = TrackNPickInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: TrackNPickInput) -> SkillResult:
        ctx = self._ctx
        joints = await ctx.joints()
        key = args.target.key()
        if not args.dry_run:
            return await self._execute(args, key, joints)

        found = await locate(ctx, args.target)
        if isinstance(found, str):
            return SkillResult.error(
                found, hint="if it may be out of the wrist view, try overview_n_turn"
            )
        if found.table_point_m is None or found.cut_off:
            return SkillResult(
                {
                    "error": "can't place it reliably from this view (cut off at "
                    "the image edge, or not on the table)",
                    "located": found.summary(),
                    "hint": "move the camera so the whole object is in view",
                },
                is_error=True,
                cameras={"wrist": found.frame.jpeg},
            )
        look = await plan_look_pose(
            ctx.station,
            ctx.arm,
            await ctx.kinematics(),
            ctx.calibration,
            found.table_point_m,
        )
        if look is None:
            return SkillResult.error(
                "no reachable hover pose sees it", located=found.summary()
            )
        steps = [
            {
                "step": 1,
                "action": "hover above it and look",
                "tool_mm": [round(v * 1000) for v in look.tool_position_m],
                "pose": look.description,
                "speed_rad_s": CONTACT_SPEED_RAD_S,
                "expected": (
                    f"{found.label} near pixel "
                    f"({look.target_pixel[0]:.0f}, {look.target_pixel[1]:.0f})"
                ),
            },
            {
                "step": 2,
                "action": "centre with the wrist camera",
                "status": "not built yet",
            },
            {
                "step": 3,
                "action": "descend, grip, lift, check on camera",
                "status": "not built yet",
            },
        ]
        plan_id = ctx.plans.add(
            Plan(
                self.name,
                key,
                joints,
                time.time(),
                {
                    "hover_joints": look.joints,
                    "expected_pixel": look.target_pixel,
                    "label": found.label,
                },
            )
        )
        return SkillResult(
            {
                "plan_id": plan_id,
                "located": found.summary(),
                "steps": steps,
                "note": "nothing moved; run again with dry_run=false and this plan_id",
            },
            cameras={"wrist": found.frame.jpeg},
        )

    async def _execute(
        self, args: TrackNPickInput, key: str, joints: list[float]
    ) -> SkillResult:
        ctx = self._ctx
        plan = ctx.plans.take(args.plan_id, self.name, key, joints)
        if isinstance(plan, str):
            return SkillResult.error(plan)
        failed = await ctx.clear_of_table()
        if failed is not None:
            return failed
        failed = await ctx.travel(cast(list[float], plan.payload["hover_joints"]))
        if failed is not None:
            return SkillResult(
                {**failed.data, "stage_reached": "planned"},
                is_error=True,
                halt=failed.halt,
                interrupted=failed.interrupted,
            )
        # Find it again by name: an item number or a box from the earlier view
        # no longer applies from up here.
        label = str(plan.payload["label"])
        found = await locate(ctx, Target(label=label))
        if isinstance(found, str):
            return SkillResult.error(
                f"after hovering, it isn't in view: {found}",
                stage_reached="hover",
                hint="make a new dry run from here",
            )
        expected = np.array(plan.payload["expected_pixel"], dtype=float)  # type: ignore[arg-type]
        x1, y1, x2, y2 = found.box_px
        offset = np.hypot(*(np.array([(x1 + x2) / 2, (y1 + y2) / 2]) - expected))
        height, width = found.frame.image_bgr.shape[:2]
        if offset > VIEW_MATCH_FRACTION * np.hypot(width, height):
            return SkillResult(
                {
                    "error": "the view doesn't match the plan",
                    "stage_reached": "hover",
                    "offset_px": round(float(offset)),
                    "located": found.summary(),
                    "hint": "make a new dry run from here",
                },
                is_error=True,
                cameras={"wrist": found.frame.jpeg},
            )
        return SkillResult(
            {
                "stage_reached": "hover_verified",
                "located": found.summary(),
                "next": "grasping is not built yet; the arm holds the hover pose",
            },
            cameras={"wrist": found.frame.jpeg},
        )


def _describe(target: Target | None) -> str:
    if target is None:
        return "nothing"
    if target.item is not None:
        return f"item {target.item}"
    return target.label or "the boxed object"
