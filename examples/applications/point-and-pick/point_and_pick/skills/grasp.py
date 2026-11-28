"""The grasp skills: `track_n_pick_top` and `track_n_pick_side`.

The agent chooses which (or declines) from what the object is and what is
around it: top for low or small things the fingers can close on from above,
side for tall things (bottles, cans, cups), standing upright. Both run in two
calls like every moving skill: a dry run (nothing moves; it locates the object
with its width and height, and checks the hover pose and a grasp are
reachable), then the real run quoting that plan's id.

The real run:
  1. hover above the object and check it is where the plan expected;
  2. refine its position from this closer view (at most REFINE_LIMIT_M from the
     plan's, or stop) and plan the grasp again from it;
  3. open the gripper and go to the pre-grasp pose, 8 cm back along the approach;
  4. check with the wrist camera that it is centred sideways, and correct once;
  5. move in along the approach in 2 cm steps;
  6. close; the gripper must stop on something (not close fully);
  7. lift 6 cm; the gripper must still be held open by the object, and on
     camera the object must have moved with the gripper.

Every move is capped at 0.5 rad/s and checked; a trip, fault or interruption
halts. After a miss it opens and backs out to the pre-grasp pose.
"""

import json
import time
from typing import Literal

import numpy as np
from pydantic import Field

from hebbian_rua.client.contract.station_api import CommandRecord
from hebbian_rua.client.station_types import CommandResult, ResultOutcome
from point_and_pick.grasp_pose import (
    GraspKind,
    GraspPlan,
    plan_grasp,
    sideways_unit,
)
from point_and_pick.look_pose import plan_look_pose
from point_and_pick.skills.arm import (
    CONTACT_SPEED_RAD_S,
    HALT_OUTCOMES,
    ArmContext,
    Located,
    Plan,
    Target,
    locate,
)
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.motion import VIEW_MATCH_FRACTION
from point_and_pick.station_frames import PosedFrame

REFINE_LIMIT_M = 0.04
"""Largest correction to the object's position after hovering or centring."""
CENTRE_TOLERANCE_M = 0.006
"""Sideways offsets smaller than this are left alone."""
SAME_SIZE_RATIO = 0.75
"""A held object keeps its image size; left behind it shrinks to ~0.4 in area."""
SAME_PLACE_IOU = 0.5
WIDTH_TOLERANCE_M = 0.008
MIN_HALF_WIDTH_M = 0.008
AXIS_ALIGNED = 0.9
"""The closing line must be this close to an image axis to measure width."""
"""Width changes smaller than this don't re-plan."""
HELD_MIN_OPENING = 0.07
"""Gripper opening (0 closed, 1 open) above which something is between the jaws."""
OPEN_ANGLE_RAD = 1.5
"""The profile's open_position_radians: converts jaw angles to openings."""
DEFAULT_WIDTH_M = 0.04
MIN_PLAN_WIDTH_M = 0.02
MAX_PLAN_WIDTH_M = 0.05
"""Assumed when the view gives no width."""
CLOSED = 0.0
TABLE_CLEARANCE_M = 0.015
"""Lowest grip height: the table guard allows 10 mm, and the fingers reach a
little below the tool point."""
FINGER_DEPTH_M = 0.05
"""How far below an object's top a top grasp can close: the fingers are about
60 mm long before the palm (measured on the model); 10 mm is kept from it. Gripping as low as that, not at a fixed depth below the
top, keeps an overestimated height harmless for low objects (a 30 mm block
read as 59 mm made a fixed 25 mm-below-top grasp close above it)."""
JUMP_LIMIT_RAD = 0.6
"""Largest joint change between neighbouring approach waypoints; more means
the solver switched branch and the fingers would swing, not slide."""


class GraspInput(SkillInput):
    target: Target
    fixed_jaw: Literal["left", "right"] | None = Field(
        None,
        description=(
            "Which side of the object (as seen from behind the robot) the fixed "
            "jaw goes; it doesn't open, so it comes down right beside the object. "
            "Choose the side with clear space, away from tall neighbours (the arm "
            "can't see them and would hit them). Default: left, else right."
        ),
    )
    grip_height_mm: int | None = Field(
        None,
        ge=15,
        le=250,
        description="Height above the table to close the fingers at (mm).",
    )
    dry_run: bool = True
    plan_id: str | None = None


class TopInput(GraspInput):
    grip_height_mm: int | None = Field(
        None,
        ge=15,
        le=250,
        description=(
            "Where to close the fingers, mm above the table. Default: as low as "
            "the fingers reach (50 mm below the object's top, at least 15 mm)."
        ),
    )


class SideInput(GraspInput):
    grip_height_mm: int = Field(  # type: ignore[assignment]
        ge=15,
        le=250,
        description=(
            "Where to close the fingers, mm above the table: choose from the "
            "object (a bottle's body below the neck, a cup's middle, never "
            "above its top)."
        ),
    )


class _GraspSkill(Skill[GraspInput]):
    kind: GraspKind
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: GraspInput) -> SkillResult:
        ctx = self._ctx
        joints = await ctx.joints()
        key = json.dumps(
            args.model_dump(exclude={"dry_run", "plan_id"}), sort_keys=True
        )
        if not args.dry_run:
            self._trace: list[str] = []
            result = await self._execute(args, key, joints)
            # What each stage measured and decided, for the agent and the person.
            result.data["trace"] = self._trace
            return result

        found = await locate(ctx, args.target, triangulate=True)
        if isinstance(found, str):
            return SkillResult.error(
                found, hint="if it may be out of the wrist view, try overview_n_turn"
            )
        if found.best_point_m is None or (
            found.cut_off and found.scene_point_m is None
        ):
            return SkillResult(
                {
                    "error": "can't place it reliably from this view (cut off at "
                    "the image edge, or not on the table)",
                    "located": found.summary(),
                    "hint": "look so the whole object is in view, then try again",
                },
                is_error=True,
                cameras={"wrist": found.frame.jpeg},
            )
        grip_z = self._grip_height(args, found)
        if isinstance(grip_z, str):
            return SkillResult.error(grip_z, located=found.summary())
        look = await plan_look_pose(
            ctx.station,
            ctx.arm,
            await ctx.kinematics(),
            ctx.calibration,
            found.best_point_m,
        )
        if look is None:
            return SkillResult.error(
                "no reachable hover pose sees it", located=found.summary()
            )
        grip = _with_height(found.best_point_m, grip_z)
        half_width = _planning_half_width(found.width_m)
        grasp = await plan_grasp(
            ctx.station, ctx.arm, self.kind, grip, half_width, args.fixed_jaw
        )
        if isinstance(grasp, str):
            other = "track_n_pick_side" if self.kind == "top" else "track_n_pick_top"
            return SkillResult.error(
                grasp,
                located=found.summary(),
                hint=f"try {other} if it suits the object, or decline",
            )
        steps = [
            {
                "step": 0,
                "action": "hover above it and look; refine its position",
                "tool_mm": [round(v * 1000) for v in look.tool_position_m],
                "pose": look.description,
            },
            *grasp.table(),
        ]
        for step in steps:
            step["speed_rad_s"] = CONTACT_SPEED_RAD_S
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
                    "grip": grip.tolist(),
                    "half_width": half_width,
                },
            )
        )
        return SkillResult(
            {
                "plan_id": plan_id,
                "located": found.summary(),
                "grasp": grasp.description,
                "grip_height_mm": round(grip_z * 1000),
                "steps": steps,
                "note": "nothing moved; run again with dry_run=false and this "
                "plan_id. Positions are refined by up to "
                f"{REFINE_LIMIT_M * 1000:.0f} mm from closer views.",
            },
            cameras={"wrist": found.frame.jpeg},
        )

    def _grip_height(self, args: GraspInput, found: Located) -> float | str:
        height = found.best_height_m
        if args.grip_height_mm is not None:
            grip = args.grip_height_mm / 1000
            if height is not None and grip > height + 0.01:
                return (
                    f"grip_height_mm {args.grip_height_mm} is above the object's "
                    f"estimated top ({height * 1000:.0f} mm)"
                )
            return max(grip, TABLE_CLEARANCE_M)
        if height is None:
            return TABLE_CLEARANCE_M
        return max(height - FINGER_DEPTH_M, TABLE_CLEARANCE_M)

    async def _execute(
        self, args: GraspInput, key: str, joints: list[float]
    ) -> SkillResult:
        ctx = self._ctx
        plan = ctx.plans.take(args.plan_id, self.name, key, joints)
        if isinstance(plan, str):
            return SkillResult.error(plan)
        label = str(plan.payload["label"])
        half_width = float(plan.payload["half_width"])  # type: ignore[arg-type]
        failed = await ctx.clear_of_table()
        if failed is not None:
            return _stage(failed, "planned")

        # 1-2. Hover, check the view, refine the position, plan again.
        grasp = await self._hover_and_replan(args, plan.payload, half_width)
        if isinstance(grasp, SkillResult):
            return grasp

        # 3. Open (only as far as needed), go to the pre-grasp pose.
        failed = await _gripper(ctx, grasp.opening)
        if failed is not None:
            return _stage(failed, "hover_verified")
        for pose in (grasp.transit, grasp.path[0]):
            failed = await ctx.move(pose)
            if failed is not None:
                return _stage(failed, "hover_verified")

        # 4. From straight above-ish and close: centre sideways and measure the
        # width again, then plan once more if either is off.
        corrected = await self._centre(label, grasp, half_width, args)
        if isinstance(corrected, SkillResult):
            return corrected
        grasp, correction_mm, half_width = corrected

        # 5. In along the approach.
        failed = await self._move_in(grasp)
        if failed is not None:
            return failed

        # 6. Press the fixed jaw against it, then close: it must stop on it.
        before_lift = await self._press_and_close(label, grasp)
        if isinstance(before_lift, SkillResult):
            return before_lift

        # 7. Lift and check.
        failed = await ctx.move(grasp.lift)
        if failed is not None:
            return _stage(failed, "closed_on_object")
        lifted = await self._check_held(label, before_lift)
        if isinstance(lifted, SkillResult):
            return lifted
        held, moved_with_gripper, frame = lifted
        return SkillResult(
            {
                "stage_reached": "grasped_and_lifted",
                "grasp": grasp.description,
                "grip_mm": [round(v * 1000) for v in grasp.grip_m],
                "sideways_correction_mm": correction_mm,
                "gripper_opening": round(held, 3),
                "moved_with_gripper_on_camera": moved_with_gripper,
                "next": "holding it 6 cm up; placing is not built yet",
            },
            cameras={"wrist": frame.jpeg},
        )

    async def _hover_and_replan(
        self, args: GraspInput, payload: dict[str, object], half_width: float
    ) -> GraspPlan | SkillResult:
        """Hover, check the view matches the plan, refine the object's position
        from the closer view and plan the grasp again from it."""
        ctx = self._ctx
        label = str(payload["label"])
        planned = np.array(payload["grip"], dtype=float)  # type: ignore[arg-type]
        failed = await ctx.travel(payload["hover_joints"])  # type: ignore[arg-type]
        if failed is not None:
            return _stage(failed, "planned")
        found = await locate(ctx, Target(label=label), rebox=True, triangulate=True)
        if isinstance(found, str):
            return SkillResult.error(
                f"after hovering, it isn't in view: {found}",
                stage_reached="hover",
                hint="make a new dry run from here",
            )
        mismatch = _view_mismatch(found, payload["expected_pixel"])  # type: ignore[arg-type]
        if mismatch is not None:
            return mismatch
        grip = planned
        if found.best_point_m is not None and not found.cut_off:
            # The closer view also gives a better height, unless the agent chose.
            height = planned[2]
            if args.grip_height_mm is None and found.best_height_m is not None:
                closer = self._grip_height(args, found)
                height = closer if isinstance(closer, float) else height
            # Average the two views: either can be ~10 mm off (from the hover
            # pose a block once read 11 mm off where the first view was 1 mm).
            refined = (
                _with_height(found.best_point_m, height) + _with_height(planned, height)
            ) / 2
            if np.linalg.norm(refined - planned) > REFINE_LIMIT_M:
                return SkillResult.error(
                    "from closer up it is "
                    f"{np.linalg.norm(refined - planned) * 1000:.0f} mm from where "
                    "the plan put it",
                    stage_reached="hover_verified",
                    located=found.summary(),
                    hint="make a new dry run from here",
                )
            grip = refined
        grasp = await plan_grasp(
            ctx.station, ctx.arm, self.kind, grip, half_width, args.fixed_jaw
        )
        if isinstance(grasp, str):
            return SkillResult.error(grasp, stage_reached="hover_verified")
        self._note(f"hover: object at {_mm(grip)}, planned {grasp.description}")
        if _largest_jump(grasp.path) > JUMP_LIMIT_RAD:
            return SkillResult.error(
                "the approach would swing the wrist (the solver changed branch)",
                stage_reached="hover_verified",
            )
        return grasp

    async def _move_in(self, grasp: GraspPlan) -> SkillResult | None:
        """Along the approach to the grip pose; on stopping short, back out."""
        for index, waypoint in enumerate(grasp.path[1:], start=1):
            failed = await self._ctx.move(waypoint)
            if failed is None:
                continue
            if failed.halt:
                return _stage(failed, "approach")
            await self._back_out(grasp)
            return SkillResult(
                {
                    **failed.data,
                    "stage_reached": "approach",
                    "at_step": f"{index} of {len(grasp.path) - 1}",
                    "note": "it stopped short (contact or a limit); opened "
                    "and backed out to the pre-grasp pose",
                },
                is_error=True,
            )
        return None

    async def _press_and_close(
        self, label: str, grasp: GraspPlan
    ) -> Located | str | SkillResult:
        """Press the fixed jaw on, close; the gripper must stop on something.
        Returns the object as seen just before closing (for the lift check)."""
        ctx = self._ctx
        pressed = await ctx.move(grasp.press)
        if pressed is not None and pressed.halt:
            return _stage(pressed, "approach")
        # Stopping short here is expected: the jaw met the object.
        before_lift = await locate(ctx, Target(label=label))
        closed = await ctx.lease.arm(ctx.arm).set_gripper(CLOSED)
        if closed.outcome in HALT_OUTCOMES:
            return SkillResult(
                {"error": f"gripper {closed.outcome}: stop and inspect"},
                is_error=True,
                halt=True,
                interrupted=closed.outcome is ResultOutcome.INTERRUPTED,
            )
        opening = await self._gripper_opening(closed)
        if opening is None or opening < HELD_MIN_OPENING:
            await self._back_out(grasp)
            return SkillResult.error(
                "the gripper closed on nothing (missed); opened and backed out",
                stage_reached="closed",
                gripper_opening=None if opening is None else round(opening, 3),
            )
        return before_lift

    async def _centre(
        self, label: str, grasp: GraspPlan, half_width: float, args: GraspInput
    ) -> tuple[GraspPlan, int, float] | SkillResult:
        """At the pre-grasp pose: where the object is sideways of the plan, and
        its width, from the wrist camera; re-plan and move if either is off.
        Returns the grasp to use, the sideways correction (mm) and the half
        width, or the failure."""
        ctx = self._ctx
        measured = await self._measure_from_pre_grasp(label, grasp)
        if measured is None:
            return grasp, 0, half_width
        sideways, width = measured
        self._note(
            f"pre-grasp view: {sideways * 1000:+.0f} mm sideways of the plan, "
            + (
                "width not measurable"
                if width is None
                else f"{width * 1000:.0f} mm wide"
            )
        )
        # Only ever narrower: boxes at this range often take in a finger or a
        # shadow (a 40 mm block read 70-80 mm), and a wider plan opens the jaw
        # wider and shifts the grip, which twice drove a jaw into the object.
        new_half_width = (
            half_width
            if width is None
            else float(np.clip(width / 2, MIN_HALF_WIDTH_M, half_width))
        )
        if (
            abs(sideways) <= CENTRE_TOLERANCE_M
            and abs(new_half_width - half_width) <= WIDTH_TOLERANCE_M / 2
        ):
            return grasp, 0, half_width
        if abs(sideways) > REFINE_LIMIT_M:
            return SkillResult.error(
                f"at the pre-grasp pose it is {sideways * 1000:.0f} mm to the side "
                "of the plan",
                stage_reached="pre_grasp",
                hint="make a new dry run from here",
            )
        corrected = grasp.object_m + sideways * sideways_unit(grasp.object_m)
        regrasp = await plan_grasp(
            ctx.station, ctx.arm, self.kind, corrected, new_half_width, args.fixed_jaw
        )
        if isinstance(regrasp, str) or _largest_jump(regrasp.path) > JUMP_LIMIT_RAD:
            return SkillResult.error(
                "can't reach the corrected grasp", stage_reached="pre_grasp"
            )
        failed = await ctx.move(regrasp.path[0])
        if failed is not None:
            return _stage(failed, "pre_grasp")
        self._note(f"re-planned: grip {_mm(regrasp.grip_m)}, {regrasp.description}")
        return regrasp, round(sideways * 1000), new_half_width

    async def _measure_from_pre_grasp(
        self, label: str, grasp: GraspPlan
    ) -> tuple[float, float | None] | None:
        """(sideways offset of the object from the plan, its width or None),
        from the wrist camera at the pre-grasp pose; None if it can't tell.

        Measured in the image, not by casting onto the table: from the
        pre-grasp pose a side grasp looks nearly level, where table casts are
        poorly conditioned. Sideways is horizontal and across the approach,
        which is also the jaws' closing line, so the width is the one that
        matters. From here the camera is close and looks along the approach:
        the best view of that width (from the hover pose a 40 mm block read
        as 70 mm, which would leave the fixed jaw short of it)."""
        found = await locate(self._ctx, Target(label=label), rebox=True)
        if isinstance(found, str) or found.cut_off:
            return None
        unit = sideways_unit(grasp.object_m)
        pixels = self._ctx.calibration.project_world_points(
            found.frame.tool, np.array([grasp.object_m, grasp.object_m + 0.01 * unit])
        )
        per_cm = pixels[1] - pixels[0]
        pixels_per_cm = float(np.linalg.norm(per_cm))
        if pixels_per_cm < 1.0:
            return None
        x1, y1, x2, y2 = found.box_px
        offset = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) - pixels[0]
        along = per_cm / pixels_per_cm
        sideways = float(offset @ along) / pixels_per_cm * 0.01
        # An upright box only gives the width along an image axis: on a slant
        # its extent mixes in the object's depth (a 40 mm block read 80 mm).
        if max(abs(along[0]), abs(along[1])) < AXIS_ALIGNED:
            return sideways, None
        extent = (x2 - x1) if abs(along[0]) >= abs(along[1]) else (y2 - y1)
        return sideways, extent / pixels_per_cm * 0.01

    def _note(self, text: str) -> None:
        self._trace.append(text)

    async def _check_held(
        self, label: str, before_lift: Located | str
    ) -> tuple[float, bool | None, PosedFrame] | SkillResult:
        """After lifting: is it still held, by the gripper and on camera?

        The gripper: close it again. Empty, it closes fully; holding, it stops
        at about the same opening. Its reading alone proves nothing: a gripper
        that stopped on something keeps reporting that opening, even after the
        object stayed on the table.
        The camera: looking along the fingers, a held object stays the same
        size in the image; one left on the table is now farther away and looks
        smaller (about 0.6 times across after a 6 cm lift)."""
        ctx = self._ctx
        again = await ctx.lease.arm(ctx.arm).set_gripper(CLOSED)
        if again.outcome in HALT_OUTCOMES:
            return SkillResult(
                {"error": f"gripper {again.outcome}: stop and inspect"},
                is_error=True,
                halt=True,
                interrupted=again.outcome is ResultOutcome.INTERRUPTED,
            )
        held = await self._gripper_opening(again)
        after_lift = await locate(ctx, Target(label=label))
        moved_with_gripper = None
        if isinstance(before_lift, Located) and isinstance(after_lift, Located):
            moved_with_gripper = (
                _area_ratio(before_lift.box_px, after_lift.box_px) >= SAME_SIZE_RATIO
                and _overlap(before_lift.box_px, after_lift.box_px) >= SAME_PLACE_IOU
            )
        frame = (
            after_lift.frame
            if isinstance(after_lift, Located)
            else await ctx.wrist_frame()
        )
        empty = held is None or held < HELD_MIN_OPENING
        if empty or moved_with_gripper is False:
            return SkillResult(
                {
                    "error": "it slipped: after lifting, "
                    + (
                        "the gripper closes fully (empty)"
                        if empty
                        else "the gripper is stopped by something, but on camera "
                        "the object stayed behind"
                    ),
                    "stage_reached": "lifted",
                    "gripper_opening": None if held is None else round(held, 3),
                },
                is_error=True,
                cameras={"wrist": frame.jpeg},
            )
        assert held is not None
        return held, moved_with_gripper, frame

    async def _gripper_opening(self, result: CommandResult | None) -> float | None:
        if result is not None and isinstance(result.record, CommandRecord):
            phase = result.record.phase
            gripper = phase.completion.gripper if phase.kind == "finished" else None
            if gripper is not None:
                return float(gripper.measured_angle_radians) / OPEN_ANGLE_RAD
        state = await self._ctx.station.arm(self._ctx.arm).state()
        return None if state.gripper_opening is None else float(state.gripper_opening)

    async def _back_out(self, grasp: GraspPlan) -> None:
        """Open and return along the approach to the pre-grasp pose."""
        await _gripper(self._ctx, grasp.opening)
        for waypoint in reversed(grasp.path[:-1]):
            if await self._ctx.move(waypoint) is not None:
                return


class TrackNPickTop(_GraspSkill):
    name = "track_n_pick_top"
    kind = "top"
    description = (
        "Pick up an object from above: hover, open, come down onto it, close, "
        "lift and check. For low or small objects the fingers can close on from "
        "above (blocks, balls, a mouse, things lying down). Dry run first "
        "(dry_run=true: nothing moves; returns the plan, the object's estimated "
        "width and height, and a plan_id), then dry_run=false with that plan_id."
    )
    input_model = TopInput


class TrackNPickSide(_GraspSkill):
    name = "track_n_pick_side"
    kind = "side"
    description = (
        "Pick up an upright object from the side: go down to grip_height_mm, "
        "open, move in with the fingers level, close, lift and check. For tall "
        "objects (bottles, cans, cups). Needs a clear path from the robot's side "
        "of the object. Dry run first (dry_run=true: nothing moves; returns the "
        "plan, the object's estimated width and height, and a plan_id), then "
        "dry_run=false with that plan_id."
    )
    input_model = SideInput


async def _gripper(ctx: ArmContext, opening: float) -> SkillResult | None:
    result = await ctx.lease.arm(ctx.arm).set_gripper(opening)
    if result.outcome in HALT_OUTCOMES:
        return SkillResult(
            {"error": f"gripper {result.outcome}: stop and inspect"},
            is_error=True,
            halt=True,
            interrupted=result.outcome is ResultOutcome.INTERRUPTED,
        )
    if result.outcome not in (ResultOutcome.COMPLETED, ResultOutcome.STOPPED_SHORT):
        return SkillResult.error(f"gripper {result.outcome}", detail=result.detail)
    return None


def _stage(failed: SkillResult, stage: str) -> SkillResult:
    return SkillResult(
        {**failed.data, "stage_reached": stage},
        is_error=True,
        halt=failed.halt,
        interrupted=failed.interrupted,
    )


def _view_mismatch(found: Located, expected_pixel: list[float]) -> SkillResult | None:
    x1, y1, x2, y2 = found.box_px
    offset = np.hypot(
        *(np.array([(x1 + x2) / 2, (y1 + y2) / 2]) - np.array(expected_pixel))
    )
    height, width = found.frame.image_bgr.shape[:2]
    if offset <= VIEW_MATCH_FRACTION * np.hypot(width, height):
        return None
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


def _with_height(point: np.ndarray, height: float) -> np.ndarray:
    return np.array([point[0], point[1], height])


def _largest_jump(path: list[list[float]]) -> float:
    if len(path) < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(np.array(path), axis=0))))


def _planning_half_width(width_m: float | None) -> float:
    """Half the width to plan with. Vision widths are rough and mostly too
    wide (the cap, 70 mm, is common); too wide is the harmful error (the jaw
    opens wider and comes down on the object), too narrow fails softly (the
    fingers rest on it, the move stops short, it backs out)."""
    width = DEFAULT_WIDTH_M if width_m is None else width_m
    return float(np.clip(width, MIN_PLAN_WIDTH_M, MAX_PLAN_WIDTH_M)) / 2


def _mm(point: np.ndarray) -> list[int]:
    return [round(v * 1000) for v in point]


def _area_ratio(
    before: tuple[int, int, int, int], after: tuple[int, int, int, int]
) -> float:
    """Area of `after` over area of `before` (the smaller over the larger)."""
    a = max(1, (before[2] - before[0]) * (before[3] - before[1]))
    b = max(1, (after[2] - after[0]) * (after[3] - after[1]))
    return min(a, b) / max(a, b)


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two pixel boxes."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
