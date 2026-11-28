"""The grasp skills: `track_n_pick_top` and `track_n_pick_side`.

The agent chooses which (or declines) from what the object is and what is
around it: top for low or small things the fingers can close on from above,
side for tall things (bottles, cans, cups), standing upright. Both run in
one agent call: acquisition returns the detected wrist box, then local code
plans and executes the grasp approach with immutable
settings. Explicit dry-run calls remain available to Python SOP helpers.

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
from collections.abc import Mapping
from typing import Literal, cast

import numpy as np
from pydantic import Field

from hebbian_rua import RobotToolSpec
from hebbian_rua.client.station_types import CommandResult, ResultOutcome
from point_and_pick.grasp_pose import (
    GraspKind,
    GraspPlan,
    heading_from_pan_axis,
    plan_grasp,
    sideways_unit,
)
from point_and_pick.look_pose import plan_look_pose
from point_and_pick.silhouette import object_mask, span_on_row
from point_and_pick.skills.arm import (
    CONTACT_SPEED_RAD_S,
    HALT_OUTCOMES,
    ArmContext,
    Located,
    Plan,
    Target,
    check_move,
    locate,
    same_thing,
)
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.motion import VIEW_MATCH_FRACTION
from point_and_pick.station_frames import PosedFrame

REFINE_LIMIT_M = 0.04
PRE_GRASP_REFINE_LIMIT_M = 0.06
"""Largest correction at the pre-grasp view, the closest and best one: the
wrist estimate from the observe pose reads objects 2-4 cm short, and a real
41 mm forward correction was refused at 40 mm (the camera showed the tape roll
at the top of its view, the fingertips over empty board)."""
"""Largest correction to the object's position after hovering or centring."""
CENTRE_TOLERANCE_M = 0.003
"""Sideways offsets smaller than this are left alone (6 mm left a side grasp
9 mm off, and its fixed jaw, 8 mm clear, pushed the bottle)."""
SAME_SIZE_RATIO = 0.75
"""A held object keeps its image size; left behind it shrinks to ~0.4 in area."""
SAME_PLACE_IOU = 0.5
WIDTH_TOLERANCE_M = 0.008
MIN_HALF_WIDTH_M = 0.008
AXIS_ALIGNED = 0.9
"""The closing line must be this close to an image axis to measure width."""
"""Width changes smaller than this don't re-plan."""
OPEN_CHECK_ABOVE = 0.2
OPEN_SHORTFALL = 0.1
"""An opening above OPEN_CHECK_ABOVE must get within OPEN_SHORTFALL of its target."""
HELD_MIN_OPENING = 0.025
"""Gripper opening (0 closed, 1 open) above which something is between the jaws.
On arm 5B7B008348 closing on nothing read 0.006-0.015 (five misses) and a
13 mm pen 0.035; the earlier 0.07 (from the simulator) called the held pen a
miss, and the pick opened and dropped it."""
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
    part: str | None = Field(
        None,
        description=(
            "Grip only this part of the object, named so the camera can box it "
            "(e.g. 'the right side of the red tape roll's wall'). For a ring or "
            "anything hollow, name a side wall (left or right as seen from the "
            "robot): the jaws close across it, one in the hole, and an error in "
            "reach along the wall doesn't matter. Closes centred on the part."
        ),
    )
    rim_wall_mm: int | None = Field(
        None,
        ge=1,
        le=30,
        description=(
            "Optional override for wide hollow objects: grip a wall this thick "
            "(mm), one jaw outside and one in the hole, using offset-and-press. "
            "Leave unset for automatic centred closing on short objects, "
            "including small tape rolls."
        ),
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
    grip_height_mm: int = Field(  # ty: ignore[incompatible-mutable-override]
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

    @property
    def spec(self) -> RobotToolSpec:
        schema = self.input_model.model_json_schema()
        for name in ("dry_run", "plan_id"):
            schema["properties"].pop(name, None)
        schema["required"] = [
            name
            for name in schema.get("required", [])
            if name not in ("dry_run", "plan_id")
        ]
        return RobotToolSpec(self.name, self.description, schema)

    async def call(self, arguments: object) -> SkillResult:
        if (
            not isinstance(arguments, Mapping)
            or "dry_run" in arguments
            or "plan_id" in arguments
        ):
            return await super().call(arguments)
        request = dict(arguments)
        preview = await super().call({**request, "dry_run": True})
        if preview.is_error or preview.halt or preview.interrupted:
            return preview
        plan_id = preview.data.get("plan_id")
        if not isinstance(plan_id, str):
            return SkillResult.error("grasp preview returned no executable plan")
        if self._ctx.motion_log is not None:
            self._ctx.motion_log("Pick: executing the local grasp plan")
        return await super().call({**request, "dry_run": False, "plan_id": plan_id})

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

        target = Target(label=args.part) if args.part else args.target
        found = _recent_sighting(ctx, target, joints)
        if found is None:
            found = await locate(ctx, target)
        if isinstance(found, str):
            return SkillResult.error(found, in_wrist_view=False)
        joints = await ctx.joints()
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
            ctx.station,
            ctx.arm,
            self.kind,
            grip,
            half_width,
            args.fixed_jaw,
            _rim_wall(args),
            object_height_m=found.best_height_m,
            force_centred=args.part is not None,
        )
        if isinstance(grasp, str):
            other = "track_n_pick_side" if self.kind == "top" else "track_n_pick_top"
            return SkillResult.error(
                grasp,
                located=found.summary(),
                hint=f"try {other} if it suits the object, or decline",
            )
        steps: list[dict[str, object]] = [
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
                    "object_height_m": found.best_height_m,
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
                "note": "acquisition is complete; no grasp moves ran. Run again with dry_run=false and this "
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
        half_width = cast(float, plan.payload["half_width"])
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

        # 6. Press only for an offset grasp, then close until stopped on it.
        before_lift = await self._press_and_close(label, grasp)
        if isinstance(before_lift, SkillResult):
            return before_lift

        # 7. Lift and check.
        failed = await ctx.move(grasp.lift)
        if failed is not None:
            return _stage(failed, "closed_on_object")
        lifted = await self._check_held(label, before_lift)
        if isinstance(lifted, SkillResult):
            if not lifted.halt:
                # Slipped: let go and pull back, clear of it.
                await _gripper(ctx, grasp.opening)
                if grasp.retreat is not None:
                    await ctx.move(grasp.retreat)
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
        object_height = cast(float | None, payload["object_height_m"])
        failed = await ctx.travel(cast(list[float], payload["hover_joints"]))
        if failed is not None:
            return _stage(failed, "planned")
        # No scene camera here: the hovering arm hides the object from it (it
        # boxed something else by the base) and it cost two vision calls.
        found = await locate(ctx, Target(label=label), rebox=True)
        if isinstance(found, str):
            return SkillResult.error(
                f"after hovering, it isn't in view: {found}",
                stage_reached="hover",
                hint="make a new dry run from here",
            )
        mismatch = _view_mismatch(found, cast(list[float], payload["expected_pixel"]))
        if mismatch is not None:
            return mismatch
        grip = planned
        if not found.cut_off:
            if found.best_height_m is not None:
                object_height = found.best_height_m
            # The closer view also gives a better height, unless the agent chose.
            height = planned[2]
            if args.grip_height_mm is None and found.best_height_m is not None:
                closer = self._grip_height(args, found)
                height = closer if isinstance(closer, float) else height
            refined = _with_height(_hover_estimate(found, planned), height)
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
            ctx.station,
            ctx.arm,
            self.kind,
            grip,
            half_width,
            args.fixed_jaw,
            _rim_wall(args),
            object_height_m=object_height,
            force_centred=args.part is not None,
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
        """Press if planned, then close; the gripper must stop on something.
        Returns the object as seen just before closing (for the lift check)."""
        ctx = self._ctx
        if grasp.press is not None:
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
        stepped = await self._step_forward_while_beyond_view(
            label, grasp, half_width, args
        )
        if isinstance(stepped, SkillResult):
            return stepped
        grasp = stepped
        measured = await self._measure_from_pre_grasp(label, grasp)
        if measured is None:
            return grasp, 0, half_width
        sideways, width, forward = measured
        self._note(
            f"pre-grasp view: {sideways * 1000:+.0f} mm sideways, "
            f"{forward * 1000:+.0f} mm forward of the plan, "
            + (
                "width not measurable"
                if width is None
                else f"{width * 1000:.0f} mm wide"
            )
        )
        # Only ever narrower: boxes at this range often take in a finger or a
        # shadow (a 40 mm block read 70-80 mm), and a wider plan opens the jaw
        # wider and shifts the grip, which twice drove a jaw into the object.
        # Centred and rim grasps keep the outer size from earlier views: the width
        # here is read on one image row, which on a ring crosses the hole and
        # measures a single wall (a 46 mm tape roll read 15 mm, its rim offset
        # collapsed and the jaws fell into the hole).
        new_half_width = (
            half_width
            if width is None
            or grasp.strategy == "centred"
            or args.rim_wall_mm is not None
            else float(np.clip(width / 2, MIN_HALF_WIDTH_M, half_width))
        )
        if (
            abs(sideways) <= CENTRE_TOLERANCE_M
            and abs(forward) <= CENTRE_TOLERANCE_M
            and abs(new_half_width - half_width) <= WIDTH_TOLERANCE_M / 2
        ):
            return grasp, 0, half_width
        if float(np.hypot(sideways, forward)) > PRE_GRASP_REFINE_LIMIT_M:
            return SkillResult.error(
                f"at the pre-grasp pose it is {sideways * 1000:.0f} mm to the side "
                f"and {forward * 1000:.0f} mm forward of the plan",
                stage_reached="pre_grasp",
                hint="make a new dry run from here",
            )
        corrected = (
            grasp.object_m
            + sideways * sideways_unit(grasp.object_m)
            + forward * heading_from_pan_axis(grasp.object_m)
        )
        regrasp = await plan_grasp(
            ctx.station,
            ctx.arm,
            self.kind,
            corrected,
            new_half_width,
            args.fixed_jaw,
            _rim_wall(args),
            object_height_m=grasp.object_height_m,
            force_centred=args.part is not None,
        )
        if isinstance(regrasp, str) or _largest_jump(regrasp.path) > JUMP_LIMIT_RAD:
            return SkillResult.error(
                "can't reach the corrected grasp", stage_reached="pre_grasp"
            )
        if regrasp.opening != grasp.opening:
            failed = await _gripper(ctx, regrasp.opening)
            if failed is not None:
                return _stage(failed, "pre_grasp")
        failed = await ctx.move(regrasp.path[0])
        if failed is not None:
            return _stage(failed, "pre_grasp")
        self._note(f"re-planned: grip {_mm(regrasp.grip_m)}, {regrasp.description}")
        return regrasp, round(sideways * 1000), new_half_width

    async def _step_forward_while_beyond_view(
        self, label: str, grasp: GraspPlan, half_width: float, args: GraspInput
    ) -> GraspPlan | SkillResult:
        """While the object runs off the image's far edge at the pre-grasp
        view, it is further out than planned: shift the plan FORWARD_STEP_M
        out, move to the new pre-grasp pose and look again (at most
        MAX_FORWARD_STEPS times). The wrist estimate from the observe pose
        reads objects 2-4 cm short; cut off at that edge, the forward
        correction can't be measured and the jaws closed on air."""
        ctx = self._ctx
        for _ in range(MAX_FORWARD_STEPS):
            found = await locate(ctx, Target(label=label))
            if isinstance(found, str) or not _beyond_far_edge(ctx, found, grasp):
                return grasp
            heading = heading_from_pan_axis(grasp.object_m)
            moved = grasp.object_m + FORWARD_STEP_M * heading
            regrasp = await plan_grasp(
                ctx.station,
                ctx.arm,
                self.kind,
                moved,
                half_width,
                args.fixed_jaw,
                _rim_wall(args),
                object_height_m=grasp.object_height_m,
                force_centred=args.part is not None,
            )
            if isinstance(regrasp, str) or _largest_jump(regrasp.path) > JUMP_LIMIT_RAD:
                return SkillResult.error(
                    "it is further out than planned and the grasp there can't be "
                    "reached",
                    stage_reached="pre_grasp",
                )
            failed = await ctx.move(regrasp.path[0])
            if failed is not None:
                return _stage(failed, "pre_grasp")
            self._note(
                f"cut off at the far edge of the view: stepped "
                f"{FORWARD_STEP_M * 1000:.0f} mm forward, grip {_mm(regrasp.grip_m)}"
            )
            grasp = regrasp
        return grasp

    async def _measure_from_pre_grasp(
        self, label: str, grasp: GraspPlan
    ) -> tuple[float, float | None, float] | None:
        """(sideways offset of the object from the plan, its width or None),
        from the wrist camera at the pre-grasp pose; None if it can't tell.

        Measured in the image, not by casting onto the table: from the
        pre-grasp pose a side grasp looks nearly level, where table casts are
        poorly conditioned. Sideways is horizontal and across the approach,
        which is also the jaws' closing line, so the width is the one that
        matters. From here the camera is close and looks along the approach:
        the best view of that width (from the hover pose a 40 mm block read
        as 70 mm, which would leave the fixed jaw short of it). Both come from
        the object's outline on the grip point's row (`silhouette.py`), not
        the box: close up a bottle's nearer top widens and skews the box."""
        found = await locate(self._ctx, Target(label=label), rebox=True)
        if isinstance(found, str):
            return None
        forward = _forward_offset(self._ctx, found, grasp)
        unit = sideways_unit(grasp.object_m)
        pixels = self._ctx.calibration.project_world_points(
            found.frame.tool, np.array([grasp.object_m, grasp.object_m + 0.01 * unit])
        )
        per_cm = pixels[1] - pixels[0]
        pixels_per_cm = float(np.linalg.norm(per_cm))
        if pixels_per_cm < 1.0:
            return None
        along = per_cm / pixels_per_cm
        measured = _silhouette_offset_and_width(found, pixels[0], along)
        if measured is not None:
            centre_px, width_px = measured
            return (
                float(centre_px - pixels[0] @ along) / pixels_per_cm * 0.01,
                None if width_px is None else width_px / pixels_per_cm * 0.01,
                forward,
            )
        # No outline: fall back to the box, unless it is cut off.
        if found.cut_off:
            return None
        x1, y1, x2, y2 = found.box_px
        offset = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) - pixels[0]
        sideways = float(offset @ along) / pixels_per_cm * 0.01
        # An upright box only gives the width along an image axis: on a slant
        # its extent mixes in the object's depth (a 40 mm block read 80 mm).
        if max(abs(along[0]), abs(along[1])) < AXIS_ALIGNED:
            return sideways, None, forward
        extent = (x2 - x1) if abs(along[0]) >= abs(along[1]) else (y2 - y1)
        return sideways, extent / pixels_per_cm * 0.01, forward

    def _note(self, text: str) -> None:
        self._trace.append(text)
        if self._ctx.motion_log is not None:
            self._ctx.motion_log(f"Pick: {text}")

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
        smaller (about 0.6 times across after a 6 cm lift).

        The station ignores a repeated close into a jaw it thinks is holding
        something, so the gripper is stopped first (which resets that) and
        then closed: without it, a bottle left on the table read as held."""
        ctx = self._ctx
        stopped = await ctx.station.arm(ctx.arm).stop()
        if stopped.outcome in HALT_OUTCOMES:
            return _stage(
                check_move(stopped) or SkillResult.error("stop failed"), "lifted"
            )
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
        if (
            isinstance(before_lift, Located)
            and isinstance(after_lift, Located)
            and not before_lift.cut_off
            and not after_lift.cut_off
        ):
            # Left on the table it shrinks (now ~6 cm farther); held, it keeps
            # its size or grows. Only shrinking counts against it: on the real
            # arm a held extrusion grew and was called left behind, and the
            # pick let go of it. Cut off at the image edge (held close up, it
            # fills the view between the fingers) the boxes can't be compared,
            # so the camera abstains and the gripper's re-close decides.
            moved_with_gripper = (
                _grown(before_lift.box_px, after_lift.box_px) >= SAME_SIZE_RATIO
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
        """After a gripper command `result`, its opening (0-1), station-scaled."""
        del result  # the record's raw angle isn't scaled for this arm's gripper
        return await _measured_opening(self._ctx)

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
        "above (blocks, balls, a mouse, things lying down). One call finds or "
        "reuses the wrist box, plans the grasp approach, then "
        "executes that saved plan with these exact settings. Stop on failure."
    )
    input_model = TopInput


class TrackNPickSide(_GraspSkill):
    name = "track_n_pick_side"
    kind = "side"
    description = (
        "Pick up an upright object from the side: go down to grip_height_mm, "
        "open, move in with the fingers level, close, lift and check. For tall "
        "objects (bottles, cans, cups). Needs a clear path from the robot's side "
        "of the object. One call finds or reuses the wrist box, plans the "
        "grasp approach, then executes that saved plan with these "
        "exact settings. Stop on failure."
    )
    input_model = SideInput


async def _gripper(ctx: ArmContext, opening: float) -> SkillResult | None:
    """Open (or close) the gripper; an opening that falls well short is
    retried once after a stop, then reported, so a pick never goes in with
    the fingers shut.

    Why: the station treats a jaw that stalls as holding something and then
    ignores every goal on the same side of it. Commanded open in the folded
    rest pose, the jaw stalled on the table at -0.07 rad, just past closed,
    where every goal is on that side; it stayed shut, reporting each command
    as completed ("holding an object or blocked"), and a side pick pushed a
    bottle over with closed fingers. A stop resets the jaw's controller."""
    for attempt in range(2):
        result = await ctx.lease.arm(ctx.arm).set_gripper(opening)
        if result.outcome in HALT_OUTCOMES:
            return SkillResult(
                {"error": f"gripper {result.outcome}: stop and inspect"},
                is_error=True,
                halt=True,
                interrupted=result.outcome is ResultOutcome.INTERRUPTED,
            )
        if result.outcome not in (
            ResultOutcome.COMPLETED,
            ResultOutcome.STOPPED_SHORT,
        ):
            return SkillResult.error(f"gripper {result.outcome}", detail=result.detail)
        reached = await _measured_opening(ctx)
        if opening < OPEN_CHECK_ABOVE or reached is None:
            return None
        if reached >= opening - OPEN_SHORTFALL:
            return None
        if attempt == 0:
            stopped = await ctx.station.arm(ctx.arm).stop()
            if stopped.outcome in HALT_OUTCOMES:
                return check_move(stopped)
    return SkillResult.error(
        f"the gripper didn't open: asked for {opening:.2f}, it stopped at "
        f"{reached:.2f}",
        detail=result.detail,
        hint="look at the wrist camera for something between the jaws",
    )


async def _measured_opening(ctx: ArmContext) -> float | None:
    """The gripper opening (0 closed, 1 open) as the station reports it.

    The station scales the jaw angle by this arm's own closed and open angles.
    Dividing the command record's raw angle by the simulator's 1.5 rad instead
    read a real arm's gripper (closed -0.12 rad, open -2.03 rad) at -0.70 when
    it had opened to 0.49, and stopped a pick that was going fine."""
    state = await ctx.station.arm(ctx.arm).state()
    return None if state.gripper_opening is None else float(state.gripper_opening)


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


def _grown(
    before: tuple[int, int, int, int], after: tuple[int, int, int, int]
) -> float:
    """Area of `after` over area of `before`: below 1 it shrank."""
    a = max(1, (before[2] - before[0]) * (before[3] - before[1]))
    b = max(1, (after[2] - after[0]) * (after[3] - after[1]))
    return b / a


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over union of two pixel boxes."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _silhouette_offset_and_width(
    found: Located, grip_px: np.ndarray, along: np.ndarray
) -> tuple[float, float | None] | None:
    """(Object's centre along `along`, its extent there or None), in pixels,
    from its outline through the grip point; None if there is no clean
    outline or `along` is too slanted to read on one row or column."""
    if max(abs(along[0]), abs(along[1])) < AXIS_ALIGNED:
        return None
    mask = object_mask(found.frame.image_bgr, found.box_px)
    if mask is None:
        return None
    x1, y1, x2, y2 = found.box_px
    horizontal = abs(along[0]) >= abs(along[1])
    if horizontal:
        span = span_on_row(mask, grip_px[1], found.box_px, grip_px[0])
        limit = mask.shape[1]
    else:  # read down a column: transpose the image and the box
        span = span_on_row(mask.T, grip_px[0], (y1, x1, y2, x2), grip_px[1])
        limit = mask.shape[0]
    if span is None:
        return None
    low, high = span
    # Touching the image edge: part of it is out of view on this line.
    if low <= 1 or high >= limit - 1:
        return None
    axis = 0 if horizontal else 1
    # The outline's middle on that line, as a position along `along` (which is
    # nearly this image axis), and its extent measured the same way.
    point = np.array(grip_px, dtype=float)
    point[axis] = (low + high) / 2
    return float(point @ along), (high - low) * abs(float(along[axis]))


def _hover_estimate(found: Located, planned: np.ndarray) -> np.ndarray:
    """Where the object stands, from the plan and the hover view together.

    If the wrist and scene cameras agree, average their mean with the plan:
    either can be ~10 mm off. If not, one of them is probably wrong, so take
    the median of the plan, the wrist camera's and the scene camera's
    estimates: averaging let one bad reading through (with the arm hovering
    over a bottle the scene camera put it 41 mm short, and the pick closed on
    its near edge and knocked it over)."""
    plan = _with_height(planned, 0.0)
    best = found.best_point_m
    if found.both_views_agree and best is not None:
        return (best + plan) / 2
    # The arm hovering over the object often hides it from the scene camera,
    # which then boxes something else (on the real arm: a point by the base,
    # its ray 109 mm from the wrist's); the median then let the wrist's
    # close-up, short on tall objects, decide, and the pick stopped 46 mm off.
    scene = found.scene_point_m
    if (
        scene is not None
        and float(np.linalg.norm(scene[:2] - plan[:2])) > REFINE_LIMIT_M
    ):
        scene = None
    estimates = [point for point in (found.table_point_m, scene) if point is not None]
    if len(estimates) < 2:
        return (estimates[0] + plan) / 2 if estimates else plan
    return np.median(np.array([plan, *estimates]), axis=0)


REUSE_SIGHTING_S = 30.0
REUSE_JOINT_TOLERANCE_RAD = 0.01


def _recent_sighting(
    ctx: ArmContext, target: Target, joints: list[float]
) -> Located | None:
    """The last `locate` result if it is of this target, under REUSE_SIGHTING_S
    old and taken from where the arm still is: a dry run after look_at reuses
    the wrist sighting without another item search."""
    if ctx.last_located is None or target.label is None:
        return None
    when, found = ctx.last_located
    if time.time() - when > REUSE_SIGHTING_S or not same_thing(
        found.label, target.label
    ):
        return None
    moved = max(abs(a - b) for a, b in zip(joints, found.frame.joints_rad, strict=True))
    return found if moved <= REUSE_JOINT_TOLERANCE_RAD else None


def _rim_wall(args: GraspInput) -> float | None:
    return None if args.rim_wall_mm is None else args.rim_wall_mm / 1000


FORWARD_STEP_M = 0.03
MAX_FORWARD_STEPS = 2
"""Steps out when the object runs off the far edge of the pre-grasp view
(together within PRE_GRASP_REFINE_LIMIT_M)."""
FAR_EDGE_MARGIN = 0.02
"""A box this close (share of the image size) to an edge touches it."""


def _beyond_far_edge(ctx: ArmContext, found: Located, grasp: GraspPlan) -> bool:
    """Whether the object's box touches the image edge that lies further out
    along the heading from the pan axis (the camera geometry says which edge
    that is), i.e. part of it is beyond the view, further out than planned."""
    heading = heading_from_pan_axis(grasp.object_m)
    p = ctx.calibration.project_world_points(
        found.frame.tool, np.array([grasp.object_m, grasp.object_m + 0.01 * heading])
    )
    direction = p[1] - p[0]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return False
    dx, dy = direction / norm
    height, width = found.frame.image_bgr.shape[:2]
    x1, y1, x2, y2 = found.box_px
    mx, my = FAR_EDGE_MARGIN * width, FAR_EDGE_MARGIN * height
    return bool(
        (dx > 0.5 and x2 >= width - mx)
        or (dx < -0.5 and x1 <= mx)
        or (dy > 0.5 and y2 >= height - my)
        or (dy < -0.5 and y1 <= my)
    )


LOW_OBJECT_M = 0.05
"""Forward corrections are measured only for objects lower than this: the
outline's centre of a tall one sits well above the grip height."""


def _forward_offset(ctx: ArmContext, found: Located, grasp: GraspPlan) -> float:
    """How far forward (along the heading from the pan axis) of the plan the
    object is, from its outline's centre at the pre-grasp view; 0 if it can't
    tell. Two pick tries came in 3 cm short of a tape roll and an extrusion;
    sideways was already corrected here, forward wasn't."""
    height = found.height_m
    if height is None or height > LOW_OBJECT_M or found.cut_off:
        return 0.0
    mask = object_mask(found.frame.image_bgr, found.box_px)
    if mask is None:
        return 0.0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0
    centre_px = np.array([xs.mean(), ys.mean()])
    ref = np.array([grasp.object_m[0], grasp.object_m[1], height / 2])
    sideways, heading = sideways_unit(ref), heading_from_pan_axis(ref)
    p = ctx.calibration.project_world_points(
        found.frame.tool, np.array([ref, ref + 0.01 * sideways, ref + 0.01 * heading])
    )
    jacobian = np.column_stack([p[1] - p[0], p[2] - p[0]])  # pixels per cm
    if abs(np.linalg.det(jacobian)) < 1.0:
        return 0.0
    _, forward_cm = np.linalg.solve(jacobian, centre_px - p[0])
    return float(forward_cm) * 0.01
