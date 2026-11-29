"""`look_at`: turn the robot's base so the wrist camera faces an item.

The two cameras have separate jobs. The scene camera (the phone) only says
which way the item is: it boxes the item and places it on the table, and that
direction is all it is used for. The arm then turns its shoulder pan, and
nothing else, until the item sits at the horizontal centre of the wrist
camera's image (the camera's own calibration decides the angle: on arm
5B7B008348 the camera sits 66 mm to one side of the tool, so aiming the tool
point would leave the item off-centre). From then on the wrist camera does
all the control: finding the item, hover, centring, grasp.

A pan turn sweeps the fingertips sideways at their current height, so the
turn is refused when they are low (TURN_CLEARANCE_M); raise the arm first.

Moves the arm, so it runs as a dry run first (the turn, in degrees, and a
plan_id), then the real run with that plan_id.
"""

import math
import time
from typing import cast

import numpy as np

from point_and_pick.camera_intrinsics import project_points
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.rigid_transforms import invert
from point_and_pick.skills.arm import (
    CONTACT_SPEED_RAD_S,
    ArmContext,
    Plan,
    Target,
    find_in_scene,
    locate,
)
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.wrist_camera import WristCameraCalibration

PAN = 0
MAX_TURN_RAD = math.radians(120)
"""Largest pan turn one look may make."""
DEFAULT_HALF_HEIGHT_M = 0.02
"""Aim this high above the table point when the scene camera gives no height."""
TURN_CLEARANCE_M = 0.05
"""The fingertips must be at least this high: the turn sweeps them sideways."""
SEARCH_STEP_RAD = math.radians(1.0)


class LookAtInput(SkillInput):
    target: Target
    dry_run: bool = True
    plan_id: str | None = None


class LookAt(Skill[LookAtInput]):
    name = "look_at"
    description = (
        "Find an item with the scene camera (by item number or label) and turn "
        "the robot's base (shoulder pan only) so the wrist camera faces it, then "
        "find it in the wrist view. The scene camera is used only for the "
        "direction; everything after uses the wrist camera. Use it when the item "
        "isn't in the wrist view. Dry run first (dry_run=true: nothing moves; "
        "returns the turn and a plan_id), then dry_run=false with that plan_id."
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
            return SkillResult.error(
                seen,
                hint="if the arm is between the scene camera and the item, "
                "move it out of the way first",
            )
        if seen.table_point_m is None:
            return SkillResult(
                {"error": "the scene camera can't place it on the table"},
                is_error=True,
                cameras={"scene": seen.jpeg},
            )
        point = seen.table_point_m + np.array(
            [0.0, 0.0, (seen.height_m or 2 * DEFAULT_HALF_HEIGHT_M) / 2]
        )
        kinematics = await ctx.kinematics()
        tool_height = float(kinematics.world_from_tool(joints)[2, 3])
        if tool_height < TURN_CLEARANCE_M:
            return SkillResult.error(
                f"the fingertips are {tool_height * 1000:.0f} mm up; a base turn "
                "would sweep them across the table",
                hint="raise the arm first (a hover or look pose), then look again",
            )
        turned = pan_to_face(ctx.calibration, kinematics, joints, point)
        if turned is None:
            return SkillResult(
                {
                    "error": "no base turn within limits brings it in front of the "
                    "wrist camera",
                    "scene_position_mm": _mm(point),
                },
                is_error=True,
                cameras={"scene": seen.jpeg},
            )
        pan_change = math.degrees(turned[PAN] - joints[PAN])
        pixel = _pixel(ctx.calibration, kinematics, turned, point)
        rows = ctx.calibration.intrinsics.image_height
        if pixel is not None and not 0 <= pixel[1] < rows:
            # Only the base turns, so the camera's tilt stays: if the item
            # would land above or below the image, turning alone won't find it.
            where = "below" if pixel[1] >= rows else "above"
            return SkillResult(
                {
                    "error": f"after a {pan_change:+.0f} deg base turn it would be "
                    f"{where} the wrist camera's view (row {pixel[1]:.0f} of {rows})",
                    "scene_position_mm": _mm(point),
                    "hint": "move the arm to a pose whose camera looks at that "
                    "distance first (a hover over the table), then look again",
                },
                is_error=True,
                cameras={"scene": seen.jpeg},
            )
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
                "steps": [
                    {
                        "step": 1,
                        "action": f"turn the base (shoulder pan) {pan_change:+.0f} deg; "
                        "no other joint moves",
                        "speed_rad_s": CONTACT_SPEED_RAD_S,
                        "expected": f"{seen.label} at the image's horizontal centre"
                        + (
                            ""
                            if pixel is None
                            else f", near row {pixel[1]:.0f} of "
                            f"{ctx.calibration.intrinsics.image_height}"
                        ),
                    },
                    {"step": 2, "action": "find it in the wrist view"},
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
        failed = await ctx.move(cast(list[float], plan.payload["joints"]))
        if failed is not None:
            return failed
        found = await locate(ctx, Target(label=str(plan.payload["label"])), rebox=True)
        if isinstance(found, str):
            return SkillResult.error(
                f"turned, but the wrist camera doesn't see it: {found}",
                hint="it may be nearer or farther than the wrist camera's view "
                "from this height",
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


def pan_to_face(
    calibration: WristCameraCalibration,
    kinematics: ArmKinematics,
    joints: list[float],
    point: np.ndarray,
) -> list[float] | None:
    """`joints` with only the shoulder pan changed so `point` lands at the
    wrist image's horizontal centre (in front of the camera), within
    MAX_TURN_RAD and the joint limits; None if no such pan."""
    centre_x = float(calibration.intrinsics.camera_matrix[0, 2])
    start = np.asarray(joints, dtype=float)

    def offset(pan: float) -> float | None:
        trial = start.copy()
        trial[PAN] = pan
        u = _pixel(calibration, kinematics, list(trial), point)
        return None if u is None else u[0] - centre_x

    low = max(start[PAN] - MAX_TURN_RAD, kinematics.lower[PAN] + 0.01)
    high = min(start[PAN] + MAX_TURN_RAD, kinematics.upper[PAN] - 0.01)
    pans = np.arange(low, high + SEARCH_STEP_RAD, SEARCH_STEP_RAD)
    values = [offset(float(p)) for p in pans]
    best: tuple[float, float] | None = None  # (|offset|, pan)
    for i in range(len(pans) - 1):
        a, b = values[i], values[i + 1]
        if a is None or b is None or (a > 0) == (b > 0):
            continue
        # Bisect the sign change for the exact pan.
        lo, hi, flo = float(pans[i]), float(pans[i + 1]), a
        for _ in range(30):
            mid = (lo + hi) / 2
            fm = offset(mid)
            if fm is None:
                break
            if (fm > 0) == (flo > 0):
                lo, flo = mid, fm
            else:
                hi = mid
        pan = (lo + hi) / 2
        turn = abs(pan - start[PAN])
        if best is None or turn < best[0]:
            best = (turn, pan)
    if best is None:
        return None
    result = list(start)
    result[PAN] = best[1]
    return [float(v) for v in result]


def _pixel(
    calibration: WristCameraCalibration,
    kinematics: ArmKinematics,
    joints: list[float],
    point: np.ndarray,
) -> tuple[float, float] | None:
    """Where `point` appears in the wrist image at `joints`; None if behind it."""
    camera_from_world = invert(
        kinematics.world_from_tool(joints) @ calibration.tool_from_camera
    )
    in_camera = camera_from_world @ np.append(point, 1.0)
    if in_camera[2] <= 0.01:
        return None
    u, v = project_points(calibration.intrinsics, camera_from_world, np.array([point]))[
        0
    ]
    return float(u), float(v)


def _mm(point: np.ndarray) -> list[int]:
    return [round(v * 1000) for v in point]
