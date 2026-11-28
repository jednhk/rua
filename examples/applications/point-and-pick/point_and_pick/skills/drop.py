"""The drop skills: `track_n_drop_top` and `track_n_drop_side`.

Put down what the gripper holds onto or into a target the wrist camera can
find ("the checkerboard paper", "the white tape roll"), in one agent call:

  1. check something is held (the gripper is stopped on it);
  2. find the target as find_item does (observe pose, current view, then the
     shared context by angle);
  3. plan, all before moving: a point DROP_ABOVE_M above the release point,
     the way straight down to it every STEP_M, and a point LIFT_M above it
     once released, each solved by the station in one batch, at the most
     vertical tilt that works (top: fingers 0-60 deg from straight down;
     side: 50-90 deg, near level);
  4. travel above the target, go straight down at the contact speed, open,
     check it opened, lift away, and return to the observe pose.

The release point is the tool point (the fingertips) drop_height_mm above the
target's top: what is held hangs a little below the fingertips, so the
default leaves room for it.
"""

import numpy as np
from pydantic import Field

from point_and_pick.grasp_pose import (
    JAWS_FLIPPED,
    LIFT_M,
    STEP_M,
    TILTS_DEG,
    GraspKind,
    _solve,
    tool_rotation,
)
from point_and_pick.skills.arm import CONTACT_SPEED_RAD_S, ArmContext, Target
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.grasp import HELD_MIN_OPENING, _gripper, _measured_opening
from point_and_pick.skills.survey import find_located
from point_and_pick.workspace import go_high

DROP_ABOVE_M = 0.08
"""Start straight down from this far above the release point."""
RELEASE_OPENING = 0.7
DEFAULT_DROP_HEIGHT_MM = 40


class DropInput(SkillInput):
    target: Target = Field(
        description="Where to put it: something the wrist camera can see."
    )
    drop_height_mm: int = Field(
        DEFAULT_DROP_HEIGHT_MM,
        ge=15,
        le=200,
        description=(
            "Release this far above the target's top (mm), measured at the "
            "fingertips; what is held hangs a little below them."
        ),
    )


class _DropSkill(Skill[DropInput]):
    kind: GraspKind
    moves_arm = True
    input_model = DropInput

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: DropInput) -> SkillResult:
        ctx = self._ctx
        held = await _measured_opening(ctx)
        if held is None or held < HELD_MIN_OPENING:
            return SkillResult.error(
                "nothing is held: the gripper is closed",
                gripper_opening=None if held is None else round(held, 3),
            )
        if args.target.label is None:
            return SkillResult.error("give the target's label")
        found = await find_located(ctx, args.target.label)
        if isinstance(found, SkillResult):
            return found
        located, how = found
        if located.best_point_m is None:
            return SkillResult.error(
                "can't place the target on the table", located=located.summary()
            )
        top = located.best_height_m or 0.0
        release = np.array(
            [
                located.best_point_m[0],
                located.best_point_m[1],
                top + args.drop_height_mm / 1000,
            ]
        )
        plan = await _plan_drop(ctx, self.kind, release)
        if isinstance(plan, str):
            return SkillResult.error(plan, located=located.summary())
        path, lift, tilt = plan
        trace = [
            f"target {located.label!r} ({how}) at {_mm(release[:2])} mm, top {top * 1000:.0f} mm"
        ]

        failed = await ctx.travel(path[0])
        if failed is not None:
            return _stage(failed, "travelling", trace)
        for joints in path[1:]:
            failed = await ctx.move(joints, max_speed_rad_s=CONTACT_SPEED_RAD_S)
            if failed is not None:
                return _stage(failed, "lowering", trace)
        failed = await _gripper(ctx, RELEASE_OPENING)
        if failed is not None:
            return _stage(failed, "releasing", trace)
        trace.append(
            f"released {args.drop_height_mm} mm above it, fingers {tilt} deg from straight down"
        )
        failed = await ctx.move(lift, max_speed_rad_s=CONTACT_SPEED_RAD_S)
        if failed is not None:
            return _stage(failed, "released", trace)
        frame = await ctx.wrist_frame()
        await go_high(ctx, keep_turn=True)
        return SkillResult(
            {
                "stage_reached": "dropped",
                "target": located.label,
                "release_mm": _mm(release),
                "trace": trace,
            },
            cameras={"wrist": frame.jpeg},
        )


class TrackNDropTop(_DropSkill):
    name = "track_n_drop_top"
    kind: GraspKind = "top"
    description = (
        "Put down what the gripper holds onto or into a target (by label), "
        "lowering it from above with the fingers pointing down (tilting up to "
        "60 deg to reach far spots), then open and lift away. For dropping onto "
        "the table, a mat or into an open container."
    )


class TrackNDropSide(_DropSkill):
    name = "track_n_drop_side"
    kind: GraspKind = "side"
    description = (
        "Put down what the gripper holds onto or into a target (by label) with the "
        "fingers near level (50-90 deg from straight down), then open and lift "
        "away. For reaching over a rim or into something from the side."
    )


async def _plan_drop(
    ctx: ArmContext, kind: GraspKind, release: np.ndarray
) -> tuple[list[list[float]], list[float], int] | str:
    """(joints from above the release point down to it, joints lifted away,
    tilt) for the most vertical tilt whose poses all solve; else why not."""
    steps = round(DROP_ABOVE_M / STEP_M)
    down = [
        release + np.array([0.0, 0.0, DROP_ABOVE_M * (1 - k / steps)])
        for k in range(steps + 1)
    ]
    lift = release + np.array([0.0, 0.0, LIFT_M])
    sides = (-1.0, 1.0) if JAWS_FLIPPED else (1.0, -1.0)  # camera on top first
    combos, requests, exact = [], [], []
    for tilt in TILTS_DEG[kind]:
        for side in sides:
            combos.append(tilt)
            for point in [*down, lift]:
                requests.append((point, tool_rotation(point, tilt, side)))
                exact.append(bool(np.allclose(point, release)))
    answers = await _solve(ctx.station, ctx.arm, requests, exact)
    per = len(down) + 1
    for index, tilt in enumerate(combos):
        block = answers[index * per : (index + 1) * per]
        if all(joints is not None for joints in block):
            joints = [j for j in block if j is not None]
            return joints[:-1], joints[-1], tilt
    return (
        f"no {kind} drop reaches {_mm(release)} mm with the fingers "
        f"{min(TILTS_DEG[kind])}-{max(TILTS_DEG[kind])} deg from straight down"
    )


def _stage(failed: SkillResult, stage: str, trace: list[str]) -> SkillResult:
    return SkillResult(
        {**failed.data, "stage_reached": stage, "trace": trace},
        is_error=True,
        halt=failed.halt,
        interrupted=failed.interrupted,
    )


def _mm(point: np.ndarray) -> list[int]:
    return [round(v * 1000) for v in point]
