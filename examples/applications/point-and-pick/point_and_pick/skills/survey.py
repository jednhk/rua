"""Skills around the observe pose and the shared context, for the two agents.

The observe pose: tool high and close to the base, camera tilted down at the
table, image upright (workspace.py). "Look at angle X" always means: go to the
observe pose and turn only the shoulder pan to X (+ = the robot's left).
What was seen where lives in the shared context (shared_context.py), keyed by
that angle, written by both cameras.

Wrist agent (moves the arm): go_observe, observe_workspace, find_item,
context_read (plus locate, the picks and stop elsewhere).
Scene agent (never moves the arm): scene_observe, request_look,
context_read. request_look hands the wrist agent an event; the wrist agent
decides and moves, so the arm keeps a single owner.
"""

from collections.abc import Callable

from pydantic import Field

from point_and_pick.shared_context import SharedContext
from point_and_pick.skills.arm import ArmContext, Located, Target, locate
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.workspace import (
    go_high,
    go_observe,
    high_search_pose,
    move_to_pose_safely,
    pitch_scan_poses,
    scene_items,
    sweep,
)

ANGLE_FIELD = Field(
    ge=-110,
    le=110,
    description="Base angle in degrees at the observe pose (+ = the robot's left).",
)


class NoInput(SkillInput):
    pass


class AngleInput(SkillInput):
    angle_deg: float = ANGLE_FIELD


class GoObserve(Skill[AngleInput]):
    name = "go_observe"
    description = (
        "Move to the observe pose (high, camera tilted down at the table) turned "
        "to a base angle; only the shoulder pan turns once there. Use it to look "
        "at an angle from the shared context or a scene request."
    )
    input_model = AngleInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: AngleInput) -> SkillResult:
        failed = await go_observe(self._ctx, args.angle_deg)
        if failed is not None:
            return failed
        frame = await self._ctx.wrist_frame()
        return SkillResult(
            {"at_angle_deg": args.angle_deg}, cameras={"wrist": frame.jpeg}
        )


class ObserveWorkspace(Skill[NoInput]):
    name = "observe_workspace"
    description = (
        "Inspect the table in front of the arm by moving back and up to the highest "
        "pose and tilting the wrist camera down and up (no 180-degree base sweep), "
        "then list every pickable object in the shared context."
    )
    input_model = NoInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: NoInput) -> SkillResult:
        survey = await sweep(self._ctx)
        if isinstance(survey, SkillResult):
            return survey
        return SkillResult(
            {
                "items": survey.summary(),
                "views": [round(turn) for turn, _ in survey.frames],
                "model_seconds": round(survey.model_seconds, 1),
            },
            cameras={
                f"view_{idx}": frame.jpeg
                for idx, (_, frame) in enumerate(survey.frames, start=1)
            },
        )


class FindInput(SkillInput):
    target: Target


class FindItem(Skill[FindInput]):
    name = "find_item"
    description = (
        "Find an item in front of the arm: look at the observe pose first; if not "
        "seen cleanly, move back and up to the highest pose and tilt the wrist "
        "camera down (closer) and up (further). Never does a 180-degree sweep."
    )
    input_model = FindInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: FindInput) -> SkillResult:
        if args.target.label is None:
            return SkillResult.error("give the item's label")
        found = await find_located(self._ctx, args.target.label)
        if isinstance(found, SkillResult):
            return found
        located, how = found
        return _found(located, how)


async def find_located(
    ctx: ArmContext, description: str
) -> tuple[Located, str] | SkillResult:
    """`find_item`'s steps (observe pose -> highest pulled-back pose -> pitch camera
    down/up). Never sweeps 180 deg horizontally."""
    fallback: tuple[Located, str] | None = None

    failed = await go_high(ctx, keep_turn=True)
    if failed is not None:
        return failed
    found = await locate(ctx, Target(label=description))
    if isinstance(found, Located):
        if not found.cut_off:
            return found, "in view at the observe pose"
        fallback = (found, "near the frame edge at the observe pose")

    _log(
        ctx,
        f"Find: {description!r} not cleanly in view at observe pose; moving back and higher",
    )
    high_joints = await high_search_pose(ctx)
    if isinstance(high_joints, str):
        if fallback is not None:
            return fallback
        return SkillResult.error(high_joints)

    kinematics = await ctx.kinematics()
    scan_poses = pitch_scan_poses(ctx, kinematics, high_joints)
    for label, joints in scan_poses:
        _log(ctx, f"Find: checking {label} for {description!r}")
        failed = await move_to_pose_safely(ctx, joints)
        if failed is not None:
            if fallback is not None:
                return fallback
            return failed
        found = await locate(ctx, Target(label=description))
        if isinstance(found, Located):
            if not found.cut_off:
                return found, f"found from {label}"
            if fallback is None:
                fallback = (found, f"near edge from {label}")

    if fallback is not None:
        return fallback

    _log(ctx, f"Find: {description!r} not visible from observe, high, or pitched views")
    return SkillResult.error(
        f"can't find {description!r}",
        hint="it may be outside the camera view in front of the arm",
    )


class ContextRead(Skill[NoInput]):
    name = "context_read"
    description = (
        "What is around the robot, by base angle at the observe pose, from both "
        "cameras, and how long ago each looked. Nothing moves."
    )
    input_model = NoInput

    def __init__(self, shared: SharedContext) -> None:
        self._shared = shared

    async def run(self, args: NoInput) -> SkillResult:
        return SkillResult(self._shared.by_angle())


class SceneObserve(Skill[NoInput]):
    name = "scene_observe"
    description = (
        "Look with the scene camera: list the pickable objects it sees, each at "
        "the base angle that would bring it into the wrist camera's view, and "
        "store them in the shared context. Nothing moves."
    )
    input_model = NoInput

    def __init__(self, ctx: ArmContext, shared: SharedContext) -> None:
        self._ctx = ctx
        self._shared = shared

    async def run(self, args: NoInput) -> SkillResult:
        items = await scene_items(self._ctx)
        if isinstance(items, str):
            return SkillResult.error(items)
        self._shared.update("scene", items)
        return SkillResult(
            {
                "items": [
                    {
                        "label": i.label,
                        "angle_deg": round(i.angle_deg),
                        "table_mm": i.table_mm,
                    }
                    for i in items
                ]
            }
        )


class LookInput(SkillInput):
    angle_deg: float = ANGLE_FIELD
    reason: str = Field(description="What to look for there, and why.")


class RequestLook(Skill[LookInput]):
    name = "request_look"
    description = (
        "Ask the wrist agent to go to the observe pose turned to a base angle and "
        "look (it decides and moves; you never move the arm)."
    )
    input_model = LookInput

    def __init__(self, send: Callable[[float, str], None]) -> None:
        self._send = send

    async def run(self, args: LookInput) -> SkillResult:
        self._send(args.angle_deg, args.reason)
        return SkillResult({"requested": True, "angle_deg": args.angle_deg})


def _found(found: Located, how: str) -> SkillResult:
    return SkillResult(
        {"found": True, "how": how, **found.summary()},
        cameras={"wrist": found.frame.jpeg},
    )


def _log(ctx: ArmContext, line: str) -> None:
    """A progress line for the operator (the GUI's log), if anyone listens."""
    log = getattr(ctx, "motion_log", None)
    if log is not None:
        log(line)
