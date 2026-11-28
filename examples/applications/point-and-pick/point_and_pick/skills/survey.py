"""Agent skills for surveying with the wrist camera: `observe_workspace` and `find_item`.

`observe_workspace`: go to the survey pose, turn the base through the front
half taking a photo at each turn, list the objects in all the photos with
one vision-model call (see workspace.py), and end facing straight ahead.

`find_item`: go up to the survey pose (keeping the base's turn) and look in
the current view; if it isn't there, look it up in the survey (redone first
if missing or older than SURVEY_STALE_S), turn the base so it sits at the
image's centre and find it there; if the survey doesn't have it, survey once
more, then report that it can't be found and what was seen. On success the
wrist tracker follows it, ready for a pick.

Both move the arm in one call: each move is still checked by the station,
capped at the contact speed, and turns only the base at the survey pose.
"""

from point_and_pick.skills.arm import ArmContext, Located, Target, locate
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.workspace import SURVEY_STALE_S, Survey, go_high, sweep


class ObserveInput(SkillInput):
    pass


class ObserveWorkspace(Skill[ObserveInput]):
    name = "observe_workspace"
    description = (
        "Survey the table with the wrist camera: move high, turn the base "
        "through the front 180 degrees taking photos, and list every pickable "
        "object with where it was seen (base turn, rough table position). "
        "Use it to answer what is on the table, or before finding something."
    )
    input_model = ObserveInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: ObserveInput) -> SkillResult:
        survey = await sweep(self._ctx)
        if isinstance(survey, SkillResult):
            return survey
        return SkillResult(
            {
                "items": survey.summary(),
                "views": [round(turn) for turn, _ in survey.frames],
                "model_seconds": round(survey.model_seconds, 1),
            },
            cameras={f"turn_{turn:+.0f}": frame.jpeg for turn, frame in survey.frames},
        )


class FindInput(SkillInput):
    target: Target


class FindItem(Skill[FindInput]):
    name = "find_item"
    description = (
        "Find an item with the wrist camera: move high and look; if it isn't in "
        "view, use the workspace survey (made or refreshed if needed) to turn "
        "the base towards it and box it. Says so if it can't be found. Use it "
        "before picking something that may not be in the wrist view."
    )
    input_model = FindInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: FindInput) -> SkillResult:
        ctx = self._ctx
        description = args.target.label
        if description is None:
            return SkillResult.error("give the item's label")
        failed = await go_high(ctx, keep_turn=True)
        if failed is not None:
            return failed
        found = await locate(ctx, Target(label=description))
        if isinstance(found, Located) and not found.cut_off:
            return _found(found, "in view after moving up")

        survey = ctx.workspace if isinstance(ctx.workspace, Survey) else None
        fresh = survey is not None and survey.age_s < SURVEY_STALE_S
        for attempt in range(2):
            if not fresh or attempt == 1:
                result = await sweep(ctx)
                if isinstance(result, SkillResult):
                    return result
                survey = result
            assert survey is not None
            item = survey.best_match(description)
            if item is not None and item.face_joints is not None:
                failed = await ctx.move(item.face_joints)
                if failed is not None:
                    return failed
                found = await locate(ctx, Target(label=item.label))
                if isinstance(found, Located):
                    return _found(
                        found, f"turned to where the survey saw {item.label!r}"
                    )
            if not fresh:
                break  # this survey was just made; don't make another
        seen = [] if survey is None else [item.label for item in survey.items]
        return SkillResult.error(
            f"can't find {description!r}",
            survey_saw=seen,
            hint="it may be out of the survey's view or reach",
        )


def _found(found: Located, how: str) -> SkillResult:
    return SkillResult(
        {"found": True, "how": how, **found.summary()},
        cameras={"wrist": found.frame.jpeg},
    )
