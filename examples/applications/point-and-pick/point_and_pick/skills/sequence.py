"""Fast-path pick, drop, and compound `pick_and_drop` execution.

Implements the streamlined pick-and-drop workflow with minimal LLM round-trips:
  - `auto_pick`: acquires the object once (current view at observe pose ->
    shared context by angle -> 5-photo sweep if needed), chooses `top` vs `side`
    from measured height and `lying_flat` when unspecified, plans all tilts in
    one station batch, and executes approach, close, and 6 cm lift.
  - `PickAndDrop`: executes pick followed by drop in a single agent tool call.
  - `parse_direct_intent`: dispatches unambiguous everyday pick, drop,
    pick-then-drop, and survey commands locally with **0 agent LLM calls**,
    deferring nuanced, hazardous, or direct-SDK requests to `gemini-4-carbon`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace
from typing import Any, Literal

from pydantic import Field

from point_and_pick.grasp_pose import GraspKind
from point_and_pick.sdk_fallback import run_sdk_fallback
from point_and_pick.skills.arm import ArmContext, Target
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.drop import (
    TrackNDropSide,
    TrackNDropTop,
)
from point_and_pick.skills.grasp import TrackNPickSide, TrackNPickTop, _recent_sighting
from point_and_pick.skills.router import SkillRouter
from point_and_pick.skills.survey import ObserveWorkspace, find_located
from point_and_pick.workspace import go_high

TALL_SIDE_THRESHOLD_M = 0.095
SDK_FALLBACK = os.environ.get("POINT_AND_PICK_SDK_FALLBACK", "1") != "0"
"""After a fast-path skill fails (not a halt), try once with direct SDK control."""
"""Standing objects at least this tall default to a side grasp on their body."""

COMPLEX_OR_UNSAFE_WORDS = frozenset(
    {
        "me",
        "my",
        "hand",
        "person",
        "give",
        "pass",
        "water",
        "coffee",
        "tea",
        "drink",
        "liquid",
        "glass",
        "fragile",
        "if",
        "unless",
        "whichever",
        "bigger",
        "smaller",
        "taller",
        "shorter",
        "nearest",
        "closest",
        "furthest",
        "between",
        "except",
        "dont",
        "don't",
        "not",
        "never",
        "mm",
        "cm",
        "deg",
        "degree",
        "degrees",
        "rad",
        "joint",
        "joints",
        "pose",
        "preview",
        "sequence",
        "gripper",
        "jaw",
        "halfway",
    }
)

PRONOUN_TARGETS = frozenset(
    {"it", "that", "this", "them", "one", "something", "anything"}
)

PICK_THEN_DROP_RE = re.compile(
    r"^(?:please\s+)?(?:pick(?:\s+up)?|grab|get|take)\s+(?P<pick>.+?)\s+"
    r"(?:and\s+|then\s+)(?:put|place|drop|set)\s+(?:it\s+)?(?:down\s+)?"
    r"(?:on(?:to)?|in(?:to)?)\s+(?P<drop>.+?)[.?!]*$",
    re.IGNORECASE,
)
PICK_RE = re.compile(
    r"^(?:please\s+)?(?:pick(?:\s+up)?|grab|get)\s+(?P<pick>.+?)[.?!]*$",
    re.IGNORECASE,
)
DROP_RE = re.compile(
    r"^(?:please\s+)?(?:put|place|drop|set)\s+(?:(?:it|what\s+you(?:'re|\s+are)\s+holding)\s+)?"
    r"(?:down\s+)?(?:on(?:to)?|in(?:to)?)\s+(?P<drop>.+?)[.?!]*$",
    re.IGNORECASE,
)
DROP_BARE_TABLE_RE = re.compile(
    r"^(?:please\s+)?(?:put|place|drop|set)\s+(?:it|what\s+you(?:'re|\s+are)\s+holding)\s+down[.?!]*$",
    re.IGNORECASE,
)
SURVEY_RE = re.compile(
    r"^(?:what(?:'s|\s+is)\s+on\s+the\s+(?:table|desk)|survey(?:\s+the)?\s+(?:table|workspace))[.?!]*$",
    re.IGNORECASE,
)
HI_RE = re.compile(
    r"^(?:(?:say\s+)?(?:hi|hello|hey)|wave(?:\s+(?:hi|hello))?)[.?!]*$",
    re.IGNORECASE,
)
POINT_RE = re.compile(
    r"^(?:please\s+)?(?:which(?:\s+one)?\s+is|where(?:'s|\s+is)|point\s+(?:at|to))\s+(?P<pick>.+?)[.?!]*$",
    re.IGNORECASE,
)
SIDE_SUFFIX_RE = re.compile(
    r"\s+from\s+(?:the\s+)?(?P<kind>top|above|side)$", re.IGNORECASE
)
DIRECTION_SUFFIX_RE = re.compile(
    r"\s+(?:to\s+the\s+|on\s+the\s+)(?P<dir>left|right)$", re.IGNORECASE
)


@dataclass(frozen=True)
class DirectIntent:
    kind: Literal["pick", "drop", "pick_and_drop", "survey", "hi", "point"]
    pick_label: str | None = None
    pick_kind: GraspKind | None = None
    drop_label: str | None = None
    drop_angle_deg: float | None = None


class PickAndDropInput(SkillInput):
    target: Target = Field(description="Object to pick up (by label).")
    drop_target: Target = Field(
        description='Where to put it down (a named place or "table").'
    )
    pick_kind: Literal["auto", "top", "side"] = Field(
        "auto",
        description="Grasp direction: 'auto' chooses top for short/flat objects and side for tall upright ones.",
    )
    drop_kind: GraspKind = Field(
        "top",
        description="Drop approach: 'top' lowers from above; 'side' keeps fingers near level.",
    )
    angle_deg: float | None = Field(
        None,
        ge=-110,
        le=110,
        description="Optional base angle at the observe pose for the drop (+ = robot's left).",
    )
    drop_height_mm: int | None = Field(
        None,
        ge=0,
        le=200,
        description="Release height above the drop target's top (mm); unset places it neatly.",
    )


class PickAndDrop(Skill[PickAndDropInput]):
    name = "pick_and_drop"
    description = (
        "Pick up `target` and immediately place it onto/into `drop_target` in one "
        "tool call (checks that the object is held after lifting before moving to "
        "drop). Prefer this whenever the user asks to both pick and place in one request."
    )
    input_model = PickAndDropInput
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx

    async def run(self, args: PickAndDropInput) -> SkillResult:
        if args.target.label is None:
            return SkillResult.error("give target.label for pick_and_drop")
        if args.drop_target.label is None:
            return SkillResult.error("give drop_target.label for pick_and_drop")
        chosen_kind: GraspKind | None = (
            None if args.pick_kind == "auto" else args.pick_kind
        )
        picked = await auto_pick(self._ctx, args.target.label, kind=chosen_kind)
        if picked.is_error or picked.halt or picked.interrupted:
            return picked
        if not picked.data.get("probably_holding"):
            return SkillResult(
                {
                    "error": f"lifted after closing on {args.target.label!r}, but nothing appears held (gripper opening {picked.data.get('gripper_opening')}); skipped drop",
                    "pick": picked.data,
                },
                is_error=True,
                cameras=picked.cameras,
            )
        drop_skill = (
            TrackNDropSide(self._ctx)
            if args.drop_kind == "side"
            else TrackNDropTop(self._ctx)
        )
        dropped = await drop_skill.call(
            {
                "target": {"label": args.drop_target.label},
                "angle_deg": args.angle_deg,
                "drop_height_mm": args.drop_height_mm,
            }
        )
        if dropped.is_error or dropped.halt or dropped.interrupted:
            dropped.data["pick"] = picked.data
            return dropped
        return SkillResult(
            {
                "stage_reached": "picked_and_dropped",
                "picked": args.target.label,
                "pick_grasp": picked.data.get("grasp"),
                "dropped_on": dropped.data.get("target"),
                "release_mm": dropped.data.get("release_mm"),
            },
            cameras=dropped.cameras,
        )


async def auto_pick(
    ctx: ArmContext,
    label: str,
    *,
    kind: GraspKind | None = None,
) -> SkillResult:
    """Acquire `label` once, choose top vs side from geometry if `kind` is None,
    and execute the full pick (Steps 1 & 3-8)."""
    moved = await go_high(ctx, keep_turn=True)
    if moved is not None:
        return moved
    joints = await ctx.joints()
    found = _recent_sighting(ctx, Target(label=label), joints)
    if found is None:
        searched = await find_located(ctx, label)
        if isinstance(searched, SkillResult):
            return searched
        found, _ = searched
    # `found` is now cached in `ctx.last_located` at the current joints, so the
    # chosen pick skill reuses it immediately with 0 extra vision calls.
    resolved_kind = kind
    grip_height_mm: int | None = None
    if resolved_kind is None:
        height = found.best_height_m
        if (
            not found.lying_flat
            and height is not None
            and height >= TALL_SIDE_THRESHOLD_M
        ):
            resolved_kind = "side"
            grip_height_mm = max(20, min(200, round(height * 450)))
        else:
            resolved_kind = "top"
    elif resolved_kind == "side":
        height = found.best_height_m or 0.12
        grip_height_mm = max(20, min(200, round(height * 450)))

    primary: Skill[Any] = (
        TrackNPickSide(ctx) if resolved_kind == "side" else TrackNPickTop(ctx)
    )
    payload: dict[str, object] = {"target": {"label": label}}
    if grip_height_mm is not None:
        payload["grip_height_mm"] = grip_height_mm
    result = await primary.call(payload)
    # If auto-selected side couldn't reach (e.g. far out), try top before failing
    # because the arm hasn't moved yet when preview fails.
    if (
        kind is None
        and result.is_error
        and not result.halt
        and "stage_reached" not in result.data
        and resolved_kind == "side"
    ):
        return await TrackNPickTop(ctx).call({"target": {"label": label}})
    return result


def parse_direct_intent(text: str) -> DirectIntent | None:
    """Return a zero-LLM DirectIntent for unambiguous everyday commands, or None."""
    stripped = text.strip()
    if not stripped:
        return None
    if HI_RE.match(stripped):
        return DirectIntent(kind="hi")
    if SURVEY_RE.match(stripped):
        return DirectIntent(kind="survey")
    words = {
        w.strip(".,!?;:\"'()[]{}").lower()
        for w in stripped.split()
        if w.strip(".,!?;:\"'()[]{}")
    }
    if words & COMPLEX_OR_UNSAFE_WORDS or any(ch.isdigit() for ch in stripped):
        return None
    point_match = POINT_RE.match(stripped)
    if point_match:
        point_label, _ = _clean_pick_target(point_match.group("pick"))
        if _valid_object_label(point_label):
            return DirectIntent(kind="point", pick_label=point_label)
        return None
    if "?" in stripped:
        return None

    both = PICK_THEN_DROP_RE.match(stripped)
    if both:
        pick_label, pick_kind = _clean_pick_target(both.group("pick"))
        drop_label, drop_angle = _clean_drop_target(both.group("drop"))
        if _valid_object_label(pick_label) and _valid_drop_label(drop_label):
            return DirectIntent(
                kind="pick_and_drop",
                pick_label=pick_label,
                pick_kind=pick_kind,
                drop_label=drop_label,
                drop_angle_deg=drop_angle,
            )
        return None

    if DROP_BARE_TABLE_RE.match(stripped):
        return DirectIntent(kind="drop", drop_label="table", drop_angle_deg=None)

    drop = DROP_RE.match(stripped)
    if drop:
        drop_label, drop_angle = _clean_drop_target(drop.group("drop"))
        if _valid_drop_label(drop_label):
            return DirectIntent(
                kind="drop", drop_label=drop_label, drop_angle_deg=drop_angle
            )
        return None

    pick = PICK_RE.match(stripped)
    if pick:
        pick_label, pick_kind = _clean_pick_target(pick.group("pick"))
        if _valid_object_label(pick_label):
            return DirectIntent(kind="pick", pick_label=pick_label, pick_kind=pick_kind)
    return None


async def execute_direct_intent(
    ctx: ArmContext, router: SkillRouter, intent: DirectIntent
) -> tuple[str, SkillResult]:
    """Run a parsed DirectIntent under `router.motion_lock()` with 0 LLM calls;
    if the skill fails (not a halt), once with direct SDK control and the
    fallback model (sdk_fallback.py, Hebbian's harness)."""
    reply, result = await _execute_direct_intent(ctx, router, intent)
    if not result.is_error or result.halt or result.interrupted or not SDK_FALLBACK:
        return reply, result
    async with router.motion_lock():
        summary, halted = await run_sdk_fallback(
            ctx.station,
            ctx.lease,
            ctx.arm,
            [ctx.camera],
            describe_intent(intent),
            reply,
            log=getattr(ctx, "motion_log", None) or print,
        )
    result = replace(result, data={**result.data, "fallback": summary}, halt=halted)
    return f"{reply} | {summary}", result


def describe_intent(intent: DirectIntent) -> str:
    """The command a DirectIntent stands for, for the fallback model."""
    side = (
        f" to the {'left' if (intent.drop_angle_deg or 0) > 0 else 'right'}"
        if intent.drop_angle_deg
        else ""
    )
    match intent.kind:
        case "hi":
            return "Greet the operator and wave hello, then return to observe pose."
        case "point":
            return f"Locate the {intent.pick_label} and hover ~3 cm above it to point it out."
        case "survey":
            return "Survey the table and list what is on it."
        case "pick":
            return f"Pick up the {intent.pick_label} and lift it."
        case "drop":
            return f"Put what the gripper holds down on the {intent.drop_label}{side}."
        case _:
            return f"Pick up the {intent.pick_label} and put it on the {intent.drop_label}{side}."


async def _execute_direct_intent(
    ctx: ArmContext, router: SkillRouter, intent: DirectIntent
) -> tuple[str, SkillResult]:
    from point_and_pick.skills.demo_actions import PointAtItem, WaveHi

    async with router.motion_lock():
        if intent.kind == "hi":
            res = await WaveHi(ctx).call({})
            return format_skill_reply("wave_hi", res), res
        if intent.kind == "point":
            assert intent.pick_label is not None
            res = await PointAtItem(ctx).call({"target": {"label": intent.pick_label}})
            return format_skill_reply("point_at_item", res), res
        if intent.kind == "survey":
            res = await ObserveWorkspace(ctx).call({})
            return format_skill_reply("observe_workspace", res), res
        if intent.kind == "pick":
            assert intent.pick_label is not None
            res = await auto_pick(ctx, intent.pick_label, kind=intent.pick_kind)
            return format_skill_reply("track_n_pick_top", res), res
        if intent.kind == "drop":
            assert intent.drop_label is not None
            res = await TrackNDropTop(ctx).call(
                {
                    "target": {"label": intent.drop_label},
                    "angle_deg": intent.drop_angle_deg,
                }
            )
            return format_skill_reply("track_n_drop_top", res), res
        assert intent.pick_label is not None
        assert intent.drop_label is not None
        res = await PickAndDrop(ctx).call(
            {
                "target": {"label": intent.pick_label},
                "drop_target": {"label": intent.drop_label},
                "pick_kind": intent.pick_kind or "auto",
                "angle_deg": intent.drop_angle_deg,
            }
        )
        return format_skill_reply("pick_and_drop", res), res


def format_skill_reply(tool_name: str, result: SkillResult | dict[str, object]) -> str:
    """Format a concise operator reply directly from a terminal skill outcome
    (eliminates the post-execution LLM round-trip)."""
    data = result.data if isinstance(result, SkillResult) else result
    is_err = (
        result.is_error if isinstance(result, SkillResult) else bool(data.get("error"))
    )
    if is_err:
        err = data.get("error", "action failed")
        detail = data.get("detail")
        return f"Stopped: {err}" + (f" ({detail})" if detail else "")

    if tool_name in ("track_n_pick_top", "track_n_pick_side"):
        opening = data.get("gripper_opening")
        holding = data.get("probably_holding")
        grip = data.get("grip_mm")
        hold_txt = (
            f"holding (jaw opening {opening})"
            if holding
            else f"lifted, grip uncertain (jaw opening {opening})"
        )
        return f"Lifted 6 cm at {grip} mm — {hold_txt}. Ready to drop."

    if tool_name in ("track_n_drop_top", "track_n_drop_side"):
        target = data.get("target", "target")
        rel = data.get("release_mm")
        return f"Dropped onto {target!r} at {rel} mm and returned to observe pose."

    if tool_name == "pick_and_drop":
        return (
            f"Picked up {data.get('picked')!r} and dropped onto "
            f"{data.get('dropped_on')!r} at {data.get('release_mm')} mm."
        )

    if tool_name == "observe_workspace":
        items = data.get("items")
        if isinstance(items, list):
            names = [
                f"{it.get('label')} ({it.get('seen_at_turn_deg', 0):+d}°)"
                for it in items
                if isinstance(it, dict)
            ]
            return (
                f"Workspace survey found {len(names)} item(s): {', '.join(names)}."
                if names
                else "Workspace survey complete: no pickable items seen."
            )
    if tool_name == "find_item":
        loc = data.get("label", "item")
        pt = data.get("table_point_mm")
        return f"Found {loc!r} at {pt} mm ({data.get('how', 'in wrist view')})."
    if tool_name == "go_observe":
        return f"Moved to observe pose at {data.get('at_angle_deg', 0):+.0f}°."
    if tool_name == "wave_hi":
        saw = data.get("saw_hand")
        return (
            "Waved hello and followed your hand, then returned to observe pose."
            if saw
            else "Looked up to say hello and returned to observe pose."
        )
    if tool_name == "point_at_item":
        return (
            f"Pointed above {data.get('label', 'object')!r} at "
            f"{data.get('pointed_mm')} mm and returned to observe pose."
        )
    if tool_name == "give_to_hand":
        return (
            f"Picked up {data.get('given')!r} and placed it gently onto your hand "
            f"at {data.get('release_mm')} mm."
        )
    if tool_name == "place_on_hand":
        return (
            f"Placed held item onto your hand at {data.get('release_mm')} mm "
            "and returned to observe pose."
        )
    if tool_name == "take_from_hand":
        return (
            f"Took object from your hand at {data.get('palm_mm')} mm "
            f"(jaw opening {data.get('gripper_opening')})."
        )
    return f"Completed {tool_name}."


def _clean_pick_target(raw: str) -> tuple[str, GraspKind | None]:
    kind: GraspKind | None = None
    match = SIDE_SUFFIX_RE.search(raw)
    if match:
        word = match.group("kind").lower()
        kind = "side" if word == "side" else "top"
        raw = raw[: match.start()]
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", raw.strip(), flags=re.IGNORECASE).strip()
    return cleaned, kind


def _clean_drop_target(raw: str) -> tuple[str, float | None]:
    angle: float | None = None
    match = DIRECTION_SUFFIX_RE.search(raw)
    if match:
        angle = 60.0 if match.group("dir").lower() == "left" else -60.0
        raw = raw[: match.start()]
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", raw.strip(), flags=re.IGNORECASE).strip()
    return cleaned, angle


def _valid_object_label(label: str) -> bool:
    tokens = label.lower().split()
    if not tokens or len(tokens) > 6:
        return False
    return not (set(tokens) & PRONOUN_TARGETS)


def _valid_drop_label(label: str) -> bool:
    if not label or len(label.split()) > 6:
        return False
    return label.lower() not in {"it", "them", "something", "anything"}
