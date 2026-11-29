from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AssistantPhase = Literal[
    "off",
    "watching",
    "fetching",
    "holding_for_hand",
    "handing_over",
]

WatcherAction = Literal[
    "wait",
    "fetch_next",
    "hand_over",
    "step_done",
]

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "so101_subset.json"


class AssemblyStep(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    order: int = Field(ge=1)
    title: str = Field(min_length=1)
    needed_item: str = Field(min_length=1)
    tinkering_cues: list[str] = Field(default_factory=list)
    completion_cues: list[str] = Field(default_factory=list)
    staging_hint: str = ""


class AssemblyManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    description: str = ""
    steps: list[AssemblyStep] = Field(default_factory=list)

    def step_at(self, index: int) -> AssemblyStep | None:
        if 0 <= index < len(self.steps):
            return self.steps[index]
        return None


class WatcherDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: WatcherAction
    current_step_id: str | None = None
    needed_item: str | None = None
    hand_outstretched: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class AssistantSession(BaseModel):
    model_config = ConfigDict(frozen=True)

    phase: AssistantPhase = "off"
    enabled: bool = False
    current_step_index: int = Field(default=0, ge=0)
    held_item: str | None = None
    completed_step_ids: list[str] = Field(default_factory=list)
    last_decision: WatcherDecision | None = None

    def toggle(self, on: bool) -> "AssistantSession":
        if not on:
            return self.model_copy(
                update={
                    "enabled": False,
                    "phase": "off",
                }
            )
        if self.enabled and self.phase != "off":
            return self
        next_phase: AssistantPhase = (
            "holding_for_hand" if self.held_item is not None else "watching"
        )
        return self.model_copy(
            update={
                "enabled": True,
                "phase": next_phase,
            }
        )

    def apply_decision(
        self,
        decision: WatcherDecision,
        manifest: AssemblyManifest,
        *,
        min_confidence: float = 0.65,
    ) -> tuple["AssistantSession", str | None]:
        if not self.enabled or self.phase == "off":
            return self, None

        updated = self.model_copy(update={"last_decision": decision})
        current_step = manifest.step_at(self.current_step_index)

        if self.phase == "watching":
            if current_step is None:
                return updated, "completed_all"
            if decision.confidence < min_confidence:
                return updated, None
            if decision.action == "fetch_next":
                item = (decision.needed_item or "").strip() or current_step.needed_item
                next_session = updated.model_copy(
                    update={
                        "phase": "fetching",
                        "held_item": item,
                    }
                )
                return next_session, f"start_fetch:{item}"
            if decision.action == "step_done":
                completed = _append_unique(self.completed_step_ids, current_step.id)
                next_index = min(self.current_step_index + 1, len(manifest.steps))
                next_session = updated.model_copy(
                    update={
                        "current_step_index": next_index,
                        "held_item": None,
                        "completed_step_ids": completed,
                    }
                )
                event = (
                    "completed_all" if manifest.step_at(next_index) is None else None
                )
                return next_session, event
            return updated, None

        if self.phase == "holding_for_hand":
            if decision.confidence < min_confidence:
                return updated, None
            if decision.hand_outstretched or decision.action == "hand_over":
                fallback_item = (
                    current_step.needed_item if current_step is not None else "item"
                )
                item = (
                    self.held_item
                    or (decision.needed_item or "").strip()
                    or fallback_item
                )
                next_session = updated.model_copy(
                    update={
                        "phase": "handing_over",
                        "held_item": item,
                    }
                )
                return next_session, f"start_handover:{item}"
            return updated, None

        return updated, None

    def on_fetch_completed(self) -> "AssistantSession":
        if not self.enabled or self.phase != "fetching":
            return self
        return self.model_copy(update={"phase": "holding_for_hand"})

    def on_handover_completed(self, manifest: AssemblyManifest) -> "AssistantSession":
        if self.phase != "handing_over":
            return self
        current_step = manifest.step_at(self.current_step_index)
        completed = (
            _append_unique(self.completed_step_ids, current_step.id)
            if current_step is not None
            else list(self.completed_step_ids)
        )
        next_index = min(self.current_step_index + 1, len(manifest.steps))
        next_phase: AssistantPhase = "watching" if self.enabled else "off"
        return self.model_copy(
            update={
                "phase": next_phase,
                "current_step_index": next_index,
                "held_item": None,
                "completed_step_ids": completed,
            }
        )

    def skip_step(self, manifest: AssemblyManifest) -> "AssistantSession":
        next_index = min(self.current_step_index + 1, len(manifest.steps))
        next_phase: AssistantPhase = "watching" if self.enabled else "off"
        return self.model_copy(
            update={
                "phase": next_phase,
                "current_step_index": next_index,
                "held_item": None,
                "completed_step_ids": list(self.completed_step_ids),
            }
        )

    def reset(self) -> "AssistantSession":
        return AssistantSession()


def _append_unique(items: list[str], value: str) -> list[str]:
    if value in items:
        return list(items)
    return [*items, value]


def load_manifest(path: Path) -> AssemblyManifest:
    return AssemblyManifest.model_validate_json(path.read_text(encoding="utf-8"))


def load_default_manifest() -> AssemblyManifest:
    return load_manifest(DEFAULT_MANIFEST_PATH)


def _format_bullets(items: list[str]) -> str:
    if not items:
        return "- (none specified)"
    return "\n".join(f"- {item}" for item in items)


def build_watcher_prompt(
    session: AssistantSession,
    manifest: AssemblyManifest,
    camera_names: list[str],
) -> tuple[str, str]:
    cameras_label = ", ".join(camera_names) if camera_names else "unspecified"
    current_step = manifest.step_at(session.current_step_index)
    next_step = manifest.step_at(session.current_step_index + 1)

    schema_instructions = (
        "Return ONLY a single strict JSON object matching this exact schema "
        "(no markdown code fences, no commentary):\n"
        "{\n"
        '  "action": "wait" | "fetch_next" | "hand_over" | "step_done",\n'
        '  "current_step_id": string or null,\n'
        '  "needed_item": string or null,\n'
        '  "hand_outstretched": boolean,\n'
        '  "confidence": number between 0.0 and 1.0,\n'
        '  "reason": short concrete description of what you observe\n'
        "}\n"
        'Default to "wait" whenever you are unsure, the view is occluded/blurry, '
        "or no robot action is needed."
    )

    if session.phase == "holding_for_hand":
        held_item = session.held_item or (
            current_step.needed_item if current_step is not None else "current part"
        )
        step_id = current_step.id if current_step is not None else None
        step_title = (
            current_step.title if current_step is not None else "current assembly step"
        )
        system_prompt = (
            "You are the vision watcher for a proactive SO-101 robot assembly assistant.\n"
            "Current phase: holding_for_hand.\n"
            f"The robot is ALREADY holding '{held_item}' ready to hand over.\n"
            "Your ONLY job in this phase is to detect whether the human is clearly "
            "reaching or holding out an arm/hand toward the robot to receive the part.\n"
            "- If the human is clearly holding out their arm or open hand for the part, "
            'return action="hand_over" with hand_outstretched=true.\n'
            "- If the human is still working on the desk, hands are occupied, or you are "
            'unsure, return action="wait" with hand_outstretched=false.\n'
            '- Do NOT return "fetch_next" while already holding a part.\n\n'
            f"{schema_instructions}"
        )
        user_prompt = (
            f"Manifest: {manifest.name}\n"
            f"Cameras: {cameras_label}\n"
            f"Phase: {session.phase}\n"
            f"Active step: {step_id} ({step_title})\n"
            f"Held item ready for handover: {held_item}\n"
            "Inspect the attached camera frame(s). Is the human holding out their "
            f"arm/hand to receive '{held_item}'?"
        )
        return system_prompt, user_prompt

    if session.phase == "watching":
        if current_step is None:
            system_prompt = (
                "You are the vision watcher for a proactive SO-101 robot assembly assistant.\n"
                "All assembly steps in the manifest are already complete.\n"
                'Always return action="wait" with hand_outstretched=false.\n\n'
                f"{schema_instructions}"
            )
            user_prompt = (
                f"Manifest: {manifest.name}\n"
                f"Cameras: {cameras_label}\n"
                f"Phase: {session.phase}\n"
                f"Completed steps ({len(session.completed_step_ids)}/{len(manifest.steps)}): "
                f"{', '.join(session.completed_step_ids) or 'none'}\n"
                "All steps are complete. Return wait."
            )
            return system_prompt, user_prompt

        system_prompt = (
            "You are the vision watcher for a proactive SO-101 robot assembly assistant.\n"
            "Current phase: watching.\n"
            "Your job is to watch the human assemble the SO-101 arm and trigger "
            'action="fetch_next" the moment you see clear evidence that the human has '
            "started tinkering with or preparing the current step and will need its part.\n"
            '- Return action="fetch_next" with current_step_id set to the current step id '
            "and needed_item set to the step's needed_item when tinkering cues are visible "
            "and the part is not already installed.\n"
            '- Return action="step_done" ONLY when completion cues show the current step '
            "is already finished without needing a handover.\n"
            '- Otherwise return action="wait" (including whenever unsure or nothing is needed).\n'
            '- Never return "hand_over" in watching phase.\n\n'
            f"{schema_instructions}"
        )
        upcoming_line = (
            f"Upcoming next step: {next_step.order}. {next_step.title} "
            f"(item: {next_step.needed_item})"
            if next_step is not None
            else "Upcoming next step: none (this is the final step)"
        )
        user_prompt = (
            f"Manifest: {manifest.name}\n"
            f"Cameras: {cameras_label}\n"
            f"Phase: {session.phase}\n"
            f"Progress: step {session.current_step_index + 1} of {len(manifest.steps)}\n"
            f"Completed step IDs: {', '.join(session.completed_step_ids) or 'none'}\n\n"
            f"Current step ID: {current_step.id}\n"
            f"Current step title: {current_step.title}\n"
            f"Needed item to fetch: {current_step.needed_item}\n"
            f"Staging hint: {current_step.staging_hint or 'none'}\n"
            f"Tinkering cues (trigger fetch_next):\n"
            f"{_format_bullets(current_step.tinkering_cues)}\n"
            f"Completion cues (trigger step_done if already finished):\n"
            f"{_format_bullets(current_step.completion_cues)}\n\n"
            f"{upcoming_line}\n"
            "Inspect the attached camera frame(s) and return your JSON decision."
        )
        return system_prompt, user_prompt

    system_prompt = (
        "You are the vision watcher for a proactive SO-101 robot assembly assistant.\n"
        f"Current phase: {session.phase}. No new vision-triggered transition is allowed "
        'in this phase, so return action="wait" with hand_outstretched=false.\n\n'
        f"{schema_instructions}"
    )
    user_prompt = (
        f"Manifest: {manifest.name}\n"
        f"Cameras: {cameras_label}\n"
        f"Phase: {session.phase}\n"
        f"Current step index: {session.current_step_index}\n"
        "Return wait."
    )
    return system_prompt, user_prompt


__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "AssemblyManifest",
    "AssemblyStep",
    "AssistantPhase",
    "AssistantSession",
    "WatcherAction",
    "WatcherDecision",
    "build_watcher_prompt",
    "load_default_manifest",
    "load_manifest",
]
