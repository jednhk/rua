"""The agent: one model turn (or a few) per event, calling skills and Hebbian SDK tools.

Defaults to Google AI Studio (`gemini-4-carbon`) through Hebbian's `GeminiRobotTools`
adapter, while also supporting OpenAI (`OpenAIRobotTools`) when requested.

Runs on its own thread or async task so the camera loop never waits for the
model. Each event (a gesture, or a typed task) becomes a user message with any
images attached; the model may call Point and Pick skills or direct Hebbian SDK
tools (`action_sequence`, `preview_pose`, `move_arms`, `set_arm_gripper`,
`observe`, `stop`) for up to `max_rounds` rounds, and its final text is the
reply. Conversation history carries over across events (preserving Gemini
thought signatures) until `reset()` is called.
"""

from __future__ import annotations

import asyncio
import base64
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, cast

from hebbian_rua import RobotTools
from hebbian_rua.client.llm.types import RobotToolResult
from point_and_pick.skills.events import AgentEvent, EventQueue
from point_and_pick.skills.router import SkillRouter

if TYPE_CHECKING:
    from google.genai import types as genai_types
    from google.genai.client import AsyncClient as GeminiAsyncClient
    from openai import AsyncOpenAI

    from hebbian_rua.client.llm.openai import OpenAIRobotTools

AgentProvider = Literal["gemini", "openai"]
ThinkingChoice = Literal["minimal", "low", "medium", "high"]

DEFAULT_PROVIDER: AgentProvider = "gemini"
DEFAULT_MODEL = "gemini-4-carbon"
DEFAULT_THINKING_LEVEL: ThinkingChoice = "medium"
MAX_ROUNDS = 12
"""Enough for list, look/preview and pick/sequence with verification."""

INSTRUCTIONS = """\
You control an SO-101 robot arm next to a person at a desk through both high-level
Point and Pick skills and direct Hebbian SDK robot tools. Events arrive when the
person gestures or types a request:
- gesture "pointing": the person pointed; pointed_at names the item, if known.
- gesture "hand_held_out": the person is holding a hand out steadily. Look at
  the hand close-up: its shape says what they expect. An empty open palm facing
  up asks to be given something small or flat; a curved grip is shaped for a
  bottle or cup about that wide; a hand holding something offers it to be taken.
  Use the scene context (what they pointed at or asked about, what they seem to
  be doing) to choose which item, or "none" if nothing fits.
- type "task": a typed request.

Tool selection & safety rules:
- High-level Point and Pick skills (prefer these for visual table picks, drops,
  and workspace surveys because they ground calibrated pixel rays and check grip):
  - `observe_workspace` sweeps the front 180° from the observe pose and stores
    items in the shared context (`context_read` reads it without moving).
  - `find_item` locates an item with the wrist camera without picking it.
  - `locate` detects a bounding box and table position in the current wrist view
    (read-only; do not call `locate` before a pick).
  - `track_n_pick_top` (low/small items: blocks, balls, rolls, mouse) and
    `track_n_pick_side` (tall upright items: bottles, cans, cups; set
    `grip_height_mm` on the body) find, preview, approach, grasp, and lift 6 cm
    in one call. Leave `fixed_jaw` unset unless a neighbour blocks one side.
    Decline items wider than ~60 mm, too heavy, fragile, or open liquids.
  - `track_n_drop_top` and `track_n_drop_side` place a held object onto a named
    target or `"table"` (with optional `angle_deg`, + = robot's left).
- Direct Hebbian SDK tools (`preview_pose`, `action_sequence`, `move_arms`,
  `set_arm_gripper`, `observe`, `stop`):
  - Use these whenever you want direct Cartesian or joint control, custom
    trajectories, gripper opening adjustments (`0` = closed, `1` = open),
    feasibility checks, or fresh camera/state observations.
  - Always check new Cartesian poses with `preview_pose` before commanding
    `move_arms` or `action_sequence`.
  - Keep speed conservative near contact or the table (at most ~0.5 rad/s / ~28 deg/s).
  - After any motion, check the result (`observe` refreshes state and revisions
    if needed before another direct SDK move).
- Never move the arm toward a person. Handing to or taking from a person is a
  decision only for now: say what you would do.
- Never search a phone/scene camera after wrist acquisition.
- If a result is an error or protective halt, stop this request and report it
  clearly. Never retry blind after a halt or failure.
- End every event with a concise response stating what you did or decided.
"""


def infer_agent_provider(model: str) -> AgentProvider:
    lowered = model.lower()
    if lowered.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    return "gemini"


class AgentLoop:
    def __init__(
        self,
        router: SkillRouter,
        model: str = DEFAULT_MODEL,
        instructions: str = INSTRUCTIONS,
        on_reply: Callable[[str], None] = print,
        max_rounds: int = MAX_ROUNDS,
        log: Callable[[str], None] = print,
        *,
        provider: AgentProvider | None = None,
        thinking_level: ThinkingChoice = DEFAULT_THINKING_LEVEL,
    ) -> None:
        self.router = router
        self.model = model
        self.provider: AgentProvider = provider or infer_agent_provider(model)
        self.thinking_level: ThinkingChoice = thinking_level
        self.instructions = instructions
        self.on_reply = on_reply
        self.max_rounds = max_rounds
        self.log = log
        self._previous: str | None = None
        self._gemini_history: list[genai_types.Content] = []
        self._stop = threading.Event()

    def reset(self) -> None:
        """Clear stored conversation state across turns."""
        self._previous = None
        self._gemini_history.clear()

    async def handle(self, event: AgentEvent) -> str:
        """Run the model on one event until it stops calling tools."""
        if self.provider == "gemini":
            return await self._handle_gemini(event)
        return await self._handle_openai(event)

    async def _initial_revisions_and_state(self) -> tuple[dict[str, int], str]:
        if self.router.robot is None:
            return {}, ""
        observation = await self.router.observe()
        return dict(observation.revisions), observation.text

    async def _refresh_revisions(
        self,
        revisions: dict[str, int],
        observed: Mapping[str, int] | None,
        results: list[RobotToolResult],
    ) -> dict[str, int]:
        if observed is not None:
            return dict(observed)
        if self.router.robot is not None and any(
            self.router.moves_arm_call(r.call.name) for r in results
        ):
            fresh = await self.router.observe()
            return dict(fresh.revisions)
        return revisions

    def _log_results(self, results: list[RobotToolResult]) -> None:
        for result in results:
            flag = "HALT " if result.halt else "ERROR " if result.is_error else ""
            self.log(f"  result {result.call.name} => {flag}{result.text[:300]}")

    async def _handle_gemini(self, event: AgentEvent) -> str:
        from google import genai
        from google.genai import types

        from hebbian_rua.client.llm.gemini import GeminiRobotTools

        adapter = GeminiRobotTools(cast(RobotTools, self.router))
        revisions, state_text = await self._initial_revisions_and_state()
        self._gemini_history.append(_gemini_event_content(event, state_text))
        thinking_cfg = _gemini_thinking_config(self.model, self.thinking_level)
        base_config = types.GenerateContentConfig(
            system_instruction=self.instructions,
            tools=adapter.tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            thinking_config=thinking_cfg,
        )
        async with genai.Client().aio as client:
            for _ in range(self.max_rounds):
                response = await client.models.generate_content(
                    model=self.model,
                    contents=self._gemini_history,
                    config=base_config,
                )
                turn = await adapter.execute(response, expected_revisions=revisions)
                self._gemini_history.extend(turn.messages)
                if not turn.results:
                    return (response.text or "").strip()
                self._log_results(turn.results)
                if turn.should_stop:
                    await self._close_turn_gemini(
                        client,
                        thinking_cfg,
                        "A call halted the arm: stop. Say in one sentence what happened.",
                    )
                    return "Stopped: a call halted. Inspect the arm before continuing."
                if any(result.is_error for result in turn.results):
                    return await self._close_turn_gemini(
                        client,
                        thinking_cfg,
                        "The action failed. Do not retry or call any tools. Briefly report the failure.",
                    )
                revisions = await self._refresh_revisions(
                    revisions, turn.observed_revisions, turn.results
                )
            summary = await self._close_turn_gemini(
                client,
                thinking_cfg,
                "Out of tool rounds for this request: don't call tools. "
                "Say in one sentence where things stand.",
            )
        return f"Stopped after {self.max_rounds} tool rounds: {summary}"

    async def _close_turn_gemini(
        self,
        client: GeminiAsyncClient,
        thinking_cfg: genai_types.ThinkingConfig | None,
        note: str,
    ) -> str:
        from google.genai import types

        self._gemini_history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=note)])
        )
        response = await client.models.generate_content(
            model=self.model,
            contents=self._gemini_history,
            config=types.GenerateContentConfig(
                system_instruction=self.instructions,
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.NONE
                    )
                ),
                thinking_config=thinking_cfg,
            ),
        )
        if response.candidates and response.candidates[0].content is not None:
            self._gemini_history.append(response.candidates[0].content)
        return (response.text or "").strip()

    async def _handle_openai(self, event: AgentEvent) -> str:
        from openai import AsyncOpenAI

        from hebbian_rua.client.llm.openai import OpenAIRobotTools

        adapter = OpenAIRobotTools(cast(RobotTools, self.router))
        revisions, state_text = await self._initial_revisions_and_state()
        pending: list[object] = [_openai_event_message(event)]
        if state_text:
            pending.insert(
                0,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Current robot state (locally read data):\n"
                            + state_text,
                        }
                    ],
                },
            )
        async with AsyncOpenAI() as client:
            for _ in range(self.max_rounds):
                response = await client.responses.create(
                    model=self.model,
                    instructions=self.instructions,
                    tools=adapter.tools,
                    input=cast(list, pending),
                    previous_response_id=self._previous,
                    store=True,
                )
                self._previous = response.id
                turn = await adapter.execute(
                    response, expected_revisions=revisions, include_model_output=False
                )
                if not turn.results:
                    return response.output_text.strip()
                self._log_results(turn.results)
                if turn.should_stop:
                    await self._close_turn_openai(
                        client,
                        adapter,
                        turn.messages,
                        "A call halted the arm: stop. Say in one sentence what happened.",
                    )
                    return "Stopped: a call halted. Inspect the arm before continuing."
                if any(result.is_error for result in turn.results):
                    return await self._close_turn_openai(
                        client,
                        adapter,
                        turn.messages,
                        "The action failed. Do not retry or call any tools. Briefly report the failure.",
                    )
                revisions = await self._refresh_revisions(
                    revisions, turn.observed_revisions, turn.results
                )
                pending = list(turn.messages)
            summary = await self._close_turn_openai(
                client,
                adapter,
                pending,
                "Out of tool rounds for this request: "
                "don't call tools. Say in one sentence where things stand.",
            )
        return f"Stopped after {self.max_rounds} tool rounds: {summary}"

    async def _close_turn_openai(
        self,
        client: AsyncOpenAI,
        adapter: OpenAIRobotTools,
        outputs: Sequence[object],
        note: str,
    ) -> str:
        response = await client.responses.create(
            model=self.model,
            instructions=self.instructions,
            tools=adapter.tools,
            tool_choice="none",
            input=cast(list, [*outputs, {"role": "user", "content": note}]),
            previous_response_id=self._previous,
            store=True,
        )
        self._previous = response.id
        return response.output_text.strip()

    def start(self, events: EventQueue) -> threading.Thread:
        """Handle events on a background thread until `stop`."""
        thread = threading.Thread(
            target=lambda: asyncio.run(self._serve(events)), daemon=True, name="agent"
        )
        thread.start()
        return thread

    def stop(self) -> None:
        self._stop.set()

    async def _serve(self, events: EventQueue) -> None:
        while not self._stop.is_set():
            event = await asyncio.to_thread(events.get, 0.5)
            if event is None:
                continue
            self.log(f"Agent: handling {event.kind} {event.data.get('gesture', '')}")
            try:
                reply = await self.handle(event)
            except Exception as error:  # keep serving; report the failure
                reply = f"(agent failed: {type(error).__name__}: {error})"
            self.on_reply(reply)


def _gemini_event_content(event: AgentEvent, state_text: str) -> genai_types.Content:
    from google.genai import types

    parts: list[genai_types.Part] = []
    if state_text:
        parts.append(
            types.Part.from_text(
                text="Current robot state (locally read data):\n" + state_text
            )
        )
    parts.append(types.Part.from_text(text=event.text()))
    for name, jpeg in event.images.items():
        parts.append(types.Part.from_text(text=f"Image: {name}"))
        parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
    return types.Content(role="user", parts=parts)


def _gemini_thinking_config(
    model: str, level: ThinkingChoice
) -> genai_types.ThinkingConfig | None:
    from google.genai import types

    if not model.startswith("gemini-4"):
        return None
    level_map = {
        "minimal": types.ThinkingLevel.MINIMAL,
        "low": types.ThinkingLevel.LOW,
        "medium": types.ThinkingLevel.MEDIUM,
        "high": types.ThinkingLevel.HIGH,
    }
    return types.ThinkingConfig(thinking_level=level_map[level])


def _openai_event_message(event: AgentEvent) -> dict[str, object]:
    content: list[dict[str, object]] = [{"type": "input_text", "text": event.text()}]
    for name, jpeg in event.images.items():
        content.append({"type": "input_text", "text": f"Image: {name}"})
        content.append(
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64,"
                + base64.standard_b64encode(jpeg).decode(),
                "detail": "auto",
            }
        )
    return {"role": "user", "content": content}
