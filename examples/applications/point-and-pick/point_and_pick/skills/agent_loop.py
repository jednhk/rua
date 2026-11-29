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
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, cast

from hebbian_rua import RobotTools
from hebbian_rua.client.llm.types import RobotToolResult
from point_and_pick.sdk_fallback import run_sdk_fallback
from point_and_pick.skills.events import AgentEvent, EventQueue
from point_and_pick.skills.router import DEFAULT_ROBOT_TOOLS, SkillRouter
from point_and_pick.skills.sequence import format_skill_reply

if TYPE_CHECKING:
    from google import genai
    from google.genai import types as genai_types
    from google.genai.client import AsyncClient as GeminiAsyncClient
    from openai import AsyncOpenAI

    from hebbian_rua.client.llm.openai import OpenAIRobotTools

AgentProvider = Literal["gemini", "openai"]
ThinkingChoice = Literal["low", "medium", "high", "xhigh"]

DEFAULT_PROVIDER: AgentProvider = "gemini"
DEFAULT_MODEL = "gemini-4-carbon"
SDK_FALLBACK = os.environ.get("POINT_AND_PICK_SDK_FALLBACK", "1") != "0"
"""After a skill fails (not a halt), try once with direct SDK control (sdk_fallback.py)."""
NO_FALLBACK_SKILLS = frozenset(
    {"give_to_hand", "place_on_hand", "take_from_hand", "wave_hi"}
)
"""Skills near a person: a failure is reported, never handed to raw SDK motion
(hand-overs only ever move through these 0.25 rad/s skills)."""
DEFAULT_THINKING_LEVEL: ThinkingChoice = "low"
MAX_ROUNDS = 12
"""Enough for list, look/preview and pick/sequence with verification."""

TERMINAL_SKILLS = frozenset(
    {
        "track_n_pick_top",
        "track_n_pick_side",
        "track_n_drop_top",
        "track_n_drop_side",
        "pick_and_drop",
        "observe_workspace",
        "find_item",
        "go_observe",
        "wave_hi",
        "point_at_item",
        "give_to_hand",
        "place_on_hand",
        "take_from_hand",
    }
)

INSTRUCTIONS = """\
You control an SO-101 robot arm next to a person at a desk through both high-level
Point and Pick skills and direct Hebbian SDK robot tools. Events arrive when the
person gestures or types a request:
- gesture "pointing": the person pointed; pointed_item names the item when the
  scene camera is calibrated, else scene_message does.
- gesture "open_hand" / "cupped_hand": the person is holding a hand out steadily. Look at
  the hand close-up: its shape says what they expect. An empty open palm facing
  up asks to be given something small or flat; a curved grip is shaped for a
  bottle or cup about that wide; a hand holding something offers it to be taken.
  Use the scene context (what they pointed at or asked about, what they seem to
  be doing) to choose which item, or "none" if nothing fits.
- type "task": a typed request.

Tool selection & safety rules:
- High-level Point and Pick skills (prefer these for visual table picks, drops,
  and workspace surveys because they ground calibrated pixel rays and check grip):
  - `observe_workspace` moves back and up to the highest pose and tilts the
    wrist camera down/up to inspect the workspace in front of the arm (no
    180° sweep) and stores items in the shared context (`context_read` reads it
    without moving).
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
  - `pick_and_drop` picks up `target` and immediately drops it onto/into
    `drop_target` in a single tool call when both pick and place are requested.
  - `point_at_item` locates `target` and hovers ~3 cm above it to point it out
    when asked "which one is X?" or "show me X".
  - `wave_hi` greets a waving person using camera pan + wrist flex only.
  - `give_to_hand` picks up `target` and places it slowly (0.25 rad/s) onto the
    operator's open palm when asked "give me X" / "hand me X"; `place_on_hand`
    places an already-held object onto an open palm; `take_from_hand` takes an
    object resting on a cupped palm. Never use raw `move_arms` / `action_sequence`
    toward a person — only use these speed-capped hand-over skills when asked.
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
        self._gemini_cache: tuple[str, int, genai.Client] | None = None
        self._stop = threading.Event()

    def reset(self) -> None:
        """Clear stored conversation state across turns."""
        self._previous = None
        self._gemini_history.clear()

    async def handle(self, event: AgentEvent) -> str:
        """Run the model on one event until it stops calling tools."""
        self._event_text = event.text()
        if self.provider == "gemini":
            return await self._handle_gemini(event)
        return await self._handle_openai(event)

    async def _with_fallback(self, tool: str, failure: str) -> str:
        """After a skill failed (not a halt): once, direct SDK control with the
        fallback model, following Hebbian's harness (sdk_fallback.py). Failed
        direct SDK calls aren't handed to it again."""
        robot = self.router.robot
        if (
            not SDK_FALLBACK
            or robot is None
            or tool in DEFAULT_ROBOT_TOOLS
            or tool in NO_FALLBACK_SKILLS
        ):
            return failure
        summary, halted = await run_sdk_fallback(
            robot.station,
            robot.lease,
            robot.arm,
            list(robot.cameras),
            getattr(self, "_event_text", ""),
            failure,
            log=self.log,
        )
        if halted:
            return f"Stopped: a call halted. Inspect the arm before continuing. ({failure}; {summary})"
        return f"{failure} | {summary}"

    async def _initial_revisions_and_state(self) -> tuple[dict[str, int], str]:
        robot = self.router.robot
        if robot is None:
            return {}, ""
        # Read lightweight arm state directly (~2 ms) instead of capturing and
        # base64-encoding camera JPEGs via `/observations` before every turn.
        state = await robot.station.arm(robot.arm).state()
        tool_mm = (
            [round(v * 1000, 1) for v in state.tool.position]
            if state.tool is not None
            else None
        )
        summary = (
            f"arm={robot.arm} mode={state.mode} tool_mm={tool_mm} "
            f"gripper_opening={state.gripper_opening} trip={state.active_trip}"
        )
        return {}, summary

    async def _refresh_revisions(
        self,
        revisions: dict[str, int],
        observed: Mapping[str, int] | None,
        results: list[RobotToolResult],
    ) -> dict[str, int]:
        if observed is not None:
            return dict(observed)
        if any(self.router.moves_arm_call(r.call.name) for r in results):
            return {}
        return revisions

    def _log_results(self, results: list[RobotToolResult]) -> None:
        for result in results:
            flag = "HALT " if result.halt else "ERROR " if result.is_error else ""
            self.log(f"  result {result.call.name} => {flag}{result.text[:300]}")

    def _gemini_aio(self) -> GeminiAsyncClient:
        import os

        from google import genai as genai_mod

        key = os.environ.get("GEMINI_API_KEY", "")
        loop_id = id(asyncio.get_running_loop())
        if (
            self._gemini_cache is None
            or self._gemini_cache[0] != key
            or self._gemini_cache[1] != loop_id
        ):
            self._gemini_cache = (key, loop_id, genai_mod.Client())
        return self._gemini_cache[2].aio

    async def _handle_gemini(self, event: AgentEvent) -> str:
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
        aio = self._gemini_aio()
        for _ in range(self.max_rounds):
            response = await aio.models.generate_content(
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
                msg = "Stopped: a call halted. Inspect the arm before continuing."
                self._append_gemini_model_text(msg)
                return msg
            failed = next((r for r in turn.results if r.is_error), None)
            if failed is not None:
                msg = _format_tool_result(failed)
                self._append_gemini_model_text(msg)
                return await self._with_fallback(failed.call.name, msg)
            if all(r.call.name in TERMINAL_SKILLS for r in turn.results):
                msg = " ".join(_format_tool_result(r) for r in turn.results)
                self._append_gemini_model_text(msg)
                return msg
            revisions = await self._refresh_revisions(
                revisions, turn.observed_revisions, turn.results
            )
        msg = f"Stopped after {self.max_rounds} tool rounds."
        self._append_gemini_model_text(msg)
        return msg

    def _append_gemini_model_text(self, text: str) -> None:
        from google.genai import types

        self._gemini_history.append(
            types.Content(role="model", parts=[types.Part.from_text(text=text)])
        )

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
                failed = next((r for r in turn.results if r.is_error), None)
                if failed is not None:
                    msg = await self._close_turn_openai(
                        client,
                        adapter,
                        turn.messages,
                        "The action failed. Do not retry or call any tools. Briefly report the failure.",
                    )
                    return await self._with_fallback(failed.call.name, msg)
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


def _format_tool_result(result: RobotToolResult) -> str:
    data = result.data if isinstance(result.data, dict) else {"error": result.text}
    if result.is_error and "error" not in data:
        data = {**data, "error": result.text}
    return format_skill_reply(result.call.name, data)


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
    model: str, level: str
) -> genai_types.ThinkingConfig | None:
    from google.genai import types

    if not model.startswith("gemini-4"):
        return None
    # Gemini 4 supports LOW, MEDIUM, HIGH, XHIGH (MINIMAL raises HTTP 400).
    level_map = {
        "minimal": types.ThinkingLevel.LOW,
        "low": types.ThinkingLevel.LOW,
        "medium": types.ThinkingLevel.MEDIUM,
        "high": types.ThinkingLevel.HIGH,
        "xhigh": types.ThinkingLevel.XHIGH,
    }
    return types.ThinkingConfig(
        thinking_level=level_map.get(level, types.ThinkingLevel.LOW)
    )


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
