"""Shared orchestrator prompt, tool declarations, and text-chat Gemini loop."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any
from uuid import uuid4

from google import genai
from google.genai import types

from .arms import ArmRegistry
from .astra_runner import AstraArmRunner
from .config import AssistantConfig
from .events import EventHub
from .observer import CameraObserver

logger = logging.getLogger("rua.orchestrator")

SYSTEM_INSTRUCTIONS = """\
You are a real-time robotics workbench assistant coordinating one or more SO-101 robot arms.

Keep your responses concise, natural, and conversational (1-3 sentences unless asked for more detail).

How to decide what to do:
1. Pure knowledge / chat questions (e.g., "What is 1 + 1?", general advice):
   Answer directly. Do NOT call any robot or camera tool.
2. Visual / workspace questions (e.g., "How do I build this thing?", "What's on the table?", "Which arm is closer to the bottle?"):
   Call `observe_cameras` with the user's question (without moving any arm) and answer based on what the cameras see.
3. Physical arm actions (e.g., "Pick up the red block and place it on the left", "Throw that object forward", "Let go of it", "Pass me that item", "Wave hi"):
   - If you aren't sure which arm, harness, or what's visible, check `get_workspace_status` or `observe_cameras` first.
   - Each arm supports two separate harnesses:
     * `raw_rua`: GPT-6.2 Astra with raw RUA RobotTools (works on any arm without wrist calibration; best for open-ended motions like throwing, waving, or general Cartesian moves).
     * `point_and_pick`: calibrated Point & Pick skill harness (nhien's skills: `pick_and_drop`, `track_n_pick_*`, `track_n_drop_*`, `give_to_hand`, `point_at_item`, `wave_hi`).
   - Call `command_arm` with a clear, specific task instruction (and `arm_id` if multiple arms are available). Leave `harness` empty to use that arm's configured default harness, or pass `harness="raw_rua"` / `harness="point_and_pick"` when asked to use a specific harness.
   - `command_arm` runs in the background so you can immediately acknowledge and keep chatting while the arm works. You will report the outcome automatically when it finishes.
4. Safety / stop requests (e.g., "Stop!", "Freeze!", "Cancel that"):
   Immediately call `stop_arm`.
"""

TOOL_DECLARATIONS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_workspace_status",
            description=(
                "Inspect all configured robot arms, their live modes, active tasks, "
                "and available cameras. Moves nothing."
            ),
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="observe_cameras",
            description=(
                "Look through one or more robot/workspace cameras without moving any "
                "arm and answer a visual question."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "question": types.Schema(
                        type=types.Type.STRING,
                        description="What to check or answer from the live camera view(s).",
                    ),
                    "cameras": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Optional comma-separated camera names (leave empty to "
                            "inspect all available cameras across arms)."
                        ),
                    ),
                    "arm_id": types.Schema(
                        type=types.Type.STRING,
                        description="Optional arm ID to restrict which arm's cameras to inspect.",
                    ),
                },
                required=["question"],
            ),
        ),
        types.FunctionDeclaration(
            name="command_arm",
            description=(
                "Delegate a physical task (such as pick-and-place, throwing/tossing an "
                "object, opening/closing the gripper, waving, handing over, or moving) "
                "to the target SO-101 arm using its configured default harness or an "
                "explicitly chosen harness ('raw_rua' or 'point_and_pick')."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "instruction": types.Schema(
                        type=types.Type.STRING,
                        description="Clear, concrete description of what the arm should do.",
                    ),
                    "arm_id": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Optional arm ID (leave empty for the primary arm when "
                            "only one arm is connected)."
                        ),
                    ),
                    "harness": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Optional harness override: 'raw_rua' (GPT-6.2 Astra + RUA "
                            "RobotTools) or 'point_and_pick' (nhien calibrated skill "
                            "harness). Leave empty to use the arm's configured default."
                        ),
                    ),
                },
                required=["instruction"],
            ),
        ),
        types.FunctionDeclaration(
            name="stop_arm",
            description=(
                "Immediately stop motion and cancel any running Astra task on one arm "
                "or all arms."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "arm_id": types.Schema(
                        type=types.Type.STRING,
                        description="Optional arm ID. Leave empty to stop all arms immediately.",
                    ),
                },
            ),
        ),
    ]
)


def _gemini_api_key() -> str | None:
    return (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or None
    )


class ChatOrchestrator:
    """Text-mode Gemini orchestrator sharing the exact same prompt and 4 tools as voice."""

    def __init__(
        self,
        registry: ArmRegistry,
        observer: CameraObserver,
        runner: AstraArmRunner,
        config: AssistantConfig,
        events: EventHub,
    ) -> None:
        self._registry = registry
        self._observer = observer
        self._runner = runner
        self._config = config
        self._events = events
        self._lock = asyncio.Lock()
        self._watchers: set[asyncio.Task[object]] = set()

    def _emit_tool(
        self,
        call_id: str,
        tool: str,
        args: dict[str, Any],
        status: str,
        result: str | None = None,
        arm_id: str | None = None,
    ) -> None:
        self._events.publish(
            "tool_call",
            {
                "call_id": call_id,
                "tool": tool,
                "args": args,
                "status": status,
                "result": result,
                "arm_id": arm_id,
            },
        )

    async def _watch_run(self, run_id: str, arm_id: str, instruction: str) -> None:
        try:
            run = await self._runner.wait_for_run(run_id, timeout=540.0)
            if run.status == "stopped" and "user request" in (run.summary or "").lower():
                return
            msg = f"Arm '{arm_id}' finished ({run.status}): {run.summary}"
            self._events.publish(
                "transcript",
                {"role": "assistant", "text": msg, "final": True},
            )
        except Exception as exc:
            logger.debug("Chat run watcher ended for %s: %s", run_id, exc)

    async def _execute_tool(self, name: str, raw_args: dict[str, Any]) -> str:
        call_id = uuid4().hex[:8]
        args = dict(raw_args or {})

        if name == "get_workspace_status":
            self._emit_tool(call_id, name, {}, "started")
            try:
                arms = await self._registry.snapshot_all(
                    self._runner.active_runs_by_arm()
                )
                summary = json.dumps(
                    [
                        {
                            "id": a["id"],
                            "label": a["label"],
                            "online": a["online"],
                            "mode": a["mode"],
                            "harness": a["harness"],
                            "point_and_pick_ready": a["point_and_pick_ready"],
                            "cameras": a["cameras"],
                            "gripper_opening": a["gripper_opening"],
                            "fault": a["fault"],
                            "active_run": a["active_run"],
                        }
                        for a in arms
                    ]
                )
                self._emit_tool(call_id, name, {}, "completed", summary)
                return summary
            except Exception as exc:
                err = f"Error reading workspace status: {exc}"
                self._emit_tool(call_id, name, {}, "error", err)
                return err

        if name == "observe_cameras":
            question = str(args.get("question") or "").strip()
            cam_raw = str(args.get("cameras") or "")
            cam_list = [c.strip() for c in cam_raw.split(",") if c.strip()]
            arm_id = str(args.get("arm_id") or "").strip() or None
            logged = {"question": question, "cameras": cam_list, "arm_id": arm_id}
            self._emit_tool(call_id, name, logged, "started", arm_id=arm_id)
            res = await self._observer.observe(
                question, arm_id=arm_id, cameras=cam_list
            )
            if not res.get("ok"):
                err = str(res.get("error") or "Camera observation failed.")
                self._emit_tool(call_id, name, logged, "error", err, arm_id=arm_id)
                return err
            answer = str(res.get("answer") or "")
            used = ", ".join(res.get("cameras_observed") or [])
            formatted = f"[Cameras: {used}] {answer}" if used else answer
            self._emit_tool(call_id, name, logged, "completed", formatted, arm_id=arm_id)
            return formatted

        if name == "command_arm":
            instruction = str(args.get("instruction") or "").strip()
            arm_id = str(args.get("arm_id") or "").strip() or None
            raw_harness = str(args.get("harness") or "").strip()
            harness = (
                raw_harness
                if raw_harness in ("raw_rua", "point_and_pick")
                else None
            )
            logged = {
                "instruction": instruction,
                "arm_id": arm_id,
                "harness": harness,
            }
            self._emit_tool(call_id, name, logged, "started", arm_id=arm_id)
            try:
                run = await self._runner.start_run(
                    instruction, arm_id=arm_id, harness=harness
                )
                msg = (
                    f"Dispatched task {run.run_id} to arm '{run.arm_id}' via "
                    f"{run.harness} ({run.model}): {instruction}. Running in the background."
                )
                self._emit_tool(
                    call_id, name, logged, "completed", msg, arm_id=run.arm_id
                )
                watcher = asyncio.create_task(
                    self._watch_run(run.run_id, run.arm_id, instruction)
                )
                self._watchers.add(watcher)
                watcher.add_done_callback(self._watchers.discard)
                return msg
            except Exception as exc:
                err = f"Could not start arm task: {exc}"
                self._emit_tool(call_id, name, logged, "error", err, arm_id=arm_id)
                return err

        if name == "stop_arm":
            arm_id = str(args.get("arm_id") or "").strip() or None
            logged = {"arm_id": arm_id}
            self._emit_tool(call_id, name, logged, "started", arm_id=arm_id)
            try:
                results = await self._runner.stop_run(arm_id)
                summary = json.dumps(results)
                self._emit_tool(call_id, name, logged, "completed", summary, arm_id=arm_id)
                return f"Stop issued: {summary}"
            except Exception as exc:
                err = f"Error issuing stop: {exc}"
                self._emit_tool(call_id, name, logged, "error", err, arm_id=arm_id)
                return err

        err = f"Unknown tool: {name}"
        self._emit_tool(call_id, name, args, "error", err)
        return err

    async def handle_message(self, text: str) -> dict[str, Any]:
        api_key = _gemini_api_key()
        if not api_key:
            return {"ok": False, "error": "GEMINI_API_KEY is not set."}

        prior_lines = self._events.conversation_context_lines(max_items=30)
        self._events.publish(
            "transcript",
            {"role": "user", "text": text, "final": True},
        )

        async with self._lock:
            instructions = SYSTEM_INSTRUCTIONS
            if prior_lines:
                instructions += (
                    "\n\nRecent conversation and arm activity (from voice & text):\n"
                    + "\n".join(prior_lines)
                )

            turn_contents: list[types.Content] = [
                types.Content(role="user", parts=[types.Part.from_text(text=text)])
            ]
            model_name = self._config.gemini_vision_model
            reply_text = ""

            try:
                async with genai.Client(api_key=api_key).aio as client:
                    for _ in range(6):
                        response = await client.models.generate_content(
                            model=model_name,
                            contents=turn_contents,
                            config=types.GenerateContentConfig(
                                system_instruction=instructions,
                                tools=[TOOL_DECLARATIONS],
                                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                                    disable=True
                                ),
                            ),
                        )
                        candidate = (
                            response.candidates[0] if response.candidates else None
                        )
                        if candidate and candidate.content:
                            turn_contents.append(candidate.content)

                        fn_calls = response.function_calls or []
                        if not fn_calls:
                            reply_text = (response.text or "").strip()
                            break

                        fn_response_parts: list[types.Part] = []
                        for fc in fn_calls:
                            tool_name = fc.name or ""
                            tool_args = dict(fc.args) if fc.args else {}
                            result_str = await self._execute_tool(tool_name, tool_args)
                            fn_response_parts.append(
                                types.Part.from_function_response(
                                    name=tool_name,
                                    response={"result": result_str},
                                )
                            )
                        turn_contents.append(
                            types.Content(role="user", parts=fn_response_parts)
                        )
            except Exception as exc:
                err = f"Orchestrator error: {exc}"
                self._events.publish("voice_error", {"message": err})
                return {"ok": False, "error": err}

            if reply_text:
                self._events.publish(
                    "transcript",
                    {"role": "assistant", "text": reply_text, "final": True},
                )
            return {"ok": True, "reply": reply_text}
