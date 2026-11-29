"""LiveKit Gemini Live voice agent that orchestrates RUA arms and cameras via tools."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Coroutine
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiohttp
from dotenv import load_dotenv
from google.genai import types
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, room_io
from livekit.agents.llm import function_tool
from livekit.plugins import google

from .config import load_assistant_config
from .orchestrator import SYSTEM_INSTRUCTIONS

logger = logging.getLogger("rua.voice_agent")

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_env() -> None:
    root_env = REPO_ROOT / ".env"
    if root_env.is_file():
        load_dotenv(root_env, override=False)
    load_dotenv(override=False)


def _gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env")
    return key


class BackendBridge:
    """Thin async HTTP client to the local voice-assistant web/arm backend."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._session: aiohttp.ClientSession | None = None

    async def _client(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=60)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def post_event(self, event_type: str, payload: dict[str, Any]) -> None:
        try:
            client = await self._client()
            async with client.post(
                f"{self._base_url}/api/events",
                json={"type": event_type, "data": payload},
                timeout=aiohttp.ClientTimeout(total=5),
            ) as resp:
                await resp.read()
        except Exception as exc:
            logger.debug("Could not post UI event %s: %s", event_type, exc)

    async def get_json(self, path: str, *, timeout_s: float = 30.0) -> dict[str, Any]:
        client = await self._client()
        async with client.get(
            f"{self._base_url}{path}",
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            data = await resp.json()
            if resp.status >= 400:
                raise RuntimeError(data.get("error") or f"HTTP {resp.status}")
            return data

    async def post_json(
        self, path: str, payload: dict[str, Any], *, timeout_s: float = 60.0
    ) -> dict[str, Any]:
        client = await self._client()
        async with client.post(
            f"{self._base_url}{path}",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            data = await resp.json()
            if resp.status >= 400:
                raise RuntimeError(data.get("error") or f"HTTP {resp.status}")
            return data


class RobotVoiceAssistant(Agent):
    """Gemini Live voice agent with RUA observation, arm delegation, and stop tools."""

    def __init__(
        self,
        bridge: BackendBridge,
        session_ref: list[AgentSession],
        instructions: str = SYSTEM_INSTRUCTIONS,
    ) -> None:
        super().__init__(instructions=instructions)
        self._bridge = bridge
        self._session_ref = session_ref
        self._watchers: set[asyncio.Task[None]] = set()

    async def _watch_run_and_announce(
        self, run_id: str, arm_id: str, instruction: str
    ) -> None:
        try:
            result = await self._bridge.get_json(
                f"/api/runs/{run_id}/wait", timeout_s=600.0
            )
            status = result.get("status", "finished")
            summary = result.get("summary") or "No summary returned."
            if status == "stopped" and "user request" in summary.lower():
                return
            if self._session_ref:
                session = self._session_ref[0]
                await session.generate_reply(
                    instructions=(
                        f"The arm '{arm_id}' just finished the task '{instruction}' "
                        f"with status '{status}'. Outcome: {summary}. "
                        "Give the user a brief, natural spoken update in 1-2 sentences."
                    )
                )
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Watcher for run %s failed: %s", run_id, exc)

    async def _emit_tool(
        self,
        call_id: str,
        tool: str,
        args: dict[str, Any],
        status: str,
        result: str | None = None,
        arm_id: str | None = None,
    ) -> None:
        await self._bridge.post_event(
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

    @function_tool
    async def get_workspace_status(self) -> str:
        """Inspect all configured robot arms, their live modes, active tasks, and available cameras. Moves nothing."""
        call_id = uuid4().hex[:8]
        await self._emit_tool(call_id, "get_workspace_status", {}, "started")
        try:
            state = await self._bridge.get_json("/api/state", timeout_s=10.0)
            arms = state.get("arms", [])
            summary = json.dumps(
                [
                    {
                        "id": a["id"],
                        "label": a["label"],
                        "online": a["online"],
                        "mode": a["mode"],
                        "harness": a.get("harness"),
                        "point_and_pick_ready": a.get("point_and_pick_ready"),
                        "cameras": a["cameras"],
                        "gripper_opening": a["gripper_opening"],
                        "fault": a["fault"],
                        "active_run": a["active_run"],
                    }
                    for a in arms
                ]
            )
            await self._emit_tool(
                call_id, "get_workspace_status", {}, "completed", summary
            )
            return summary
        except Exception as exc:
            err = f"Error reading workspace status: {exc}"
            await self._emit_tool(call_id, "get_workspace_status", {}, "error", err)
            return err

    @function_tool
    async def observe_cameras(
        self,
        question: str,
        cameras: str = "",
        arm_id: str = "",
    ) -> str:
        """Look through one or more robot/workspace cameras without moving any arm and answer a visual question.

        Args:
            question: What to check or answer from the live camera view(s).
            cameras: Optional comma-separated camera names (leave empty to inspect all available cameras across arms).
            arm_id: Optional arm ID to restrict which arm's cameras to inspect.
        """
        call_id = uuid4().hex[:8]
        cam_list = [c.strip() for c in cameras.split(",") if c.strip()]
        args = {"question": question, "cameras": cam_list, "arm_id": arm_id or None}
        await self._emit_tool(
            call_id, "observe_cameras", args, "started", arm_id=arm_id or None
        )
        try:
            resp = await self._bridge.post_json(
                "/api/tools/observe", args, timeout_s=45.0
            )
            if not resp.get("ok"):
                err = resp.get("error") or "Camera observation failed."
                await self._emit_tool(
                    call_id, "observe_cameras", args, "error", err, arm_id=arm_id or None
                )
                return err
            answer = resp.get("answer", "")
            used = ", ".join(resp.get("cameras_observed") or [])
            formatted = f"[Cameras: {used}] {answer}" if used else answer
            await self._emit_tool(
                call_id,
                "observe_cameras",
                args,
                "completed",
                formatted,
                arm_id=arm_id or None,
            )
            return formatted
        except Exception as exc:
            err = f"Could not observe cameras: {exc}"
            await self._emit_tool(
                call_id, "observe_cameras", args, "error", err, arm_id=arm_id or None
            )
            return err

    @function_tool
    async def command_arm(
        self,
        instruction: str,
        arm_id: str = "",
        harness: str = "",
    ) -> str:
        """Delegate a physical task to the target SO-101 arm via its configured or requested harness.

        Args:
            instruction: Clear, concrete description of what the arm should do.
            arm_id: Optional arm ID (leave empty for the primary arm when only one arm is connected).
            harness: Optional harness override ('raw_rua' or 'point_and_pick'). Leave empty for the arm's default.
        """
        call_id = uuid4().hex[:8]
        chosen_harness = harness.strip() if harness.strip() in ("raw_rua", "point_and_pick") else None
        args = {
            "instruction": instruction,
            "arm_id": arm_id or None,
            "harness": chosen_harness,
        }
        await self._emit_tool(
            call_id, "command_arm", args, "started", arm_id=arm_id or None
        )
        try:
            resp = await self._bridge.post_json(
                "/api/tools/arm-task", args, timeout_s=20.0
            )
            run_id = resp["run_id"]
            resolved_arm = resp["arm_id"]
            resolved_harness = resp.get("harness", "raw_rua")
            model = resp.get("model", "gpt-6.2-astra")
            msg = (
                f"Dispatched task {run_id} to arm '{resolved_arm}' via {resolved_harness} "
                f"({model}): {instruction}. Running in the background; you will be notified when it finishes."
            )
            await self._emit_tool(
                call_id,
                "command_arm",
                args,
                "completed",
                msg,
                arm_id=resolved_arm,
            )
            watcher = asyncio.create_task(
                self._watch_run_and_announce(run_id, resolved_arm, instruction)
            )
            self._watchers.add(watcher)
            watcher.add_done_callback(self._watchers.discard)
            return msg
        except Exception as exc:
            err = f"Could not start arm task: {exc}"
            await self._emit_tool(
                call_id, "command_arm", args, "error", err, arm_id=arm_id or None
            )
            return err

    @function_tool
    async def stop_arm(self, arm_id: str = "") -> str:
        """Immediately stop motion and cancel any running Astra task on one arm or all arms.

        Args:
            arm_id: Optional arm ID. Leave empty to stop all arms immediately.
        """
        call_id = uuid4().hex[:8]
        args = {"arm_id": arm_id or None}
        await self._emit_tool(
            call_id, "stop_arm", args, "started", arm_id=arm_id or None
        )
        try:
            resp = await self._bridge.post_json(
                "/api/tools/stop", args, timeout_s=10.0
            )
            summary = json.dumps(resp.get("results", resp))
            await self._emit_tool(
                call_id, "stop_arm", args, "completed", summary, arm_id=arm_id or None
            )
            return f"Stop issued: {summary}"
        except Exception as exc:
            err = f"Error issuing stop: {exc}"
            await self._emit_tool(
                call_id, "stop_arm", args, "error", err, arm_id=arm_id or None
            )
            return err

    async def cleanup(self) -> None:
        for task in list(self._watchers):
            task.cancel()


_load_env()
_BOOT_CONFIG = load_assistant_config(os.environ.get("VOICE_ASSISTANT_CONFIG"))
server = AgentServer(num_idle_processes=1)


@server.rtc_session(agent_name=_BOOT_CONFIG.livekit_agent_name)
async def entrypoint(ctx: JobContext) -> None:
    _load_env()
    runtime_cfg = load_assistant_config(os.environ.get("VOICE_ASSISTANT_CONFIG"))
    await ctx.connect()
    logger.info("Connected to LiveKit room: %s", ctx.room.name)

    bridge = BackendBridge(runtime_cfg.backend_url)
    session_ref: list[AgentSession] = []

    instructions = SYSTEM_INSTRUCTIONS
    try:
        ctx_data = await bridge.get_json("/api/context", timeout_s=5.0)
        prior_lines = ctx_data.get("lines") or []
        if prior_lines:
            instructions += (
                "\n\nRecent conversation and arm activity from earlier in this session:\n"
                + "\n".join(str(line) for line in prior_lines)
            )
    except Exception as exc:
        logger.debug("Could not load prior context: %s", exc)

    assistant = RobotVoiceAssistant(bridge, session_ref, instructions=instructions)

    realtime_llm = google.realtime.RealtimeModel(
        model=runtime_cfg.gemini_live_model,
        voice=runtime_cfg.gemini_voice,
        api_key=_gemini_api_key(),
        api_version="v1alpha",
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_LOW,
                end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                prefix_padding_ms=80,
                silence_duration_ms=700,
            )
        ),
    )
    session = AgentSession(llm=realtime_llm)
    session_ref.append(session)

    bg_tasks: set[asyncio.Task[object]] = set()
    seen_item_ids: set[str] = set()

    def _spawn(coro: Coroutine[object, object, object]) -> None:
        task = asyncio.create_task(coro)
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)

    @session.on("agent_state_changed")
    def _on_state(ev: object) -> None:
        _spawn(
            bridge.post_event(
                "voice_state",
                {
                    "state": str(getattr(ev, "new_state", "unknown")),
                    "room": ctx.room.name,
                },
            )
        )

    @session.on("error")
    def _on_error(ev: object) -> None:
        err = getattr(ev, "error", ev)
        logger.error("Voice session error: %s", err)
        _spawn(
            bridge.post_event(
                "voice_error",
                {"message": str(err)},
            )
        )

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev: object) -> None:
        text = (getattr(ev, "transcript", "") or "").strip()
        item_id = str(getattr(ev, "item_id", "") or "")
        if text and getattr(ev, "is_final", False):
            if item_id:
                seen_item_ids.add(item_id)
            _spawn(
                bridge.post_event(
                    "transcript",
                    {"role": "user", "text": text, "final": True, "item_id": item_id},
                )
            )

    @session.on("conversation_item_added")
    def _on_item(ev: object) -> None:
        item = getattr(ev, "item", None)
        role = getattr(item, "role", None)
        item_id = str(getattr(item, "id", "") or "")
        if role not in ("user", "assistant"):
            return
        if item_id and item_id in seen_item_ids:
            return
        text_content = getattr(item, "text_content", None)
        if callable(text_content):
            text = str(text_content() or "").strip()
        elif isinstance(text_content, str):
            text = text_content.strip()
        else:
            content = getattr(item, "content", None)
            text = (
                " ".join(str(c) for c in content).strip()
                if isinstance(content, list)
                else str(content or "").strip()
            )
        if text:
            if item_id:
                seen_item_ids.add(item_id)
            _spawn(
                bridge.post_event(
                    "transcript",
                    {"role": role, "text": text, "final": True, "item_id": item_id},
                )
            )

    @session.on("close")
    def _on_close(_ev: object) -> None:
        async def _teardown() -> None:
            await assistant.cleanup()
            await bridge.post_event(
                "voice_state",
                {"state": "disconnected", "room": ctx.room.name},
            )
            await bridge.close()

        _spawn(_teardown())

    await bridge.post_event(
        "voice_state",
        {"state": "listening", "room": ctx.room.name},
    )
    await session.start(
        agent=assistant,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=True,
            audio_output=True,
            text_input=True,
            text_output=True,
        ),
    )
    await session.generate_reply(
        instructions=(
            "Greet the user briefly (one short sentence) and let them know "
            "you're tuned in and ready to chat, check the cameras, or run arm tasks."
        )
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    _load_env()
    cli.run_app(server)


if __name__ == "__main__":
    main()
