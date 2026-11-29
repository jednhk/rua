"""Standalone aiohttp web server, LiveKit token minter, MJPEG proxy, and SSE hub."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from aiohttp import web
from dotenv import load_dotenv
from livekit import api as lk_api

from .arms import ArmRegistry
from .astra_runner import AstraArmRunner
from .config import AssistantConfig, load_assistant_config
from .events import EventHub
from .observer import CameraObserver
from .orchestrator import ChatOrchestrator

logger = logging.getLogger("rua.voice_web")

PACKAGE_DIR = Path(__file__).resolve().parent
APP_ROOT = PACKAGE_DIR.parent
HISTORY_PATH = APP_ROOT / "runs" / "history.jsonl"
STATIC_DIR = PACKAGE_DIR / "static"
REPO_ROOT = PACKAGE_DIR.parents[3]
LIVEKIT_UMD = (
    REPO_ROOT / "node_modules" / "livekit-client" / "dist" / "livekit-client.umd.js"
)


def _load_env() -> None:
    root_env = REPO_ROOT / ".env"
    if root_env.is_file():
        load_dotenv(root_env, override=False)
    load_dotenv(override=False)


class VoiceAssistantWebApp:
    """Owns the web routes, background arm state poller, observer, and Astra runner."""

    def __init__(self, config: AssistantConfig) -> None:
        self.config = config
        self.events = EventHub(history_path=HISTORY_PATH)
        self.registry = ArmRegistry(config.arms)
        self.observer = CameraObserver(self.registry, config)
        self.runner = AstraArmRunner(self.registry, config, self.events)
        self.chat = ChatOrchestrator(
            self.registry, self.observer, self.runner, config, self.events
        )
        self._poll_task: asyncio.Task[None] | None = None
        self._last_arms: list[dict[str, Any]] = []

    async def on_startup(self, _app: web.Application) -> None:
        await self.registry.open()
        self._last_arms = await self.registry.snapshot_all(
            self.runner.active_runs_by_arm()
        )
        self._poll_task = asyncio.create_task(self._poll_arms_loop())

    async def on_cleanup(self, _app: web.Application) -> None:
        if self._poll_task is not None:
            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._poll_task
        await self.registry.close()

    async def _poll_arms_loop(self) -> None:
        while True:
            try:
                snaps = await self.registry.snapshot_all(
                    self.runner.active_runs_by_arm()
                )
                self._last_arms = snaps
                self.events.publish("arm_state", {"arms": snaps})
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("Arm poll error: %s", exc)
            await asyncio.sleep(0.75)

    def build_app(self) -> web.Application:
        app = web.Application()
        app.on_startup.append(self.on_startup)
        app.on_cleanup.append(self.on_cleanup)
        app.add_routes(
            [
                web.get("/", self.handle_index),
                web.get("/static/livekit-client.umd.js", self.handle_livekit_umd),
                web.get("/api/health", self.handle_health),
                web.get("/api/state", self.handle_state),
                web.get("/api/context", self.handle_context),
                web.post("/api/history/clear", self.handle_clear_history),
                web.get("/api/events", self.handle_sse),
                web.post("/api/events", self.handle_post_event),
                web.post("/api/token", self.handle_token),
                web.post("/api/chat", self.handle_chat),
                web.get(
                    "/api/cameras/{arm_id}/{camera}/frame.jpg",
                    self.handle_camera_frame,
                ),
                web.get(
                    "/api/cameras/{arm_id}/{camera}/stream",
                    self.handle_camera_stream,
                ),
                web.post("/api/tools/observe", self.handle_observe),
                web.post("/api/tools/arm-task", self.handle_arm_task),
                web.get("/api/runs/{run_id}", self.handle_get_run),
                web.get("/api/runs/{run_id}/wait", self.handle_wait_run),
                web.post("/api/tools/stop", self.handle_stop),
                web.post("/api/arms/{arm_id}/enable", self.handle_enable_arm),
                web.post("/api/arms/{arm_id}/disable", self.handle_disable_arm),
                web.post("/api/arms/{arm_id}/harness", self.handle_set_harness),
                web.post("/api/arms/{arm_id}/phone-invite", self.handle_phone_invite),
            ]
        )
        return app

    async def handle_index(self, _req: web.Request) -> web.StreamResponse:
        return web.FileResponse(STATIC_DIR / "index.html")

    async def handle_livekit_umd(self, _req: web.Request) -> web.StreamResponse:
        if not LIVEKIT_UMD.is_file():
            return web.Response(
                status=404, text="livekit-client.umd.js not found in workspace"
            )
        return web.FileResponse(
            LIVEKIT_UMD, headers={"Content-Type": "application/javascript"}
        )

    async def handle_health(self, _req: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    async def handle_state(self, _req: web.Request) -> web.Response:
        snaps = await self.registry.snapshot_all(self.runner.active_runs_by_arm())
        self._last_arms = snaps
        return web.json_response(
            {
                "arms": snaps,
                "voice_state": self.events.voice_state,
                "events": self.events.recent_events(),
                "config": {
                    "livekit_room": self.config.livekit_room,
                    "gemini_live_model": self.config.gemini_live_model,
                    "gemini_vision_model": self.config.gemini_vision_model,
                    "astra_model": self.config.astra_model,
                    "point_and_pick_model": self.config.point_and_pick_model,
                    "livekit_configured": bool(
                        os.environ.get("LIVEKIT_URL")
                        and os.environ.get("LIVEKIT_API_KEY")
                        and os.environ.get("LIVEKIT_API_SECRET")
                    ),
                },
            }
        )

    async def handle_context(self, _req: web.Request) -> web.Response:
        lines = self.events.conversation_context_lines(max_items=30)
        return web.json_response({"lines": lines})

    async def handle_clear_history(self, _req: web.Request) -> web.Response:
        stopped = await self.runner.stop_run(None)
        self.events.clear_history()
        return web.json_response({"ok": True, "stopped": stopped})

    async def handle_post_event(self, req: web.Request) -> web.Response:
        body = await req.json()
        event_type = str(body.get("type") or "log")
        data = body.get("data")
        if not isinstance(data, dict):
            data = {"value": data}
        published = self.events.publish(event_type, data)
        return web.json_response(published)

    async def handle_sse(self, req: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(req)
        try:
            init_payload = {
                "type": "snapshot",
                "data": {
                    "arms": self._last_arms,
                    "voice_state": self.events.voice_state,
                    "events": self.events.recent_events(),
                },
            }
            await resp.write(f"data: {json.dumps(init_payload)}\n\n".encode())

            async for event in self.events.subscribe():
                await resp.write(f"data: {json.dumps(event)}\n\n".encode())
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        return resp

    async def handle_token(self, req: web.Request) -> web.Response:
        lk_url = os.environ.get("LIVEKIT_URL")
        api_key = os.environ.get("LIVEKIT_API_KEY")
        api_secret = os.environ.get("LIVEKIT_API_SECRET")
        if not (lk_url and api_key and api_secret):
            return web.json_response(
                {"error": "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set in .env"},
                status=500,
            )

        body: dict[str, Any] = {}
        if req.can_read_body:
            try:
                body = await req.json()
            except Exception:
                body = {}

        room_name = str(
            body.get("room") or f"{self.config.livekit_room}-{uuid4().hex[:6]}"
        )
        identity = str(body.get("identity") or f"operator-{uuid4().hex[:6]}")
        token = (
            lk_api.AccessToken(api_key, api_secret)
            .with_identity(identity)
            .with_name("Operator")
            .with_grants(
                lk_api.VideoGrants(
                    room_join=True,
                    room=room_name,
                    can_publish=True,
                    can_subscribe=True,
                    can_publish_data=True,
                )
            )
            .with_room_config(
                lk_api.RoomConfiguration(
                    agents=[
                        lk_api.RoomAgentDispatch(
                            agent_name=self.config.livekit_agent_name
                        )
                    ]
                )
            )
            .to_jwt()
        )
        return web.json_response(
            {
                "url": lk_url,
                "token": token,
                "room": room_name,
                "identity": identity,
                "agent_name": self.config.livekit_agent_name,
            }
        )

    async def handle_chat(self, req: web.Request) -> web.Response:
        body = await req.json()
        text = str(body.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "text is required"}, status=400)
        result = await self.chat.handle_message(text)
        status = 200 if result.get("ok") else 500
        return web.json_response(result, status=status)

    async def handle_camera_frame(self, req: web.Request) -> web.Response:
        arm_id = req.match_info["arm_id"]
        camera = req.match_info["camera"]
        try:
            jpeg = await self.registry.capture_camera_jpeg(arm_id, camera)
            return web.Response(
                body=jpeg,
                content_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=503)

    async def handle_camera_stream(self, req: web.Request) -> web.StreamResponse:
        arm_id = req.match_info["arm_id"]
        camera = req.match_info["camera"]
        boundary = "frame"
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": f"multipart/x-mixed-replace; boundary={boundary}",
                "Cache-Control": "no-store",
            },
        )
        await resp.prepare(req)
        try:
            while True:
                try:
                    jpeg = await self.registry.capture_camera_jpeg(arm_id, camera)
                    header = (
                        f"--{boundary}\r\n"
                        "Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg)}\r\n\r\n"
                    ).encode()
                    await resp.write(header + jpeg + b"\r\n")
                    await asyncio.sleep(0.11)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await asyncio.sleep(0.5)
        except (asyncio.CancelledError, ConnectionResetError):
            pass
        return resp

    async def handle_observe(self, req: web.Request) -> web.Response:
        body = await req.json()
        question = str(body.get("question") or "").strip()
        if not question:
            return web.json_response({"error": "question is required"}, status=400)
        cameras = body.get("cameras")
        if isinstance(cameras, str):
            cameras = [c.strip() for c in cameras.split(",") if c.strip()]
        arm_id = body.get("arm_id") or None
        from_ui = bool(body.get("emit_tool_event", False))
        call_id = uuid4().hex[:8]
        if from_ui:
            self.events.publish(
                "tool_call",
                {
                    "call_id": call_id,
                    "tool": "observe_cameras",
                    "args": {"question": question, "cameras": cameras or [], "arm_id": arm_id},
                    "status": "started",
                    "result": None,
                    "arm_id": arm_id,
                },
            )
        result = await self.observer.observe(
            question, arm_id=arm_id, cameras=cameras
        )
        if from_ui:
            self.events.publish(
                "tool_call",
                {
                    "call_id": call_id,
                    "tool": "observe_cameras",
                    "args": {"question": question, "cameras": cameras or [], "arm_id": arm_id},
                    "status": "completed" if result.get("ok") else "error",
                    "result": result.get("answer") or result.get("error"),
                    "arm_id": arm_id,
                },
            )
        return web.json_response(result)

    async def handle_arm_task(self, req: web.Request) -> web.Response:
        body = await req.json()
        instruction = str(body.get("instruction") or "").strip()
        if not instruction:
            return web.json_response({"error": "instruction is required"}, status=400)
        arm_id = body.get("arm_id") or None
        raw_harness = str(body.get("harness") or "").strip()
        harness = raw_harness if raw_harness in ("raw_rua", "point_and_pick") else None
        cameras = body.get("cameras") or None
        model = body.get("model") or None
        from_ui = bool(body.get("emit_tool_event", False))
        call_id = uuid4().hex[:8]
        if from_ui:
            self.events.publish(
                "tool_call",
                {
                    "call_id": call_id,
                    "tool": "command_arm",
                    "args": {
                        "instruction": instruction,
                        "arm_id": arm_id,
                        "harness": harness,
                    },
                    "status": "started",
                    "result": None,
                    "arm_id": arm_id,
                },
            )
        try:
            run = await self.runner.start_run(
                instruction,
                arm_id=arm_id,
                harness=harness,
                cameras=cameras,
                model=model,
            )
            if from_ui:
                self.events.publish(
                    "tool_call",
                    {
                        "call_id": call_id,
                        "tool": "command_arm",
                        "args": {
                            "instruction": instruction,
                            "arm_id": run.arm_id,
                            "harness": run.harness,
                        },
                        "status": "completed",
                        "result": f"Started run {run.run_id} via {run.harness} ({run.model}) on {run.arm_id}",
                        "arm_id": run.arm_id,
                    },
                )
            return web.json_response(run.to_dict(), status=202)
        except Exception as exc:
            if from_ui:
                self.events.publish(
                    "tool_call",
                    {
                        "call_id": call_id,
                        "tool": "command_arm",
                        "args": {"instruction": instruction, "arm_id": arm_id},
                        "status": "error",
                        "result": str(exc),
                        "arm_id": arm_id,
                    },
                )
            return web.json_response({"error": str(exc)}, status=409)

    async def handle_get_run(self, req: web.Request) -> web.Response:
        run_id = req.match_info["run_id"]
        run = self.runner.get_run(run_id)
        if run is None:
            return web.json_response({"error": f"Unknown run {run_id}"}, status=404)
        return web.json_response(run.to_dict())

    async def handle_wait_run(self, req: web.Request) -> web.Response:
        run_id = req.match_info["run_id"]
        try:
            run = await self.runner.wait_for_run(run_id, timeout=540.0)
            return web.json_response(run.to_dict())
        except KeyError:
            return web.json_response({"error": f"Unknown run {run_id}"}, status=404)
        except TimeoutError:
            run = self.runner.get_run(run_id)
            return web.json_response(
                run.to_dict() if run else {"error": "Timed out"}, status=504
            )

    async def handle_stop(self, req: web.Request) -> web.Response:
        body: dict[str, Any] = {}
        if req.can_read_body:
            try:
                body = await req.json()
            except Exception:
                body = {}
        arm_id = body.get("arm_id") or None
        results = await self.runner.stop_run(arm_id)
        self.events.publish(
            "tool_call",
            {
                "call_id": uuid4().hex[:8],
                "tool": "stop_arm",
                "args": {"arm_id": arm_id},
                "status": "completed",
                "result": json.dumps(results),
                "arm_id": arm_id,
            },
        )
        return web.json_response({"ok": True, "results": results})

    async def handle_enable_arm(self, req: web.Request) -> web.Response:
        arm_id = req.match_info["arm_id"]
        try:
            res = await self.registry.enable_arm(arm_id)
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_disable_arm(self, req: web.Request) -> web.Response:
        arm_id = req.match_info["arm_id"]
        try:
            res = await self.registry.disable_arm(arm_id)
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    async def handle_set_harness(self, req: web.Request) -> web.Response:
        arm_id = req.match_info["arm_id"]
        body = await req.json()
        harness = str(body.get("harness") or "").strip()
        if harness not in ("raw_rua", "point_and_pick"):
            return web.json_response(
                {"ok": False, "error": "harness must be 'raw_rua' or 'point_and_pick'"},
                status=400,
            )
        try:
            managed = self.registry.set_harness(arm_id, harness)
            snaps = await self.registry.snapshot_all(self.runner.active_runs_by_arm())
            self._last_arms = snaps
            self.events.publish("arm_state", {"arms": snaps})
            return web.json_response(
                {"ok": True, "arm_id": managed.config.id, "harness": managed.config.harness}
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=404)

    async def handle_phone_invite(self, req: web.Request) -> web.Response:
        arm_id = req.match_info["arm_id"]
        label = "scene"
        if req.can_read_body:
            with contextlib.suppress(Exception):
                body = await req.json()
                if isinstance(body, dict) and body.get("label"):
                    label = str(body["label"])
        try:
            invite = await self.registry.create_phone_invite(arm_id, label)
            return web.json_response({"ok": True, "invite": invite})
        except Exception as exc:
            msg = str(exc)
            status = 409 if "Local cameras only" in msg else 500
            return web.json_response(
                {"ok": False, "error": msg, "local_only": "Local cameras only" in msg},
                status=status,
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    _load_env()
    config = load_assistant_config(os.environ.get("VOICE_ASSISTANT_CONFIG"))
    server = VoiceAssistantWebApp(config)
    logger.info(
        "Voice Assistant dashboard on http://%s:%d (Astra: %s, Gemini Live: %s)",
        config.web_host,
        config.web_port,
        config.astra_model,
        config.gemini_live_model,
    )
    web.run_app(
        server.build_app(),
        host=config.web_host,
        port=config.web_port,
        print=None,
    )


if __name__ == "__main__":
    main()
