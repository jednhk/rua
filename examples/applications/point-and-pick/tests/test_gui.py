import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
from google.genai import types as genai_types
from point_and_pick import grasp_pose
from point_and_pick.arm_config import ArmProfileConfig, config_path_for
from point_and_pick.gui_runtime import (
    CameraMetrics,
    GuiController,
    _jpeg_dimensions,
    detect_mode_from_cameras,
    normalize_phone_label,
    parse_phone_invite,
    resolve_media_endpoint,
    resolve_profile,
)
from point_and_pick.gui_server import GuiServer
from point_and_pick.object_finder import ObjectFinder, encode_jpeg
from point_and_pick.shared_context import SharedContext, context_file_for
from point_and_pick.skills.agent_loop import AgentLoop
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.demo_actions import GiveToHand, PointAtItem, WaveHi
from point_and_pick.skills.drop import TrackNDropSide, TrackNDropTop
from point_and_pick.skills.events import AgentEvent
from point_and_pick.skills.grasp import TrackNPickSide, TrackNPickTop
from point_and_pick.skills.handover import PlaceOnHand, TakeFromHand
from point_and_pick.skills.motion import LocateSkill
from point_and_pick.skills.router import DEFAULT_ROBOT_TOOLS, SkillRouter
from point_and_pick.skills.survey import (
    ContextRead,
    FindItem,
    GoObserve,
    ObserveWorkspace,
)
from point_and_pick.station_frames import camera_jpeg_with_retry
from point_and_pick.workspace import survey_file_for
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import RobotTools, StationClient
from hebbian_rua.client.contract.station_api import PhoneInvite
from hebbian_rua.client.llm.gemini import GeminiRobotTools
from hebbian_rua.client.station_types import CameraJpeg

SAMPLE_WRIST = {
    "camera": "wrist",
    "image_width": 640,
    "image_height": 480,
    "camera_matrix": [[312.0, 0.0, 320.0], [0.0, 312.0, 240.0], [0.0, 0.0, 1.0]],
    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    "tool_from_camera": [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.06],
        [0.0, 0.0, 1.0, -0.09],
        [0.0, 0.0, 0.0, 1.0],
    ],
}

SAMPLE_SCENE = {
    "camera": "sim_scene",
    "image_width": 640,
    "image_height": 480,
    "camera_matrix": [[415.0, 0.0, 320.0], [0.0, 415.0, 240.0], [0.0, 0.0, 1.0]],
    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    "world_from_camera": [
        [0.0, 0.55, -0.83, 0.75],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -0.83, -0.55, 0.45],
        [0.0, 0.0, 0.0, 1.0],
    ],
}


class GuiProfileTests(unittest.TestCase):
    def test_sim_cameras_resolve_sim_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal_dir = Path(tmp)
            ArmProfileConfig(
                mode="sim",
                wrist_camera="sim_wrist",
                scene_camera="sim_scene",
                extra_cameras=["sim_overview"],
                jaws_flipped=False,
                gripper_range_rad=1.5,
                phone_search_locked=False,
                survey_pose=[0.0, -1.36, 0.27, 1.65, -1.51],
                wrist_calibration=SAMPLE_WRIST,
                scene_calibration=SAMPLE_SCENE,
            ).save(config_path_for("sim", cal_dir))
            profile = resolve_profile(
                ["sim_wrist", "sim_scene", "sim_overview"],
                calibration_dir=cal_dir,
                env={},
            )
            self.assertEqual(profile.mode, "sim")
            self.assertEqual(profile.config_path, cal_dir / "sim_config.json")
            self.assertEqual(profile.wrist_camera, "sim_wrist")
            self.assertEqual(profile.scene_camera, "sim_scene")
            self.assertEqual(profile.extra_cameras, ("sim_overview",))
            self.assertTrue(profile.scene_calibrated)
            self.assertEqual(
                profile.config.wrist_camera_calibration().intrinsics.image_width, 640
            )
            self.assertFalse(profile.jaws_flipped)
            self.assertAlmostEqual(profile.gripper_range_rad, 1.5)
            self.assertFalse(profile.phone_search_locked)

    def test_real_wrist_only_defaults_and_env_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal_dir = Path(tmp)
            (cal_dir / "wrist_camera.json").write_text(json.dumps(SAMPLE_WRIST))
            profile = resolve_profile(["wrist"], calibration_dir=cal_dir, env={})
            self.assertEqual(profile.mode, "real")
            self.assertEqual(profile.config_path, cal_dir / "real_config.json")
            self.assertEqual(profile.wrist_camera, "wrist")
            self.assertIsNone(profile.scene_camera)
            self.assertTrue(profile.jaws_flipped)
            self.assertAlmostEqual(profile.gripper_range_rad, 1.905)
            self.assertTrue(profile.phone_search_locked)

            overridden = resolve_profile(
                ["wrist", "phone_scene"],
                calibration_dir=cal_dir,
                env={
                    "POINT_AND_PICK_JAWS_FLIPPED": "0",
                    "POINT_AND_PICK_GRIPPER_RANGE_RAD": "1.75",
                },
            )
            self.assertEqual(overridden.scene_camera, "phone_scene")
            self.assertFalse(overridden.scene_calibrated)
            self.assertFalse(overridden.jaws_flipped)
            self.assertAlmostEqual(overridden.gripper_range_rad, 1.75)
            self.assertTrue(overridden.phone_search_locked)

    def test_unknown_cameras_raise(self) -> None:
        with self.assertRaises(RuntimeError):
            detect_mode_from_cameras(["overhead"])

    def test_sim_and_real_survey_and_context_files_are_isolated(self) -> None:
        self.assertEqual(survey_file_for("wrist").name, "survey_pose.json")
        self.assertEqual(
            survey_file_for("sim_wrist").name, "survey_pose_sim_wrist.json"
        )
        self.assertNotEqual(survey_file_for("wrist"), survey_file_for("sim_wrist"))

        self.assertEqual(context_file_for("real").name, "shared_context.json")
        self.assertEqual(context_file_for("sim").name, "shared_context_sim.json")
        self.assertNotEqual(context_file_for("real"), context_file_for("sim"))

    def test_default_gemini_models_and_tool_declarations(self) -> None:
        finder = ObjectFinder()
        self.assertEqual(finder.provider, "gemini")
        self.assertEqual(finder.model, "gemini-4-hydrogen")

        self.assertEqual(
            DEFAULT_ROBOT_TOOLS,
            {
                "action_sequence",
                "preview_pose",
                "move_arms",
                "set_arm_gripper",
                "observe",
                "stop",
            },
        )
        dummy_ctx = ArmContext(
            cast(StationClient, None),
            cast(Any, None),
            "arm",
            "sim_wrist",
            WristCameraCalibration.from_dict(SAMPLE_WRIST),
            finder,
        )
        shared = SharedContext()
        router = SkillRouter(
            [
                GoObserve(dummy_ctx),
                FindItem(dummy_ctx),
                ObserveWorkspace(dummy_ctx),
                LocateSkill(dummy_ctx),
                PointAtItem(dummy_ctx),
                WaveHi(dummy_ctx),
                TrackNPickTop(dummy_ctx),
                TrackNPickSide(dummy_ctx),
                TrackNDropTop(dummy_ctx),
                TrackNDropSide(dummy_ctx),
                GiveToHand(dummy_ctx),
                PlaceOnHand(dummy_ctx),
                TakeFromHand(dummy_ctx),
                ContextRead(shared),
            ]
        )
        loop = AgentLoop(router)
        self.assertEqual(loop.provider, "gemini")
        self.assertEqual(loop.model, "gemini-4-carbon")
        self.assertEqual(loop.thinking_level, "low")

        adapter = GeminiRobotTools(cast(RobotTools, router))
        decls = adapter.tools[0].function_declarations
        assert decls is not None
        self.assertEqual(len(decls), 14)

    def test_runtime_gripper_reconfiguration(self) -> None:
        orig_flipped = grasp_pose.JAWS_FLIPPED
        orig_range = grasp_pose.OPEN_ANGLE_RAD
        try:
            grasp_pose.configure_gripper(jaws_flipped=True, open_angle_rad=1.905)
            self.assertTrue(grasp_pose.JAWS_FLIPPED)
            self.assertAlmostEqual(grasp_pose.OPEN_ANGLE_RAD, 1.905)
            grasp_pose.configure_gripper(jaws_flipped=False, open_angle_rad=1.5)
            self.assertFalse(grasp_pose.JAWS_FLIPPED)
            self.assertAlmostEqual(grasp_pose.OPEN_ANGLE_RAD, 1.5)
        finally:
            grasp_pose.configure_gripper(
                jaws_flipped=orig_flipped, open_angle_rad=orig_range
            )


class GuiServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.orig_flipped = grasp_pose.JAWS_FLIPPED
        self.orig_range = grasp_pose.OPEN_ANGLE_RAD
        self.controller = GuiController(station_url="http://127.0.0.1:9")
        self.server = GuiServer(self.controller, host="127.0.0.1", port=0)
        await self.server.start()

    async def asyncTearDown(self) -> None:
        await self.server.close()
        await self.controller.shutdown()
        grasp_pose.configure_gripper(
            jaws_flipped=self.orig_flipped, open_angle_rad=self.orig_range
        )

    async def _http(
        self, method: str, path: str, body: dict[str, object] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        reader, writer = await asyncio.open_connection("127.0.0.1", self.server.port)
        try:
            raw_body = b"" if body is None else json.dumps(body).encode("utf-8")
            req = (
                f"{method} {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(raw_body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + raw_body
            writer.write(req)
            await writer.drain()
            raw = await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()
        head, _, payload = raw.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        status = int(lines[0].split(" ")[1])
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        return status, headers, payload

    async def test_serves_html_and_state(self) -> None:
        status, headers, body = await self._http("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertIn(b"STOP", body)
        self.assertIn(b"Wave Hi", body)
        self.assertIn(b"Voice", body)

        status, _, body = await self._http("GET", "/api/state")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["state"]["phase"], "disconnected")
        self.assertIn("hardware", data["state"])
        self.assertFalse(data["state"]["idle_breath_enabled"])
        self.assertIsInstance(data["state"]["gesture_watch_enabled"], bool)

        status, _, body = await self._http(
            "POST",
            "/api/action",
            {"action": "set_idle_breath", "enabled": True},
        )
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertTrue(self.controller.idle_breath_enabled)

        status, _, body = await self._http(
            "POST",
            "/api/action",
            {"action": "set_gesture_watch", "enabled": False},
        )
        self.assertEqual(status, 200)
        self.assertFalse(self.controller.gesture_watch_enabled)

        status, _, body = await self._http(
            "POST",
            "/api/action",
            {"action": "set_gesture_watch", "enabled": True},
        )
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertTrue(self.controller.gesture_watch_enabled)

    async def test_stop_and_clear_halt_and_gripper_action(self) -> None:
        status, _, body = await self._http("POST", "/api/stop", {})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertTrue(self.controller.halted)

        status, _, body = await self._http(
            "POST",
            "/api/action",
            {
                "action": "set_gripper_config",
                "jaws_flipped": False,
                "gripper_range_rad": 1.65,
            },
        )
        self.assertEqual(status, 200)
        self.assertFalse(grasp_pose.JAWS_FLIPPED)
        self.assertAlmostEqual(grasp_pose.OPEN_ANGLE_RAD, 1.65)

        status, _, _ = await self._http("POST", "/api/action", {"action": "clear_halt"})
        self.assertEqual(status, 200)
        self.assertFalse(self.controller.halted)

    async def test_camera_jpeg_with_retry_recovers_from_busy_503(self) -> None:
        calls = 0

        class FlakyStation:
            async def camera_jpeg(self, camera: str) -> object:
                nonlocal calls
                calls += 1
                if calls < 3:
                    raise RuntimeError(
                        'HTTP 503: {"detail":"Camera forwarding is busy"}'
                    )
                return {"camera": camera, "jpeg": b"ok"}

        result = await camera_jpeg_with_retry(
            cast(StationClient, FlakyStation()), "sim_wrist"
        )
        self.assertEqual(calls, 3)
        self.assertEqual(result, {"camera": "sim_wrist", "jpeg": b"ok"})

    async def test_gemini_agent_loop_executes_tool_and_preserves_thoughts(self) -> None:
        shared = SharedContext()
        router = SkillRouter([ContextRead(shared)])
        loop = AgentLoop(router)
        responses = [
            genai_types.GenerateContentResponse(
                candidates=[
                    genai_types.Candidate(
                        finish_reason=genai_types.FinishReason.STOP,
                        content=genai_types.Content(
                            role="model",
                            parts=[
                                genai_types.Part(
                                    thought_signature=b"sig-carbon-1",
                                    function_call=genai_types.FunctionCall(
                                        id="call-1",
                                        name="context_read",
                                        args={},
                                    ),
                                )
                            ],
                        ),
                    )
                ]
            ),
            genai_types.GenerateContentResponse(
                candidates=[
                    genai_types.Candidate(
                        finish_reason=genai_types.FinishReason.STOP,
                        content=genai_types.Content(
                            role="model",
                            parts=[
                                genai_types.Part.from_text(
                                    text="Checked the workspace context."
                                )
                            ],
                        ),
                    )
                ]
            ),
        ]
        seen_configs: list[object] = []

        class FakeModels:
            last_model: str = ""

            async def generate_content(
                self, *, model: str, contents: object, config: object
            ) -> genai_types.GenerateContentResponse:
                self.last_model = model
                seen_configs.append(config)
                return responses.pop(0)

        fake_models = FakeModels()

        class FakeAioClient:
            models = fake_models

            async def __aenter__(self) -> "FakeAioClient":
                return self

            async def __aexit__(self, *_: object) -> None:
                return None

        with patch.object(loop, "_gemini_aio", return_value=FakeAioClient()):
            reply = await loop.handle(
                AgentEvent("task", {"type": "task", "request": "What was seen?"})
            )

        self.assertEqual(reply, "Checked the workspace context.")
        self.assertEqual(fake_models.last_model, "gemini-4-carbon")
        self.assertEqual(len(seen_configs), 2)
        parts = loop._gemini_history[1].parts
        assert parts is not None
        self.assertEqual(parts[0].thought_signature, b"sig-carbon-1")
        loop.reset()
        self.assertEqual(loop._gemini_history, [])

    async def test_camera_snapshot_and_sse_init(self) -> None:
        status, _, _ = await self._http("GET", "/api/camera/wrist.jpg")
        self.assertEqual(status, 404)

        self.controller._jpegs["wrist"] = b"\xff\xd8\xffdemo\xff\xd9"
        self.controller.cameras["wrist"] = CameraMetrics(
            transport="usb-direct", direct_usb=True, seq=7
        )
        status, headers, body = await self._http("GET", "/api/camera/wrist.jpg")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "image/jpeg")
        self.assertEqual(headers["x-frame-seq"], "7")
        self.assertEqual(body, b"\xff\xd8\xffdemo\xff\xd9")

        status, headers, body = await self._http("GET", "/api/camera/wrist.jpg?after=7")
        self.assertEqual(status, 204)
        self.assertEqual(headers["x-frame-seq"], "7")
        self.assertEqual(body, b"")

        reader, writer = await asyncio.open_connection("127.0.0.1", self.server.port)
        try:
            writer.write(b"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            await writer.drain()
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=2.0)
            self.assertIn(b"text/event-stream", head)
            chunk = await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout=2.0)
            self.assertTrue(chunk.startswith(b"data: "))
            event = json.loads(chunk[6:].decode("utf-8"))
            self.assertEqual(event["type"], "init")
            self.assertEqual(event["state"]["phase"], "disconnected")
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_phone_invite_endpoint_and_label_normalization(self) -> None:
        self.assertEqual(normalize_phone_label("scene"), "scene")
        self.assertEqual(normalize_phone_label("phone_scene"), "scene")
        self.assertEqual(normalize_phone_label("Table-Left"), "table_left")
        self.assertEqual(normalize_phone_label("   "), "scene")

        fake_invite = PhoneInvite(
            camera_name="phone_scene",
            qr_code_image="data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
            url="https://hebbian-robotics.github.io/livekit-cameras/#url=wss%3A%2F%2Fdemo.livekit.cloud&token=tok123",
        )
        parsed = parse_phone_invite(fake_invite, label="scene")
        self.assertEqual(parsed["camera_name"], "phone_scene")
        self.assertEqual(parsed["server_url"], "wss://demo.livekit.cloud")
        self.assertEqual(parsed["publishing_token"], "tok123")
        self.assertEqual(
            parsed["camera_page_url"],
            "https://hebbian-robotics.github.io/livekit-cameras/",
        )

        class FakeInviteStation:
            last_label: str = ""

            async def phone_invite(self, label: str) -> PhoneInvite:
                self.last_label = label
                return fake_invite

        fake_station = FakeInviteStation()
        self.controller.station = cast(StationClient, fake_station)
        try:
            status, _, body = await self._http(
                "POST", "/api/phone-invite", {"label": "phone_scene"}
            )
            self.assertEqual(status, 200)
            payload = json.loads(body)
            self.assertTrue(payload["ok"])
            self.assertEqual(fake_station.last_label, "scene")
            self.assertEqual(payload["invite"]["camera_name"], "phone_scene")
            snap_invite = cast(
                dict[str, object], self.controller.snapshot()["phone_invite"]
            )
            self.assertEqual(snap_invite["camera_name"], "phone_scene")
        finally:
            self.controller.station = None

    async def test_direct_usb_media_endpoint_and_zero_reencode_passthrough(
        self,
    ) -> None:
        async def handle_media(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await reader.readuntil(b"\r\n\r\n")
            data = b'[{"name":"wrist","available":true}]'
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
                + data
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        media_srv = await asyncio.start_server(handle_media, "127.0.0.1", 0)
        port = media_srv.sockets[0].getsockname()[1]
        media_url = f"http://127.0.0.1:{port}"
        try:
            override, usb_names = await resolve_media_endpoint(
                "http://127.0.0.1:9999", env={"HEBBIAN_MEDIA_SERVER": media_url}
            )
            self.assertEqual(override, media_url)
            self.assertEqual(usb_names, {"wrist"})
        finally:
            media_srv.close()
            await media_srv.wait_closed()

        raw_img = np.zeros((480, 640, 3), dtype=np.uint8)
        raw_jpeg = encode_jpeg(raw_img)
        self.assertEqual(_jpeg_dimensions(raw_jpeg), (640, 480))

        class FakeUsbStation:
            async def camera_jpeg(self, camera: str) -> CameraJpeg:
                return CameraJpeg(raw_jpeg, (1.0, 1.01), 123_456_789)

        ctx = ArmContext(
            cast(StationClient, FakeUsbStation()),
            cast(Any, None),
            "arm",
            "wrist",
            WristCameraCalibration.from_dict(SAMPLE_WRIST),
            ObjectFinder(),
        )
        self.controller.cameras["wrist"] = CameraMetrics(
            transport="usb-direct", direct_usb=True
        )
        fresh = await self.controller._poll_wrist_camera(
            cast(StationClient, FakeUsbStation()), ctx, "wrist"
        )
        self.assertTrue(fresh)
        # Exact USB JPEG bytes passed straight through without re-encoding.
        self.assertIs(self.controller._jpegs["wrist"], raw_jpeg)
        self.assertEqual(self.controller.cameras["wrist"].seq, 1)
        # Duplicate timestamp is skipped cleanly.
        duplicate = await self.controller._poll_wrist_camera(
            cast(StationClient, FakeUsbStation()), ctx, "wrist"
        )
        self.assertFalse(duplicate)
        self.assertEqual(self.controller.cameras["wrist"].seq, 1)
