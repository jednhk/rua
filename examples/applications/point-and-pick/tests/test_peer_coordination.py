"""Hardware-free tests for multi-robot peer sharing, camera views, and delegation."""

import asyncio
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from google.genai import types as genai_types
from point_and_pick.arm_config import ArmProfileConfig
from point_and_pick.gui_runtime import GuiController, ModeProfile
from point_and_pick.gui_server import GuiServer, HttpRequest
from point_and_pick.peer_setup import make_pairing_code, parse_pairing_code
from point_and_pick.shared_context import ContextItem, SharedContext, context_file_for
from point_and_pick.skills.agent_loop import AgentLoop
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.peer import PeerCommand, PeerInspect
from point_and_pick.skills.router import SkillRouter
from point_and_pick.skills.survey import ContextRead
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import RobotTools, StationClient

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


class _FakeArm:
    def __init__(self, arm_name: str, motion_calls: list[str]) -> None:
        self._arm_name = arm_name
        self._motion_calls = motion_calls

    async def state(self) -> SimpleNamespace:
        return SimpleNamespace(
            mode="enabled",
            measured_joints=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            gripper_opening=0.8,
            active_trip=None,
            tool=SimpleNamespace(
                position=[0.2, 0.0, 0.25], quaternion=[0.0, 0.0, 0.0, 1.0]
            ),
        )

    async def enable(self) -> SimpleNamespace:
        return SimpleNamespace(completed=True, outcome="completed", detail="")

    async def stop(self) -> SimpleNamespace:
        self._motion_calls.append(f"{self._arm_name}:stop")
        return SimpleNamespace(completed=True, outcome="stopped")


class _FakeStation:
    def __init__(self, arm_name: str, motion_calls: list[str]) -> None:
        self._arm_name = arm_name
        self._motion_calls = motion_calls

    def arm(self, name: str) -> _FakeArm:
        return _FakeArm(name, self._motion_calls)

    async def resolve_arm_name(self, _: object) -> str:
        return self._arm_name

    async def __aexit__(self, *_: object) -> None:
        return None


class _FakePickInput(SkillInput):
    label: str


class _FakePickSkill(Skill[_FakePickInput]):
    name = "track_n_pick_top"
    description = "Fake pick skill for testing."
    input_model = _FakePickInput
    moves_arm = True

    def __init__(self, arm_name: str, motion_calls: list[str]) -> None:
        self._arm_name = arm_name
        self._motion_calls = motion_calls

    async def run(self, args: _FakePickInput) -> SkillResult:
        self._motion_calls.append(f"{self._arm_name}:pick:{args.label}")
        return SkillResult({"picked": True, "label": args.label})


class _FakeRobotTools:
    def __init__(self, arm_name: str, station: _FakeStation) -> None:
        self._arm_name = arm_name
        # The agent loop reads arm state through these, like real RobotTools.
        self.station = station
        self.arm = arm_name
        self.tools: list[Any] = []

    async def observe(self) -> SimpleNamespace:
        return SimpleNamespace(
            text=f"arm={self._arm_name} idle",
            data=None,
            cameras={},
            revisions={},
        )


def _wire_fake_connected_controller(
    controller: GuiController,
    *,
    arm_name: str,
    raw_wrist_jpeg: bytes,
    annotated_wrist_jpeg: bytes,
    motion_calls: list[str],
    shared_items: list[ContextItem] | None = None,
) -> None:
    controller.station = cast(StationClient, _FakeStation(arm_name, motion_calls))
    controller.arm = arm_name
    controller.phase = "connected"
    # A connected arm that runs agent requests holds the motor lease; without
    # it the GUI is camera-only and refuses arm requests.
    controller.lease_held = True
    controller.profile = ModeProfile(
        mode="sim",
        wrist_camera="sim_wrist",
        scene_camera=None,
        extra_cameras=(),
        config=ArmProfileConfig(
            mode="sim",
            wrist_camera="sim_wrist",
            scene_camera=None,
            wrist_calibration=SAMPLE_WRIST,
        ),
        scene_calibrated=False,
        jaws_flipped=False,
        gripper_range_rad=1.5,
        phone_search_locked=True,
    )
    controller._raw_jpegs["sim_wrist"] = raw_wrist_jpeg
    controller._jpegs["sim_wrist"] = annotated_wrist_jpeg
    controller.shared = SharedContext(
        list(shared_items or []),
        path=Path(tempfile.mkdtemp()) / f"{arm_name}.json",
    )
    controller.ctx = ArmContext(
        controller.station,
        cast(Any, None),
        arm_name,
        "sim_wrist",
        WristCameraCalibration.from_dict(SAMPLE_WRIST),
        cast(Any, None),
    )
    skills: list[Skill[Any]] = [
        _FakePickSkill(arm_name, motion_calls),
        ContextRead(controller.shared),
    ]
    if controller.peers.has_peers():
        skills.append(PeerInspect(controller._skill_peer_inspect))
        skills.append(PeerCommand(controller._skill_peer_command))
    router = SkillRouter(
        skills,
        robot=cast(
            RobotTools,
            _FakeRobotTools(arm_name, cast(_FakeStation, controller.station)),
        ),
        robot_tools=(),
    )
    controller.wrist_router = router
    controller.delegated_router = router.without("peer_command")
    controller.wrist_agent = AgentLoop(router)
    controller.delegated_agent = AgentLoop(controller.delegated_router)


def _extract_tool_names(config: genai_types.GenerateContentConfig) -> set[str]:
    names: set[str] = set()
    for tool in config.tools or ():
        if isinstance(tool, genai_types.Tool):
            for decl in tool.function_declarations or ():
                if decl.name:
                    names.add(decl.name)
    return names


def _extract_text(contents: list[genai_types.Content]) -> str:
    return "\n".join(
        part.text for content in contents for part in (content.parts or ()) if part.text
    )


def _extract_images(contents: list[genai_types.Content]) -> list[bytes]:
    return [
        part.inline_data.data
        for content in contents
        for part in (content.parts or ())
        if part.inline_data is not None and part.inline_data.data is not None
    ]


def _has_function_response(contents: list[genai_types.Content]) -> bool:
    return any(
        any(part.function_response is not None for part in (content.parts or ()))
        for content in contents
    )


def _fn_call_response(
    call_id: str, name: str, args: dict[str, object]
) -> genai_types.GenerateContentResponse:
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                finish_reason=genai_types.FinishReason.STOP,
                content=genai_types.Content(
                    role="model",
                    parts=[
                        genai_types.Part(
                            function_call=genai_types.FunctionCall(
                                id=call_id, name=name, args=args
                            )
                        )
                    ],
                ),
            )
        ]
    )


def _text_response(text: str) -> genai_types.GenerateContentResponse:
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                finish_reason=genai_types.FinishReason.STOP,
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=text)],
                ),
            )
        ]
    )


class PeerCoordinationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.ctrl_a = GuiController(
            station_url="http://127.0.0.1:9",
            robot_name="arm-a",
            peer_token="secret-token",
        )
        self.ctrl_b = GuiController(
            station_url="http://127.0.0.1:9",
            robot_name="arm-b",
            peer_token="secret-token",
        )
        self.srv_a = GuiServer(self.ctrl_a, host="127.0.0.1", port=0)
        self.srv_b = GuiServer(self.ctrl_b, host="127.0.0.1", port=0)
        await self.srv_a.start()
        await self.srv_b.start()
        self.ctrl_a.peers.add_peer(f"http://127.0.0.1:{self.srv_b.port}")
        self.ctrl_b.peers.add_peer(f"http://127.0.0.1:{self.srv_a.port}")

    async def asyncTearDown(self) -> None:
        await self.srv_a.close()
        await self.srv_b.close()
        await self.ctrl_a.shutdown()
        await self.ctrl_b.shutdown()

    async def _http(
        self,
        port: int,
        method: str,
        path: str,
        body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, bytes]:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            raw_body = b"" if body is None else json.dumps(body).encode("utf-8")
            extra_headers = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
            req = (
                f"{method} {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1\r\n"
                f"{extra_headers}"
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
        status = int(head.decode("latin-1").split("\r\n")[0].split(" ")[1])
        return status, payload

    def test_context_file_isolated_by_robot_name(self) -> None:
        a = context_file_for("sim", "arm-a")
        b = context_file_for("sim", "arm-b")
        self.assertNotEqual(a, b)
        self.assertEqual(a.name, "shared_context_sim_arm-a.json")
        self.assertEqual(b.name, "shared_context_sim_arm-b.json")

    async def test_peer_auth_raw_camera_and_proxy(self) -> None:
        status, _ = await self._http(self.srv_a.port, "GET", "/api/peer/info")
        self.assertEqual(status, 401)

        motion_calls: list[str] = []
        _wire_fake_connected_controller(
            self.ctrl_a,
            arm_name="so101_a",
            raw_wrist_jpeg=b"raw-a-jpeg",
            annotated_wrist_jpeg=b"annotated-a-jpeg",
            motion_calls=motion_calls,
            shared_items=[ContextItem("red block", 5.0, "wrist", time.time())],
        )
        status, body = await self._http(
            self.srv_a.port,
            "GET",
            "/api/peer/info",
            headers={"Authorization": "Bearer secret-token"},
        )
        self.assertEqual(status, 200)
        info = json.loads(body)
        self.assertEqual(info["robot_name"], "arm-a")
        self.assertEqual(info["shared_items"][0]["label"], "red block")

        status, raw_bytes = await self._http(
            self.srv_a.port,
            "GET",
            "/api/peer/camera/wrist.jpg?raw=1",
            headers={"Authorization": "Bearer secret-token"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(raw_bytes, b"raw-a-jpeg")

        # Resolve peer name via refresh, then verify browser proxy on GUI B works without token
        await self.ctrl_b.peers.refresh_all(include_wrist=False, include_scene=False)
        status, proxied = await self._http(
            self.srv_b.port, "GET", "/api/peers/arm-a/camera/wrist.jpg"
        )
        self.assertEqual(status, 200)
        self.assertEqual(proxied, b"raw-a-jpeg")

    async def test_self_name_is_not_treated_as_unknown_peer(self) -> None:
        motion_calls: list[str] = []
        _wire_fake_connected_controller(
            self.ctrl_a,
            arm_name="so101_a",
            raw_wrist_jpeg=b"raw-a",
            annotated_wrist_jpeg=b"ann-a",
            motion_calls=motion_calls,
        )
        # peer_inspect with its own name returns the local view, not an error.
        data, cameras = await self.ctrl_a._skill_peer_inspect("ARM-A")
        self.assertNotIn("error", data)
        self.assertEqual(data["peers"], {})
        self.assertEqual(cameras, {"self_arm-a_wrist": b"raw-a"})

        # peer_command to itself is refused with a clear, actionable message.
        result = await self.ctrl_a._skill_peer_command("arm-a", "Pick it up", True)
        self.assertTrue(result.is_error)
        self.assertIn("is you, not a peer", str(result.data["error"]))
        self.assertEqual(motion_calls, [])

    async def test_red_block_on_arm_a_delegates_without_moving_arm_b(self) -> None:
        motion_calls: list[str] = []
        now = time.time()
        _wire_fake_connected_controller(
            self.ctrl_a,
            arm_name="so101_a",
            raw_wrist_jpeg=b"jpeg-with-red-block",
            annotated_wrist_jpeg=b"jpeg-with-red-block-ann",
            motion_calls=motion_calls,
            shared_items=[ContextItem("red block", 0.0, "wrist", now)],
        )
        _wire_fake_connected_controller(
            self.ctrl_b,
            arm_name="so101_b",
            raw_wrist_jpeg=b"jpeg-empty-table",
            annotated_wrist_jpeg=b"jpeg-empty-table-ann",
            motion_calls=motion_calls,
            shared_items=[ContextItem("blue block", 0.0, "wrist", now)],
        )

        # Delegated router on arm-a excludes peer_command to prevent loops
        assert self.ctrl_a.wrist_router is not None
        assert self.ctrl_a.delegated_router is not None
        self.assertIn("peer_command", {t.name for t in self.ctrl_a.wrist_router.tools})
        self.assertNotIn(
            "peer_command", {t.name for t in self.ctrl_a.delegated_router.tools}
        )

        async def fake_generate_content(
            *,
            model: str,
            contents: list[genai_types.Content],
            config: genai_types.GenerateContentConfig,
        ) -> genai_types.GenerateContentResponse:
            tool_names = _extract_tool_names(config)
            text_blob = _extract_text(contents)
            if "peer_arm-a_wrist" in text_blob and "peer_command" in tool_names:
                images = _extract_images(contents)
                self.assertIn(b"jpeg-empty-table", images)
                self.assertIn(b"jpeg-with-red-block", images)
                if not _has_function_response(contents):
                    return _fn_call_response(
                        "call-delegate-1",
                        "peer_command",
                        {
                            "peer_name": "arm-a",
                            "request": "Pick up the red block",
                            "wait": True,
                        },
                    )
                return _text_response(
                    "Delegated to arm-a; arm-a picked up the red block."
                )

            self.assertNotIn("peer_command", tool_names)
            if not _has_function_response(contents):
                return _fn_call_response(
                    "call-pick-a", "track_n_pick_top", {"label": "red block"}
                )
            return _text_response("Picked up the red block on arm-a.")

        class FakeAioClient:
            models = SimpleNamespace(generate_content=fake_generate_content)

            async def __aenter__(self) -> "FakeAioClient":
                return self

            async def __aexit__(self, *_: object) -> None:
                return None

        async def fake_go_high(
            ctx: ArmContext, keep_turn: bool = True
        ) -> SkillResult | None:
            # The fake station has no kinematics or lease; record the move instead.
            motion_calls.append(f"{ctx.arm}:go_high")
            return None

        with (
            patch(
                "google.genai.Client",
                return_value=SimpleNamespace(aio=FakeAioClient()),
            ),
            patch("point_and_pick.gui_runtime.go_high", fake_go_high),
        ):
            res = self.ctrl_b.submit_request(
                "Pick up the red block", start_observe=True
            )
            self.assertTrue(res["ok"])
            assert self.ctrl_b._job is not None
            await asyncio.wait_for(self.ctrl_b._job, timeout=5.0)

        # Only arm-a moved (observe pose, then pick); arm-b did NOT move at all,
        # not even the pre-turn go_high.
        self.assertEqual(motion_calls, ["so101_a:go_high", "so101_a:pick:red block"])
        self.assertFalse(any("so101_b" in c for c in motion_calls))
        self.assertTrue(
            any("Delegated to arm-a" in entry.text for entry in self.ctrl_b._logs)
        )

    async def test_local_stop_vs_stop_all_and_halted_peer_rejection(self) -> None:
        motion_calls: list[str] = []
        _wire_fake_connected_controller(
            self.ctrl_a,
            arm_name="so101_a",
            raw_wrist_jpeg=b"a",
            annotated_wrist_jpeg=b"a",
            motion_calls=motion_calls,
        )
        _wire_fake_connected_controller(
            self.ctrl_b,
            arm_name="so101_b",
            raw_wrist_jpeg=b"b",
            annotated_wrist_jpeg=b"b",
            motion_calls=motion_calls,
        )

        # Local STOP on GUI B only stops arm-b
        status, _ = await self._http(self.srv_b.port, "POST", "/api/stop", {})
        self.assertEqual(status, 200)
        self.assertTrue(self.ctrl_b.halted)
        self.assertFalse(self.ctrl_a.halted)
        self.assertEqual(motion_calls, ["so101_b:stop"])

        # Clear B halt, then trigger Stop All from GUI B -> stops both B and A
        await self._http(
            self.srv_b.port, "POST", "/api/action", {"action": "clear_halt"}
        )
        self.assertFalse(self.ctrl_b.halted)
        status, body = await self._http(
            self.srv_b.port, "POST", "/api/peers/stop_all", {}
        )
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ok"])
        self.assertTrue(self.ctrl_b.halted)
        self.assertTrue(self.ctrl_a.halted)

        # Delegating a command to halted arm-a rejects cleanly with 409
        status, err_body = await self._http(
            self.srv_a.port,
            "POST",
            "/api/peer/command",
            {"from_peer": "arm-b", "request": "Pick up the red block"},
            headers={"Authorization": "Bearer secret-token"},
        )
        self.assertEqual(status, 409)
        self.assertIn("halted", json.loads(err_body)["error"])


class _CaptureWriter:
    def __init__(self) -> None:
        self.data = b""

    def write(self, chunk: bytes) -> None:
        self.data += chunk

    async def drain(self) -> None:
        return None

    @property
    def status(self) -> int:
        return int(self.data.split(b" ", 2)[1])


class SetupPairingTests(unittest.IsolatedAsyncioTestCase):
    """The Setup tab: one-paste pairing, diagnosis, rename, and remote lockout."""

    async def asyncSetUp(self) -> None:
        self.ctrl_a = GuiController(
            station_url="http://127.0.0.1:9", robot_name="arm-a", peer_token="tok-a"
        )
        self.ctrl_b = GuiController(
            station_url="http://127.0.0.1:9", robot_name="arm-b"
        )
        self.ctrl_b.set_peer_token(None)  # ignore any POINT_AND_PICK_PEER_TOKEN
        self.srv_a = GuiServer(self.ctrl_a, host="127.0.0.1", port=0)
        self.srv_b = GuiServer(self.ctrl_b, host="127.0.0.1", port=0)
        await self.srv_a.start()
        await self.srv_b.start()

    async def asyncTearDown(self) -> None:
        await self.srv_a.close()
        await self.srv_b.close()
        await self.ctrl_a.shutdown()
        await self.ctrl_b.shutdown()

    def test_pairing_code_round_trip(self) -> None:
        code = make_pairing_code("192.168.1.10", 8795, "abc123")
        self.assertEqual(code, "http://192.168.1.10:8795?token=abc123")
        self.assertEqual(
            parse_pairing_code(code), ("http://192.168.1.10:8795", "abc123")
        )
        self.assertEqual(
            parse_pairing_code("192.168.1.10:8795"), ("http://192.168.1.10:8795", None)
        )

    async def test_one_paste_pairs_both_directions(self) -> None:
        code = make_pairing_code("127.0.0.1", self.srv_a.port, "tok-a")
        result = await self.srv_b.run_setup_action({"action": "pair", "code": code})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["peer"], "arm-a")
        # B adopted A's token, and each robot now lists the other.
        self.assertEqual(self.ctrl_b.peer_token, "tok-a")
        self.assertEqual(self.ctrl_b.peers.peer_names(), ["arm-a"])
        self.assertEqual(self.ctrl_a.peers.peer_names(), ["arm-b"])
        # Same machine: no need to open the network.
        self.assertEqual(self.srv_b.network_mode, "local")

    async def test_pair_with_own_name_is_refused(self) -> None:
        self.ctrl_b.robot_name = "arm-a"
        code = make_pairing_code("127.0.0.1", self.srv_a.port, "tok-a")
        result = await self.srv_b.run_setup_action({"action": "pair", "code": code})
        self.assertFalse(result["ok"])
        self.assertIn("Both robots are named", str(result["error"]))

    async def test_diagnosis_explains_failures(self) -> None:
        wrong = make_pairing_code("127.0.0.1", self.srv_a.port, "nope")
        res = await self.srv_b.run_setup_action({"action": "test_peer", "code": wrong})
        self.assertEqual(res["code"], "token")

        await self.srv_a.close()  # nothing listening there any more
        closed = make_pairing_code("127.0.0.1", self.srv_a.port, "tok-a")
        res = await self.srv_b.run_setup_action({"action": "test_peer", "code": closed})
        self.assertEqual(res["code"], "refused")

    async def test_rename_only_while_disconnected(self) -> None:
        self.assertTrue(self.ctrl_b.set_robot_name("left arm")["ok"])
        self.assertEqual(self.ctrl_b.robot_name, "left-arm")
        self.ctrl_b.phase = "connected"
        self.assertFalse(self.ctrl_b.set_robot_name("other")["ok"])
        self.assertEqual(self.ctrl_b.robot_name, "left-arm")

    async def test_remote_clients_only_reach_peer_api(self) -> None:
        def request(path: str, method: str = "GET") -> HttpRequest:
            return HttpRequest(method, path, {"authorization": "Bearer tok-a"}, b"")

        for path, method in (
            ("/api/poll", "GET"),
            ("/api/request", "POST"),
            ("/", "GET"),
        ):
            writer = _CaptureWriter()
            await self.srv_a._dispatch(
                request(path, method), cast(Any, writer), local=False
            )
            self.assertEqual(writer.status, 403, path)

        writer = _CaptureWriter()
        await self.srv_a._dispatch(
            request("/api/peer/info"), cast(Any, writer), local=False
        )
        self.assertEqual(writer.status, 200)

        self.srv_a.allow_remote_ui = True
        writer = _CaptureWriter()
        await self.srv_a._dispatch(request("/api/poll"), cast(Any, writer), local=False)
        self.assertEqual(writer.status, 200)


if __name__ == "__main__":
    unittest.main()
