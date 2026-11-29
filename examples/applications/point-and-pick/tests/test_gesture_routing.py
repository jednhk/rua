"""Gesture routing in the GUI: scene agent first, then the wrist side decides
from whether the arm holds something (user design)."""

import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest  # ty: ignore[import-not-found] - the test runner, installed with `--with pytest`
from point_and_pick import gui_runtime
from point_and_pick.gesture_watch import GestureEvent, GestureKind
from point_and_pick.hand_detector import Hand
from point_and_pick.pointing import draw_index_ray, pointing_ray_2d
from point_and_pick.skills.events import AgentEvent
from point_and_pick.skills.handover import GestureSession


def _controller(
    opening: float, *, scene: bool = True
) -> tuple[gui_runtime.GuiController, list[str]]:
    calls: list[str] = []
    controller = gui_runtime.GuiController.__new__(gui_runtime.GuiController)
    gui = cast(Any, controller)  # fakes stand in for the typed attributes
    gui.ctx = object()
    gui.arm = "arm"
    gui.halted = False
    gui.profile = SimpleNamespace(scene_camera="sim_scene")
    gui._jpegs = {}
    gui._gesture_session = GestureSession()
    gui._scene_prompts = []
    gui.shared = SimpleNamespace(
        items=[SimpleNamespace(label="red pen", table_mm=[250, 40])]
    )

    async def state() -> object:
        return SimpleNamespace(gripper_opening=opening)

    gui.station = SimpleNamespace(arm=lambda _name: SimpleNamespace(state=state))
    gui.wrist_router = SimpleNamespace(
        motion_lock=contextlib.asynccontextmanager(_nothing)
    )
    gui.log = lambda kind, text: None

    async def powered() -> None:
        return None

    gui._ensure_powered = powered

    async def handover(kind: str) -> None:
        calls.append(kind)

    async def pointed(label: str) -> None:
        calls.append(f"pick {label}")

    async def wrist(event: object, *, start_observe: bool) -> None:
        calls.append("wrist agent")

    gui._run_direct_handover = handover
    gui._run_pointed_pick = pointed
    gui._run_wrist_event = wrist

    async def scene_handle(event: object) -> str:
        calls.append("scene agent")
        gui._gesture_session.observed = True
        gui._scene_prompts.append("they want the pen")
        return "ok"

    gui.scene_agent = SimpleNamespace(handle=scene_handle) if scene else None
    return controller, calls


async def _nothing():  # noqa: ANN202
    yield


@pytest.mark.parametrize(
    ("kind", "opening", "expected"),
    [
        ("open_hand", 0.035, "place"),  # a thin pen still counts as held
        ("cupped_hand", 0.035, "place"),
        ("cupped_hand", 0.005, "take"),
        ("open_hand", 0.005, "wrist agent"),
        ("pointing", 0.005, "pick red pen"),
        ("pointing", 0.035, "wrist agent"),
    ],
)
def test_routing(
    monkeypatch: pytest.MonkeyPatch, kind: str, opening: float, expected: str
) -> None:
    observed: list[bool] = []

    async def go_high(ctx: object, keep_turn: bool = True) -> None:
        observed.append(True)

    monkeypatch.setattr(gui_runtime, "go_high", go_high)
    gui, calls = _controller(opening)
    point = np.array([0.25, 0.04, 0.0]) if kind == "pointing" else None
    event = GestureEvent(cast(GestureKind, kind), "cam", 0.0, pointed_table_m=point)
    asyncio.run(gui._run_gesture(event))
    assert calls == ["scene agent", expected]
    assert observed == [True]  # back to the observe pose


def test_runs_without_a_scene_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    async def go_high(ctx: object, keep_turn: bool = True) -> None:
        return None

    monkeypatch.setattr(gui_runtime, "go_high", go_high)
    gui, calls = _controller(0.005, scene=False)
    asyncio.run(gui._run_gesture(GestureEvent("cupped_hand", "cam", 0.0)))
    assert calls == ["take"]


def test_pointing_ray_drawn_and_fed_to_scene_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def go_high(ctx: object, keep_turn: bool = True) -> None:
        return None

    monkeypatch.setattr(gui_runtime, "go_high", go_high)

    landmarks_px = np.zeros((21, 2), dtype=np.float64)
    # Index finger pointing horizontally to the right from (100, 180) -> (200, 180).
    landmarks_px[5] = [100.0, 180.0]
    landmarks_px[6] = [135.0, 180.0]
    landmarks_px[7] = [170.0, 180.0]
    landmarks_px[8] = [200.0, 180.0]
    hand = Hand(
        landmarks_px=landmarks_px,
        world_landmarks_m=np.zeros((21, 3), dtype=np.float64),
        handedness="Right",
        score=0.98,
    )

    ray_2d = pointing_ray_2d(hand)
    assert ray_2d is not None
    tip, direction = ray_2d
    assert np.allclose(tip, [200.0, 180.0])
    assert np.allclose(direction, [1.0, 0.0], atol=1e-3)

    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    annotated = draw_index_ray(blank, hand, locked=True, progress=1.0)
    # Pixels ahead of the fingertip along y=180 have the bright ray drawn on them,
    # while the raw image remains untouched.
    assert int(blank[180, 420].sum()) == 0
    assert int(annotated[180, 420].sum()) > 200

    gui, calls = _controller(0.005, scene=True)
    received_images: dict[str, bytes] = {}

    async def capture_scene_event(event: AgentEvent) -> str:
        calls.append("scene agent")
        received_images.update(event.images)
        gui._gesture_session.observed = True
        gui._scene_prompts.append("they pointed along the ray at the blue cylinder")
        return "ok"

    cast(Any, gui).scene_agent = SimpleNamespace(handle=capture_scene_event)
    ray_jpeg = b"\xff\xd8\xffray-annotated-scene\xff\xd9"
    ev = GestureEvent(
        "pointing",
        "phone_scene",
        1.0,
        pointed_table_m=None,
        annotated_jpeg=ray_jpeg,
    )
    asyncio.run(gui._run_gesture(ev))
    assert received_images.get("scene") == ray_jpeg
    assert calls == ["scene agent", "wrist agent"]
