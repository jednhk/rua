"""nhien Point & Pick harness adapter (in-process SkillRouter or remote gui.py bridge)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import aiohttp

from hebbian_rua import RobotTools
from hebbian_rua.client.contract.station_api import ArmMode

if TYPE_CHECKING:
    from .arms import ArmRegistry, ManagedArm
    from .astra_runner import ArmRunState
    from .config import AssistantConfig

REPO_ROOT = Path(__file__).resolve().parents[4]
POINT_AND_PICK_DIR = REPO_ROOT / "examples" / "applications" / "point-and-pick"
CALIBRATION_DIR = POINT_AND_PICK_DIR / "calibration"


def _ensure_point_and_pick_on_path() -> None:
    path_str = str(POINT_AND_PICK_DIR)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def has_point_and_pick_calibration(calibration_path: str | None = None) -> tuple[bool, str]:
    """Check whether a usable wrist calibration exists for in-process Point & Pick."""
    if calibration_path:
        p = Path(calibration_path).expanduser()
        return p.is_file(), str(p)
    for candidate in (
        CALIBRATION_DIR / "real_config.json",
        CALIBRATION_DIR / "wrist_camera.json",
    ):
        if candidate.is_file():
            return True, str(candidate)
    return False, str(CALIBRATION_DIR / "real_config.json")


def _load_calibration_and_profile(
    calibration_path: str | None,
) -> tuple[Any, bool, float]:
    """Load WristCameraCalibration plus (jaws_flipped, gripper_range_rad)."""
    _ensure_point_and_pick_on_path()
    from point_and_pick.arm_config import (  # type: ignore[import-not-found]
        REAL_GRIPPER_RANGE_RAD,
        ArmProfileConfig,
    )
    from point_and_pick.wrist_camera import (  # type: ignore[import-not-found]
        WristCameraCalibration,
    )

    if calibration_path:
        target = Path(calibration_path).expanduser()
        if not target.is_file():
            raise FileNotFoundError(
                f"Point & Pick calibration file not found: {target}. "
                "Provide a valid calibration_path or switch this arm to raw_rua."
            )
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "wrist_calibration" in raw:
            profile = ArmProfileConfig.from_dict(raw, path=target)
            return (
                profile.wrist_camera_calibration(),
                profile.jaws_flipped,
                profile.gripper_range_rad,
            )
        return WristCameraCalibration.load(target), True, REAL_GRIPPER_RANGE_RAD

    profile = ArmProfileConfig.load_or_build("real", calibration_dir=CALIBRATION_DIR, persist=False)
    if not profile.wrist_calibration:
        raise FileNotFoundError(
            "Point & Pick harness needs wrist-camera calibration at "
            f"{CALIBRATION_DIR / 'real_config.json'} or {CALIBRATION_DIR / 'wrist_camera.json'}. "
            "Copy the calibrated file for this arm, run calibrate_wrist_camera.py, "
            "configure point_and_pick_url if gui.py is running elsewhere, "
            "or switch this arm to the raw_rua harness."
        )
    return (
        profile.wrist_camera_calibration(),
        profile.jaws_flipped,
        profile.gripper_range_rad,
    )


async def stop_remote_point_and_pick(url: str) -> dict[str, Any]:
    """Send an emergency stop to a remote Point & Pick gui.py server."""
    base = url.rstrip("/")
    async with (
        aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8)) as session,
        session.post(f"{base}/api/stop", json={}) as resp,
    ):
        try:
            return dict(await resp.json())
        except Exception:
            return {"ok": resp.status < 400, "status": resp.status}


async def _run_via_remote_gui(
    url: str,
    state: ArmRunState,
    emit: Callable[[str, dict[str, Any] | None], None],
) -> tuple[str, str]:
    """Submit a task to a running examples/applications/point-and-pick/gui.py server."""
    base = url.rstrip("/")
    emit(f"Forwarding task to Point & Pick GUI at {base}...", None)
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        last_log_id = 0
        with contextlib.suppress(Exception):
            async with session.get(f"{base}/api/state") as init_resp:
                if init_resp.status == 200:
                    init_data = await init_resp.json()
                    logs = init_data.get("logs") or []
                    if logs:
                        last_log_id = int(logs[-1].get("id") or 0)

        async with session.post(
            f"{base}/api/request",
            json={
                "text": state.instruction,
                "target": "wrist",
                "start_observe": True,
            },
        ) as req_resp:
            req_body = await req_resp.json()
            if req_resp.status >= 400 or not req_body.get("ok"):
                raise RuntimeError(
                    req_body.get("error") or f"Point & Pick GUI rejected request (HTTP {req_resp.status})"
                )

        # Wait for the remote job to finish while streaming logs into our UI
        seen_busy = False
        last_agent_line = ""
        for poll_idx in range(600):
            await asyncio.sleep(0.5)
            async with session.get(f"{base}/api/poll?after={last_log_id}") as poll_resp:
                if poll_resp.status != 200:
                    continue
                payload = await poll_resp.json()
            for entry in payload.get("logs") or []:
                entry_id = int(entry.get("id") or 0)
                if entry_id > last_log_id:
                    last_log_id = entry_id
                kind = str(entry.get("kind") or "agent")
                text = str(entry.get("text") or "").strip()
                if text:
                    state.turn += 1
                    emit(f"[p&p/{kind}] {text}", {"tool_name": f"p&p:{kind}", "text": text})
                    if kind in ("agent", "error"):
                        last_agent_line = text

            remote_state = payload.get("state") or {}
            busy = bool(remote_state.get("busy"))
            if busy:
                seen_busy = True
            if (seen_busy and not busy) or (not busy and poll_idx >= 3):
                if remote_state.get("halted"):
                    return "stopped", last_agent_line or "Point & Pick halted."
                return "completed", last_agent_line or "Point & Pick task completed."

        return "stopped", "Timed out waiting for Point & Pick GUI job."


async def run_point_and_pick_task(
    registry: ArmRegistry,
    managed: ManagedArm,
    state: ArmRunState,
    config: AssistantConfig,
    emit: Callable[[str, dict[str, Any] | None], None],
) -> tuple[str, str]:
    """Execute one task using nhien's Point & Pick skill harness."""
    if managed.config.point_and_pick_url:
        return await _run_via_remote_gui(managed.config.point_and_pick_url, state, emit)

    _ensure_point_and_pick_on_path()
    from point_and_pick.object_finder import ObjectFinder  # type: ignore[import-not-found]
    from point_and_pick.shared_context import (  # type: ignore[import-not-found]
        SharedContext,
        context_file_for,
    )
    from point_and_pick.skills.agent_loop import (  # type: ignore[import-not-found]
        INSTRUCTIONS,
        AgentLoop,
    )
    from point_and_pick.skills.arm import ArmContext  # type: ignore[import-not-found]
    from point_and_pick.skills.demo_actions import (  # type: ignore[import-not-found]
        GiveToHand,
        PointAtItem,
        WaveHi,
    )
    from point_and_pick.skills.drop import (  # type: ignore[import-not-found]
        TrackNDropSide,
        TrackNDropTop,
    )
    from point_and_pick.skills.grasp import (  # type: ignore[import-not-found]
        TrackNPickSide,
        TrackNPickTop,
    )
    from point_and_pick.skills.handover import (  # type: ignore[import-not-found]
        PlaceOnHand,
        TakeFromHand,
    )
    from point_and_pick.skills.motion import LocateSkill  # type: ignore[import-not-found]
    from point_and_pick.skills.router import (  # type: ignore[import-not-found]
        DEFAULT_ROBOT_TOOLS,
        SkillRouter,
    )
    from point_and_pick.skills.sequence import (  # type: ignore[import-not-found]
        PickAndDrop,
        execute_direct_intent,
        parse_direct_intent,
    )
    from point_and_pick.skills.survey import (  # type: ignore[import-not-found]
        ContextRead,
        FindItem,
        GoObserve,
        ObserveWorkspace,
    )
    from point_and_pick.workspace import go_high  # type: ignore[import-not-found]

    calibration, jaws_flipped, gripper_range_rad = _load_calibration_and_profile(
        managed.config.calibration_path
    )

    arm_name = await registry.resolve_arm_name(managed)
    cameras = await registry.list_cameras(managed)
    wrist_camera = managed.config.wrist_camera or (
        "wrist" if "wrist" in cameras else (cameras[0] if cameras else "wrist")
    )
    if cameras and wrist_camera not in cameras:
        wrist_camera = cameras[0]

    arm = managed.station.arm(arm_name)
    current_state = await arm.state()
    if current_state.mode != ArmMode.holding:
        emit(f"Enabling arm '{state.arm_id}' (currently {current_state.mode})...", None)
        enabled = await arm.enable()
        if not enabled.completed:
            raise RuntimeError(f"Could not enable arm '{state.arm_id}': {enabled}")

    async with managed.station.holding_lease(
        f"point-and-pick: {state.instruction[:80]}",
        required_cameras=[wrist_camera] if wrist_camera in cameras else [],
    ) as lease:
        finder = ObjectFinder("gemini", None)
        ctx = ArmContext(
            managed.station,
            lease,
            arm_name,
            wrist_camera,
            calibration,
            finder,
        )
        ctx.jaws_flipped = jaws_flipped
        ctx.gripper_range_rad = gripper_range_rad
        ctx.phone_search_locked = True
        ctx.shared = SharedContext.load(
            context_file_for("sim" if wrist_camera.startswith("sim_") else "real")
        )

        def _log(msg: str) -> None:
            state.turn += 1
            emit(msg, {"tool_name": "point_and_pick", "text": msg})

        ctx.motion_log = _log

        skills = [
            GoObserve(ctx),
            FindItem(ctx),
            ObserveWorkspace(ctx),
            LocateSkill(ctx),
            TrackNPickTop(ctx),
            TrackNPickSide(ctx),
            TrackNDropTop(ctx),
            TrackNDropSide(ctx),
            PickAndDrop(ctx),
            PointAtItem(ctx),
            WaveHi(ctx),
            GiveToHand(ctx),
            PlaceOnHand(ctx),
            TakeFromHand(ctx),
            ContextRead(ctx.shared),
        ]
        robot_tools = RobotTools(managed.station, lease, arm_name, [wrist_camera])
        robot_context = await robot_tools.context()
        router = SkillRouter(
            skills,
            robot=robot_tools,
            robot_tools=DEFAULT_ROBOT_TOOLS,
            log=_log,
        )

        direct = parse_direct_intent(state.instruction)
        if direct is not None:
            emit(f"Direct Point & Pick skill intent detected: {direct}", None)
            reply, res = await execute_direct_intent(ctx, router, direct)
            if res.halt:
                return "stopped", reply
            return ("error" if res.is_error else "completed"), reply

        async with router.motion_lock():
            moved = await go_high(ctx, keep_turn=True)
        if moved is not None:
            emit(f"Note: could not move to observe pose first ({moved.text})", None)

        chosen_model = (
            managed.config.point_and_pick_model
            or config.point_and_pick_model
            or "gemini-4-carbon"
        )
        agent = AgentLoop(
            router,
            model=chosen_model,
            instructions=(
                INSTRUCTIONS
                + "\nOnly the wrist camera is active. Never ask for a phone/scene camera.\n"
                + "Robot context: "
                + json.dumps(robot_context)
            ),
            log=_log,
        )
        from point_and_pick.skills.events import AgentEvent  # type: ignore[import-not-found]

        reply = await agent.handle(
            AgentEvent("task", {"type": "task", "request": state.instruction})
        )
        if reply.startswith("Stopped: a call halted"):
            return "stopped", reply
        return "completed", reply
