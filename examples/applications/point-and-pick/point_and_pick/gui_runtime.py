"""Runtime controller for the unified Point and Pick GUI (simulator and real arm).

Automatically detects whether the connected RUA station is running the MuJoCo
simulator (`sim_wrist`) or a physical SO-101 (`wrist`), applies the matching
calibrations and runtime gripper geometry, streams annotated camera frames and
telemetry, and drives both the wrist and optional scene agents safely.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import signal
import socket
import time
from collections import deque
from collections.abc import Callable, Coroutine, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from hebbian_rua import RobotTools, StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_client import Lease
from point_and_pick import grasp_pose
from point_and_pick.arm_config import (
    ArmProfileConfig,
    config_path_for,
)
from point_and_pick.arm_power import power_on
from point_and_pick.camera_intrinsics import fit_to_size
from point_and_pick.object_finder import (
    DEFAULT_MODELS,
    FinderAnswer,
    ObjectFinder,
    Provider,
    encode_jpeg,
)
from point_and_pick.object_tracker import DEFAULT_MODEL as TRACKER_MODEL
from point_and_pick.peer_link import PeerRegistry, PeerSnapshot
from point_and_pick.scene_camera import SceneSource
from point_and_pick.shared_context import SharedContext, context_file_for
from point_and_pick.skills.agent_loop import (
    DEFAULT_MODEL,
    DEFAULT_THINKING_LEVEL,
    INSTRUCTIONS,
    AgentLoop,
    ThinkingChoice,
)
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.base import Skill, SkillResult
from point_and_pick.skills.drop import TrackNDropSide, TrackNDropTop
from point_and_pick.skills.events import AgentEvent
from point_and_pick.skills.grasp import TrackNPickSide, TrackNPickTop
from point_and_pick.skills.look import LookAt
from point_and_pick.skills.motion import LocateSkill
from point_and_pick.skills.peer import PeerCommand, PeerInspect
from point_and_pick.skills.router import DEFAULT_ROBOT_TOOLS, SkillRouter
from point_and_pick.skills.survey import (
    ContextRead,
    FindItem,
    GoObserve,
    ObserveWorkspace,
    RequestLook,
    SceneObserve,
)
from point_and_pick.station_frames import decode_jpeg
from point_and_pick.workspace import Survey, go_high, go_observe, sweep
from point_and_pick.wrist_tracker import MIN_CONFIDENCE, WristTracker

APP_DIR = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = APP_DIR / "calibration"
DEFAULT_WRIST_DEVICE = (
    "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0"
)
DEFAULT_STATION_URL = "http://127.0.0.1:8792"
REAL_GRIPPER_RANGE_RAD = 1.905
SIM_GRIPPER_RANGE_RAD = 1.5
LOCATED_OVERLAY_S = 15.0
MAX_LOG_ENTRIES = 400
FRAME_POLL_S = 0.02
TELEMETRY_POLL_S = 0.35
PEER_POLL_S = 1.0

ModeKind = Literal["sim", "real"]
LogKind = Literal[
    "system", "user", "agent", "scene", "peer", "vision", "motion", "error", "stop"
]

WRIST_AGENT_EXTRA = """\
You are the wrist agent: the only one that moves the arm. The observe pose is
the arm high with the wrist camera tilted down at the table; "look at angle X"
means go_observe(X): the observe pose with only the base turned to X degrees
(+ = the robot's left). context_read lists what was seen, by angle.
A look_request event comes from the scene agent: it names an angle and what to
look for there; go there with go_observe and say what you see (use locate or
find_item for a named item). You decide; decline if it is unsafe or unclear.
"""

MULTI_ROBOT_INSTRUCTIONS = """\
Multi-robot coordination:
- Your robot name is {robot_name!r}. Connected peers: {peer_names}.
- Each user prompt attaches live wrist camera images (and any calibrated scene
  camera images) plus workspace context for both yourself (`self_{robot_name}_*`)
  and reachable peers (`peer_<name>_*`).
- The two arms may operate on the same table or on separate tables, and each has
  its own base frame and `angle_deg` (never pass one robot's angle to another).
- Ownership & safety: before calling ANY local motion tool (`track_n_pick_*`,
  `track_n_drop_*`, `go_observe`, `observe_workspace`, `find_item`, `move_arms`,
  `action_sequence`, `set_arm_gripper`), inspect all attached camera images and
  contexts:
  - If the target object or requested action belongs to a peer (e.g. visible in
    `peer_<name>_wrist` / `peer_<name>_scene` and NOT in yours), do NOT move your
    own arm. Delegate immediately using `peer_command(peer_name=..., request=...)`.
  - If the target is clearly in your own view/workspace, carry it out yourself
    and do not command the peer.
  - If the target is not visible in any attached view or context yet, inspect
    or survey first (or ask a peer via `peer_command` to survey/look without
    picking yet), then let only the arm that finds it carry out the action.
  - Use `peer_inspect` anytime you want refreshed views from both robots.
  - {robot_name!r} is YOU, not a peer: never pass it to `peer_command` or
    `peer_inspect`. Only these names are peers: {peer_names}.
"""

DELEGATED_WORKER_EXTRA = """\
This task was delegated to you from a peer robot after comparing views. Carry
out the request on this robot's arm (or report clearly if unsafe or not found).
You cannot delegate back to another peer during a delegated request.
"""

SCENE_AGENT_INSTRUCTIONS = """\
You are the scene agent for a small robot arm. You see the table through a
fixed scene camera and never move the arm yourself. Tools:
- scene_observe: list what the scene camera sees now, each at the base angle
  (degrees, + = the robot's left) that would bring it into the wrist camera's
  view; it also stores them in the shared context. Each call costs a vision
  call: use it when asked, or when the context is old or lacks what's needed.
- context_read: the shared context, by angle, from both cameras.
- request_look(angle_deg, reason): ask the wrist agent to go to the observe pose
  turned to that angle and look. It decides and moves.
Answer in one or two short sentences, naming items and their angles.
"""


@dataclass(frozen=True)
class ModeProfile:
    """Resolved camera, calibration, and gripper settings for sim or real."""

    mode: ModeKind
    wrist_camera: str
    scene_camera: str | None
    extra_cameras: tuple[str, ...]
    config: ArmProfileConfig
    scene_calibrated: bool
    jaws_flipped: bool
    gripper_range_rad: float
    phone_search_locked: bool

    @property
    def config_path(self) -> Path:
        if self.config is None:
            return config_path_for(self.mode)
        return self.config.path or config_path_for(self.mode)


@dataclass(frozen=True)
class HardwareProbe:
    """Quick local check for whether a registered physical SO-101 is attached."""

    arm_serial: str | None
    wrist_camera_present: bool
    wrist_calibration_present: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "arm_serial": self.arm_serial,
            "wrist_camera_present": self.wrist_camera_present,
            "wrist_calibration_present": self.wrist_calibration_present,
            "real_ready": (
                self.arm_serial is not None
                and self.wrist_camera_present
                and self.wrist_calibration_present
            ),
        }


@dataclass(frozen=True)
class LogEntry:
    id: int
    time: str
    kind: LogKind
    text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "time": self.time,
            "kind": self.kind,
            "text": self.text,
        }


@dataclass
class CameraMetrics:
    fps: float = 0.0
    age_ms: float | None = None
    width: int = 0
    height: int = 0
    error: str | None = None
    timestamps: deque[tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=40)
    )

    def to_dict(self) -> dict[str, object]:
        return {
            "fps": round(self.fps, 1),
            "age_ms": None if self.age_ms is None else round(self.age_ms),
            "width": self.width,
            "height": self.height,
            "error": self.error,
        }


def detect_mode_from_cameras(camera_names: list[str]) -> ModeKind:
    """Infer whether a station runs the simulator or a physical arm."""
    if "sim_wrist" in camera_names:
        return "sim"
    if "wrist" in camera_names:
        return "real"
    raise RuntimeError(
        f"Station exposes neither 'sim_wrist' nor 'wrist' cameras (found: {camera_names})."
    )


def resolve_profile(
    camera_names: list[str],
    *,
    calibration_dir: Path = CALIBRATION_DIR,
    env: dict[str, str] | None = None,
) -> ModeProfile:
    """Load the single-file sim or real config matching the station's cameras."""
    environ = os.environ if env is None else env
    mode = detect_mode_from_cameras(camera_names)
    config = ArmProfileConfig.load_or_build(
        mode, calibration_dir=calibration_dir, env=environ, persist=False
    )
    wrist_cam = "sim_wrist" if mode == "sim" else "wrist"
    preferred_scene = config.scene_camera or (
        "sim_scene" if mode == "sim" else "phone_scene"
    )
    scene_cam = preferred_scene if preferred_scene in camera_names else None
    extra = tuple(c for c in config.extra_cameras if c in camera_names)
    jaws_flipped = config.jaws_flipped
    gripper_range = config.gripper_range_rad
    if mode == "real":
        if "POINT_AND_PICK_JAWS_FLIPPED" in environ:
            jaws_flipped = environ["POINT_AND_PICK_JAWS_FLIPPED"] == "1"
        if "POINT_AND_PICK_GRIPPER_RANGE_RAD" in environ:
            gripper_range = float(environ["POINT_AND_PICK_GRIPPER_RANGE_RAD"])
    scene_calibrated = (
        scene_cam is not None and config.scene_camera_calibration(scene_cam) is not None
    )
    phone_locked = True if scene_cam is None else config.phone_search_locked
    return ModeProfile(
        mode=mode,
        wrist_camera=wrist_cam,
        scene_camera=scene_cam,
        extra_cameras=extra,
        config=config,
        scene_calibrated=scene_calibrated,
        jaws_flipped=jaws_flipped,
        gripper_range_rad=gripper_range,
        phone_search_locked=phone_locked,
    )


def probe_real_hardware(
    *,
    calibration_dir: Path = CALIBRATION_DIR,
    env: dict[str, str] | None = None,
) -> HardwareProbe:
    """Check whether a registered SO-101 USB arm and wrist camera are present."""
    environ = os.environ if env is None else env
    config_home = Path(environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    setup_dir = Path(environ.get("SO101_SETUP_DIRECTORY", config_home / "so101-setup"))
    registry = Path(environ.get("RUA_ARM_REGISTRY", setup_dir / "arms"))
    wrist_device = Path(environ.get("WRIST_CAMERA", DEFAULT_WRIST_DEVICE))
    arm_serial = _find_connected_serial(registry)
    has_cal = (
        config_path_for("real", calibration_dir).exists()
        or (calibration_dir / "wrist_camera.json").exists()
    )
    return HardwareProbe(
        arm_serial=arm_serial,
        wrist_camera_present=wrist_device.exists(),
        wrist_calibration_present=has_cal,
    )


def _find_connected_serial(registry: Path) -> str | None:
    serial_by_id = Path("/dev/serial/by-id")
    if not serial_by_id.is_dir() or not registry.is_dir():
        return None
    registered = [entry.name for entry in registry.iterdir() if entry.is_dir()]
    for device in serial_by_id.iterdir():
        for serial in registered:
            if serial in device.name:
                return serial
    return None


class LoggingFinder(ObjectFinder):
    """ObjectFinder wrapper that emits concise vision events to the GUI log."""

    def __init__(
        self,
        provider: Provider,
        model: str | None,
        emit: Callable[[LogKind, str], None],
    ) -> None:
        super().__init__(provider, model)
        self._emit = emit

    async def find_named(
        self, image_bgr: NDArray[np.uint8], description: str
    ) -> FinderAnswer:
        self._emit("vision", f"Finding {description!r} in wrist view...")
        answer = await super().find_named(image_bgr, description)
        if answer.found is not None:
            self._emit(
                "vision",
                f"Found {answer.found.label!r} at {answer.found.box_px}",
            )
        else:
            self._emit("vision", f"Not found: {answer.reason}")
        return answer


class ManagedStation:
    """Starts and stops `sim/start_sim.sh` or `sop/start_station.sh` cleanly."""

    def __init__(self, emit: Callable[[LogKind, str], None]) -> None:
        self._emit = emit
        self.process: asyncio.subprocess.Process | None = None
        self.mode: ModeKind | None = None
        self._drain_task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def start(
        self,
        mode: ModeKind,
        *,
        headless: bool = False,
        phone: bool = False,
    ) -> None:
        await self.stop()
        env = os.environ.copy()
        if mode == "sim":
            cmd = [str(APP_DIR / "sim" / "start_sim.sh")]
            if headless:
                env["SIM_HEADLESS"] = "1"
            else:
                env.pop("SIM_HEADLESS", None)
        else:
            cmd = [str(APP_DIR / "sop" / "start_station.sh")]
            if phone:
                cmd.append("--phone")
        self._emit("system", f"Launching {mode} station: {' '.join(cmd)}")
        self.mode = mode
        self.process = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(APP_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        self._drain_task = asyncio.create_task(self._drain_output())

    async def _drain_output(self) -> None:
        proc = self.process
        if proc is None or proc.stdout is None:
            return
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self._emit("system", f"[station] {line}")

    async def stop(self) -> None:
        proc = self.process
        self.process = None
        self.mode = None
        if proc is not None and proc.returncode is None:
            self._emit("system", "Stopping GUI-managed station process...")
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=8.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    await proc.wait()
        if self._drain_task is not None:
            self._drain_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._drain_task
            self._drain_task = None


class GuiController:
    """Owns station lifecycle, live frames, telemetry, agents, and safety stop."""

    def __init__(
        self,
        *,
        station_url: str | None = None,
        agent_model: str = DEFAULT_MODEL,
        thinking_level: ThinkingChoice = DEFAULT_THINKING_LEVEL,
        provider: Provider = "gemini",
        vision_model: str | None = None,
        robot_name: str | None = None,
        peers: Sequence[str] = (),
        peer_token: str | None = None,
    ) -> None:
        load_environment()
        self.station_url = (
            station_url or os.environ.get("HEBBIAN_STATION_URL") or DEFAULT_STATION_URL
        )
        self.agent_model = agent_model
        self.thinking_level: ThinkingChoice = thinking_level
        self.provider: Provider = provider
        self.vision_model = vision_model
        default_host_name = socket.gethostname().split(".")[0] or "arm"
        raw_name = (
            robot_name
            or os.environ.get("POINT_AND_PICK_ROBOT_NAME")
            or default_host_name
        )
        self.robot_name: str = _sanitize_robot_name(raw_name)
        env_token = os.environ.get("POINT_AND_PICK_PEER_TOKEN")
        effective_token = peer_token if peer_token is not None else env_token
        self.peer_token: str | None = (
            effective_token.strip()
            if effective_token and effective_token.strip()
            else None
        )
        self.peers = PeerRegistry(default_token=self.peer_token)
        for spec in peers:
            if spec.strip():
                self.peers.add_peer(spec)

        self.managed = ManagedStation(self.log)
        self.shared = SharedContext()

        self.station: StationClient | None = None
        self._lease_cm: AbstractAsyncContextManager[Lease] | None = None
        self.arm: str | None = None
        self.profile: ModeProfile | None = None
        self.ctx: ArmContext | None = None
        self.wrist_router: SkillRouter | None = None
        self.wrist_agent: AgentLoop | None = None
        self.delegated_router: SkillRouter | None = None
        self.delegated_agent: AgentLoop | None = None
        self.scene_router: SkillRouter | None = None
        self.scene_agent: AgentLoop | None = None

        self.phase: str = "disconnected"
        self.halted: bool = False
        self.halt_reason: str | None = None
        self.busy_label: str | None = None
        self.telemetry: dict[str, object] = {}
        self.cameras: dict[str, CameraMetrics] = {}
        self._jpegs: dict[str, bytes] = {}
        self._raw_jpegs: dict[str, bytes] = {}
        self._scene_latest_bgr: NDArray[np.uint8] | None = None
        self._frame_events: dict[str, asyncio.Event] = {}
        self._stream_viewers: dict[str, int] = {}
        self._viewer_seen_at: dict[str, float] = {}

        self._logs: deque[LogEntry] = deque(maxlen=MAX_LOG_ENTRIES)
        self._log_seq = 0
        self.client_seen: bool = False
        self._subscribers: set[asyncio.Queue[dict[str, object]]] = set()
        self._bg_tasks: list[asyncio.Task[None]] = []
        self._peer_poll_task: asyncio.Task[None] | None = None
        self._job: asyncio.Task[None] | None = None
        self._connect_lock = asyncio.Lock()

    def log(self, kind: LogKind, text: str) -> None:
        self._log_seq += 1
        entry = LogEntry(
            id=self._log_seq,
            time=time.strftime("%H:%M:%S"),
            kind=kind,
            text=text,
        )
        self._logs.append(entry)
        self._broadcast({"type": "log", "entry": entry.to_dict()})

    def subscribe(self) -> asyncio.Queue[dict[str, object]]:
        q: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=128)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, object]]) -> None:
        self._subscribers.discard(q)

    def _broadcast(self, payload: dict[str, object]) -> None:
        for q in list(self._subscribers):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(payload)

    def _emit_state(self) -> None:
        self._broadcast({"type": "state", "state": self.snapshot()})

    def _shared_items_list(self) -> list[dict[str, object]]:
        return [
            {
                "label": item.label,
                "angle_deg": round(item.angle_deg, 1),
                "source": item.source,
                "age_s": round(max(0.0, time.time() - item.seen_unix_s)),
                "table_mm": item.table_mm,
            }
            for item in sorted(self.shared.items, key=lambda i: i.angle_deg)
        ]

    def peer_info(self) -> dict[str, object]:
        """Compact state and shared context exposed to peer GUIs via `/api/peer/info`."""
        profile = self.profile
        return {
            "ok": True,
            "robot_name": self.robot_name,
            "phase": self.phase,
            "mode": None if profile is None else profile.mode,
            "arm": self.arm,
            "busy": self._job is not None and not self._job.done(),
            "busy_label": self.busy_label,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "has_scene_camera": profile is not None
            and profile.scene_camera is not None,
            "telemetry": self.telemetry,
            "shared_context": self.shared.by_angle(),
            "shared_items": self._shared_items_list(),
        }

    def snapshot(self) -> dict[str, object]:
        profile = self.profile
        return {
            "robot_name": self.robot_name,
            "phase": self.phase,
            "station_url": self.station_url,
            "managed_mode": self.managed.mode if self.managed.running else None,
            "mode": None if profile is None else profile.mode,
            "arm": self.arm,
            "halted": self.halted,
            "halt_reason": self.halt_reason,
            "busy": self._job is not None and not self._job.done(),
            "busy_label": self.busy_label,
            "agent_model": self.agent_model,
            "thinking_level": self.thinking_level,
            "vision_provider": self.provider,
            "vision_model": self.vision_model or DEFAULT_MODELS[self.provider],
            "gemini_key_set": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            "hardware": probe_real_hardware().to_dict(),
            "profile": None
            if profile is None
            else {
                "mode": profile.mode,
                "config_file": str(profile.config_path.name),
                "wrist_camera": profile.wrist_camera,
                "scene_camera": profile.scene_camera,
                "extra_cameras": list(profile.extra_cameras),
                "scene_calibrated": profile.scene_calibrated,
                "scene_agent_available": self.scene_agent is not None,
                "jaws_flipped": grasp_pose.JAWS_FLIPPED,
                "gripper_range_rad": grasp_pose.OPEN_ANGLE_RAD,
                "phone_search_locked": (
                    self.ctx.phone_search_locked
                    if self.ctx is not None
                    else profile.phone_search_locked
                ),
            },
            "cameras": {name: m.to_dict() for name, m in self.cameras.items()},
            "telemetry": self.telemetry,
            "shared_context": self.shared.by_angle(),
            "shared_items": self._shared_items_list(),
            "peers": [snap.summary_dict() for snap in self.peers.snapshots().values()],
        }

    def recent_logs(self, after_id: int = 0) -> list[dict[str, object]]:
        self.client_seen = True
        return [entry.to_dict() for entry in self._logs if entry.id > after_id]

    def latest_jpeg(self, camera: str) -> bytes | None:
        self._viewer_seen_at[camera] = time.monotonic()
        return self._jpegs.get(camera)

    def latest_jpeg_by_role(self, role: str, *, raw: bool = True) -> bytes | None:
        """Return latest wrist or scene JPEG (unannotated raw by default for peers)."""
        profile = self.profile
        camera: str | None = None
        if profile is not None:
            if role == "wrist":
                camera = profile.wrist_camera
            elif role == "scene":
                camera = profile.scene_camera
        if camera is None and role in self._jpegs:
            camera = role
        if camera is None:
            return None
        if raw and camera in self._raw_jpegs:
            return self._raw_jpegs[camera]
        return self._jpegs.get(camera)

    async def peer_camera_jpeg(self, peer_name: str, role: str) -> bytes | None:
        """Proxy a peer's wrist or scene JPEG for the local browser UI."""
        if role not in ("wrist", "scene"):
            return None
        snap = self.peers.get_snapshot(peer_name)
        if snap is not None and (time.time() - snap.fetched_at) < 0.4:
            cached = snap.wrist_jpeg if role == "wrist" else snap.scene_jpeg
            # A fresh info-only poll carries no frame: fetch instead of 404ing.
            if cached is not None:
                return cached
        ep = self.peers.resolve_endpoint(peer_name)
        if ep is None:
            return None
        refreshed = await self.peers.refresh_endpoint(
            ep,
            include_wrist=(role == "wrist"),
            include_scene=(role == "scene"),
        )
        return refreshed.wrist_jpeg if role == "wrist" else refreshed.scene_jpeg

    def start_peer_polling(self) -> None:
        if self._peer_poll_task is not None and not self._peer_poll_task.done():
            return
        self._peer_poll_task = asyncio.create_task(self._peers_loop())

    async def _peers_loop(self) -> None:
        while True:
            try:
                if self.peers.has_peers():
                    await self.peers.refresh_all(
                        include_wrist=self.client_seen,
                        include_scene=self.client_seen,
                    )
                    self._emit_state()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.log("error", f"Peer poll error: {error}")
            await asyncio.sleep(PEER_POLL_S)

    def _has_viewer(self, camera: str) -> bool:
        if self._stream_viewers.get(camera, 0) > 0:
            return True
        last = self._viewer_seen_at.get(camera)
        return last is not None and (time.monotonic() - last) < 3.0

    def add_stream_viewer(self, camera: str) -> None:
        self._stream_viewers[camera] = self._stream_viewers.get(camera, 0) + 1

    def remove_stream_viewer(self, camera: str) -> None:
        count = self._stream_viewers.get(camera, 0)
        if count <= 1:
            self._stream_viewers.pop(camera, None)
        else:
            self._stream_viewers[camera] = count - 1

    async def wait_next_frame(self, camera: str, timeout: float = 1.0) -> bytes | None:
        event = self._frame_events.setdefault(camera, asyncio.Event())
        event.clear()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(event.wait(), timeout=timeout)
        return self._jpegs.get(camera)

    async def launch_and_connect(
        self,
        mode: ModeKind,
        *,
        headless: bool = False,
        phone: bool = False,
    ) -> None:
        async with self._connect_lock:
            await self._disconnect_unlocked(stop_managed=True)
            self.phase = f"launching_{mode}"
            self._emit_state()
            try:
                await self.managed.start(mode, headless=headless, phone=phone)
                expected_cam = "sim_wrist" if mode == "sim" else "wrist"
                await self._wait_for_station(expected_cam, timeout_s=180.0)
                await self._connect_unlocked()
            except Exception as error:
                self.log("error", f"Failed to start {mode}: {error}")
                await self.managed.stop()
                self.phase = "disconnected"
                self._emit_state()
                raise

    async def connect(
        self, station_url: str | None = None, *, quiet_on_error: bool = False
    ) -> None:
        async with self._connect_lock:
            if station_url:
                self.station_url = station_url
            await self._disconnect_unlocked(stop_managed=False)
            await self._connect_unlocked(quiet_on_error=quiet_on_error)

    async def disconnect(self, *, stop_managed: bool = True) -> None:
        async with self._connect_lock:
            await self._disconnect_unlocked(stop_managed=stop_managed)

    async def _wait_for_station(self, expected_cam: str, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.managed.running:
                raise RuntimeError("Station process exited before becoming ready.")
            try:
                async with StationClient(self.station_url) as probe:
                    cams = await probe.camera_names()
                    if expected_cam in cams:
                        return
            except Exception:
                pass
            await asyncio.sleep(0.5)
        raise TimeoutError(
            f"Timed out waiting for camera {expected_cam!r} on {self.station_url}."
        )

    async def _connect_unlocked(self, *, quiet_on_error: bool = False) -> None:
        self.phase = "connecting"
        self._emit_state()
        try:
            station = StationClient(self.station_url)
            await station.__aenter__()
            self.station = station
            cam_names = await station.camera_names()
            profile = resolve_profile(cam_names)
            calibration = profile.config.wrist_camera_calibration()
            grasp_pose.configure_gripper(
                jaws_flipped=profile.jaws_flipped,
                open_angle_rad=profile.gripper_range_rad,
            )
            arm = await station.resolve_arm_name(None)
            lease_cm = station.holding_lease(
                f"point and pick: gui ({profile.mode})",
                required_cameras=[profile.wrist_camera],
            )
            lease = await lease_cm.__aenter__()
            self._lease_cm = lease_cm
            self.arm = arm
            self.profile = profile
            self.halted = False
            self.halt_reason = None

            if profile.mode == "sim":
                await power_on(station, arm)

            finder = LoggingFinder(self.provider, self.vision_model, self.log)
            self.shared = SharedContext.load(
                context_file_for(profile.mode, self.robot_name)
            )
            ctx = ArmContext(
                station, lease, arm, profile.wrist_camera, calibration, finder
            )
            ctx.shared = self.shared
            ctx.phone_search_locked = profile.phone_search_locked
            ctx.motion_log = lambda msg: self.log("motion", msg)
            if TRACKER_MODEL.is_file():
                ctx.tracker = WristTracker(station, profile.wrist_camera)

            self._attach_scene_source(ctx, profile)
            self.ctx = ctx
            await self._build_agents(station, lease, arm, ctx, profile)
            self._start_background_loops(station, ctx, profile)
            self.start_peer_polling()

            self.phase = "connected"
            box_model = self.vision_model or DEFAULT_MODELS[self.provider]
            self.log(
                "system",
                f"Connected to {profile.mode.upper()} arm {arm!r} "
                f"(config={profile.config_path.name}, agent={self.agent_model} [{self.thinking_level}], "
                f"boxes={box_model}, wrist={profile.wrist_camera}, "
                f"scene={profile.scene_camera or 'none'}).",
            )
            if not os.environ.get("GEMINI_API_KEY", "").strip():
                self.log(
                    "system",
                    "Note: GEMINI_API_KEY is not set yet. Paste it in Settings or add it to .env before sending a prompt.",
                )
            self._emit_state()
        except Exception as error:
            if not quiet_on_error:
                self.log("error", f"Connection failed: {error}")
            await self._disconnect_unlocked(stop_managed=False)
            raise

    def _attach_scene_source(self, ctx: ArmContext, profile: ModeProfile) -> None:
        if profile.scene_camera is None:
            return
        scene_cam = profile.config.scene_camera_calibration(profile.scene_camera)
        if scene_cam is None:
            return

        def latest_scene() -> NDArray[np.uint8]:
            if self._scene_latest_bgr is None:
                raise RuntimeError(f"No frame received yet from {profile.scene_camera}")
            return self._scene_latest_bgr

        ctx.scene = SceneSource(scene_cam, latest_scene)

    async def _build_agents(
        self,
        station: StationClient,
        lease: Lease,
        arm: str,
        ctx: ArmContext,
        profile: ModeProfile,
    ) -> None:
        wrist_skills: list[Skill[Any]] = [
            GoObserve(ctx),
            FindItem(ctx),
            ObserveWorkspace(ctx),
            LocateSkill(ctx),
            TrackNPickTop(ctx),
            TrackNPickSide(ctx),
            TrackNDropTop(ctx),
            TrackNDropSide(ctx),
            ContextRead(self.shared),
        ]
        if ctx.scene is not None and not ctx.phone_search_locked:
            wrist_skills.append(LookAt(ctx))
        if self.peers.has_peers():
            wrist_skills.append(PeerInspect(self._skill_peer_inspect))
            wrist_skills.append(PeerCommand(self._skill_peer_command))
        robot_tools = RobotTools(station, lease, arm, [profile.wrist_camera])
        robot_context = await robot_tools.context()
        self.wrist_router = SkillRouter(
            wrist_skills,
            robot=robot_tools,
            robot_tools=DEFAULT_ROBOT_TOOLS,
            log=lambda msg: self.log("motion", msg),
        )
        self.delegated_router = self.wrist_router.without("peer_command")
        mode_note = (
            "\nOnly the wrist camera is active. Never ask for a phone/scene camera.\n"
            if ctx.scene is None or ctx.phone_search_locked
            else ""
        )
        peer_note = (
            "\n"
            + MULTI_ROBOT_INSTRUCTIONS.format(
                robot_name=self.robot_name,
                peer_names=", ".join(self.peers.peer_names()),
            )
            if self.peers.has_peers()
            else ""
        )
        context_note = "\nRobot context: " + json.dumps(robot_context)
        base_instructions = (
            INSTRUCTIONS + "\n" + WRIST_AGENT_EXTRA + mode_note + context_note
        )
        self.wrist_agent = AgentLoop(
            self.wrist_router,
            model=self.agent_model,
            thinking_level=self.thinking_level,
            instructions=base_instructions + peer_note,
            log=lambda msg: self.log("agent", msg),
        )
        self.delegated_agent = AgentLoop(
            self.delegated_router,
            model=self.agent_model,
            thinking_level=self.thinking_level,
            instructions=base_instructions + "\n" + DELEGATED_WORKER_EXTRA,
            log=lambda msg: self.log("peer", msg),
        )
        if ctx.scene is not None:
            self.scene_router = SkillRouter(
                [
                    SceneObserve(ctx, self.shared),
                    RequestLook(self._handle_scene_look_request),
                    ContextRead(self.shared),
                ],
                log=lambda msg: self.log("scene", msg),
            )
            self.scene_agent = AgentLoop(
                self.scene_router,
                model=self.agent_model,
                thinking_level=self.thinking_level,
                instructions=SCENE_AGENT_INSTRUCTIONS,
                log=lambda msg: self.log("scene", msg),
            )
        else:
            self.scene_router = None
            self.scene_agent = None

    def _handle_scene_look_request(self, angle_deg: float, reason: str) -> None:
        self.log("scene", f"Requested wrist look at {angle_deg:+.0f}° ({reason})")
        if self.halted or (self._job is not None and not self._job.done()):
            self.log("system", "Look request skipped because arm is busy or halted.")
            return
        event = AgentEvent(
            "look_request",
            {"from": "scene agent", "angle_deg": float(angle_deg), "reason": reason},
        )
        self._start_job(
            f"Scene look request ({angle_deg:+.0f}°)",
            self._run_wrist_event(event, start_observe=True),
        )

    def _start_background_loops(
        self, station: StationClient, ctx: ArmContext, profile: ModeProfile
    ) -> None:
        self.cameras = {}
        self._jpegs = {}
        self._raw_jpegs = {}
        self._scene_latest_bgr = None
        all_cams = [profile.wrist_camera]
        if profile.scene_camera is not None:
            all_cams.append(profile.scene_camera)
        all_cams.extend(profile.extra_cameras)
        for cam in all_cams:
            self.cameras[cam] = CameraMetrics()
            self._frame_events.setdefault(cam, asyncio.Event())
        # WHY: Station CameraProxy enforces MAX_IN_FLIGHT = 4 with non-waiting
        # try_acquire(). Running one sequential camera loop (which also feeds
        # WristTracker directly) uses at most 1 slot, leaving 3 slots free for
        # agent observations and skill posed-frame captures.
        self._bg_tasks.append(
            asyncio.create_task(self._cameras_loop(station, ctx, profile))
        )
        self._bg_tasks.append(asyncio.create_task(self._telemetry_loop(station)))

    async def _cameras_loop(
        self,
        station: StationClient,
        ctx: ArmContext,
        profile: ModeProfile,
    ) -> None:
        scene_size = _scene_calibration_size(ctx)
        tick = 0
        while True:
            await self._poll_one_camera(
                station, ctx, profile, profile.wrist_camera, scene_size
            )
            if profile.scene_camera is not None and tick % 4 == 0:
                await self._poll_one_camera(
                    station, ctx, profile, profile.scene_camera, scene_size
                )
            for extra in profile.extra_cameras:
                if self._has_viewer(extra) and tick % 4 == 0:
                    await self._poll_one_camera(
                        station, ctx, profile, extra, scene_size
                    )
            tick += 1
            await asyncio.sleep(0.045)

    async def _poll_one_camera(
        self,
        station: StationClient,
        ctx: ArmContext,
        profile: ModeProfile,
        camera: str,
        scene_size: tuple[int, int] | None,
    ) -> None:
        metrics = self.cameras[camera]
        event = self._frame_events[camera]
        is_wrist = camera == profile.wrist_camera
        is_scene = camera == profile.scene_camera
        try:
            snapshot = await station.camera_jpeg(camera)
            now = time.time()
            _update_camera_timing(metrics, snapshot.captured_at_unix_ns, now)
            image = decode_jpeg(snapshot.jpeg)
            raw_jpeg = snapshot.jpeg
            if is_wrist:
                lens = ctx.calibration.intrinsics
                resized = fit_to_size(image, lens.image_width, lens.image_height)
                if resized is not image:
                    image = resized
                    raw_jpeg = encode_jpeg(image)
                if ctx.tracker is not None:
                    captured = (
                        snapshot.captured_at_unix_ns / 1e9
                        if snapshot.captured_at_unix_ns is not None
                        else now
                    )
                    await ctx.tracker.feed(image, captured)
                shown = _annotate_wrist(image, ctx, now)
                jpeg = encode_jpeg(shown)
            elif is_scene and scene_size is not None:
                resized = fit_to_size(image, *scene_size)
                if resized is not image:
                    image = resized
                    raw_jpeg = encode_jpeg(image)
                self._scene_latest_bgr = image
                jpeg = raw_jpeg
            else:
                if is_scene:
                    self._scene_latest_bgr = image
                jpeg = snapshot.jpeg
            metrics.height, metrics.width = image.shape[:2]
            metrics.error = None
            self._raw_jpegs[camera] = raw_jpeg
            self._jpegs[camera] = jpeg
            event.set()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            if "Camera forwarding is busy" in str(error):
                return
            if metrics.error != str(error):
                metrics.error = str(error)
                self.log("error", f"Camera {camera}: {error}")

    async def _telemetry_loop(self, station: StationClient) -> None:
        while True:
            try:
                if self.arm is not None:
                    state = await station.arm(self.arm).state()
                    tool_mm = (
                        [round(v * 1000, 1) for v in state.tool.position]
                        if state.tool is not None
                        else None
                    )
                    joints_deg = [
                        round(math.degrees(j), 1) for j in state.measured_joints
                    ]
                    trip = None if state.active_trip is None else str(state.active_trip)
                    self.telemetry = {
                        "mode": str(state.mode),
                        "tool_mm": tool_mm,
                        "joints_deg": joints_deg,
                        "gripper_opening": (
                            None
                            if state.gripper_opening is None
                            else round(float(state.gripper_opening), 3)
                        ),
                        "active_trip": trip,
                    }
                    if trip and not self.halted:
                        self.halted = True
                        self.halt_reason = f"Station trip: {trip}"
                        self.log("stop", f"Protective trip detected: {trip}")
                    self._emit_state()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.log("error", f"Telemetry error: {error}")
                await asyncio.sleep(1.0)
            await asyncio.sleep(TELEMETRY_POLL_S)

    async def _disconnect_unlocked(self, *, stop_managed: bool) -> None:
        if self._job is not None and not self._job.done():
            self._job.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._job
        self._job = None
        self.busy_label = None

        for task in self._bg_tasks:
            task.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()

        if self.station is not None and self.arm is not None:
            with contextlib.suppress(Exception):
                await self.station.arm(self.arm).stop()

        if self._lease_cm is not None:
            with contextlib.suppress(Exception):
                await self._lease_cm.__aexit__(None, None, None)
            self._lease_cm = None

        if self.station is not None:
            with contextlib.suppress(Exception):
                await self.station.__aexit__(None, None, None)
            self.station = None

        self.arm = None
        self.profile = None
        self.ctx = None
        self.wrist_router = None
        self.wrist_agent = None
        self.delegated_router = None
        self.delegated_agent = None
        self.scene_router = None
        self.scene_agent = None
        self.telemetry = {}
        self.cameras = {}
        self._jpegs = {}
        self._raw_jpegs = {}
        self._scene_latest_bgr = None
        self.shared = SharedContext()

        if stop_managed:
            await self.managed.stop()

        self.phase = "disconnected"
        self._emit_state()

    async def emergency_stop(self, *, source: str = "operator") -> dict[str, object]:
        """Immediate stop: cancels active job and stops the local arm (no lease needed)."""
        self.halted = True
        self.halt_reason = (
            "Operator emergency stop"
            if source == "operator"
            else f"Emergency stop ({source})"
        )
        if self._job is not None and not self._job.done():
            self._job.cancel()
        outcome = "disconnected"
        if self.station is not None and self.arm is not None:
            result = await self.station.arm(self.arm).stop()
            outcome = str(result.outcome)
        else:
            with contextlib.suppress(Exception):
                async with StationClient(self.station_url) as client:
                    arm = await client.resolve_arm_name(None)
                    result = await client.arm(arm).stop()
                    outcome = str(result.outcome)
        self.log(
            "stop",
            f"STOP issued by {source} ({outcome}). Inspect arm before resuming.",
        )
        self._emit_state()
        return {"ok": True, "robot_name": self.robot_name, "outcome": outcome}

    async def emergency_stop_all(self) -> dict[str, object]:
        """Stop both the local arm and all configured peers."""
        local_task = self.emergency_stop(source="operator_all")
        peers_task = self.peers.stop_all(from_peer=self.robot_name)
        local_res, peer_res = await asyncio.gather(local_task, peers_task)
        return {"ok": True, "local": local_res, "peers": peer_res}

    async def add_peer(
        self, spec: str, *, token: str | None = None
    ) -> dict[str, object]:
        try:
            endpoint = self.peers.add_peer(spec, token=token)
        except ValueError as error:
            return {"ok": False, "error": str(error)}
        self.start_peer_polling()
        snap = await self.peers.refresh_endpoint(
            endpoint, include_wrist=self.client_seen, include_scene=self.client_seen
        )
        if (
            self.phase == "connected"
            and self.station is not None
            and self._lease_cm is not None
            and self.ctx is not None
            and self.profile is not None
            and self.arm is not None
            and (self._job is None or self._job.done())
            and self.ctx.lease is not None
        ):
            await self._build_agents(
                self.station, self.ctx.lease, self.arm, self.ctx, self.profile
            )
        self.log("peer", f"Added peer {snap.name} ({snap.url}).")
        self._emit_state()
        return {"ok": True, "peer": snap.summary_dict()}

    def set_robot_name(self, name: str) -> dict[str, object]:
        """Rename this robot (only while disconnected: the name picks its
        workspace memory file and goes into the agent instructions)."""
        cleaned = _sanitize_robot_name(name)
        if not name.strip():
            return {"ok": False, "error": "Name cannot be empty."}
        if self.phase != "disconnected":
            return {
                "ok": False,
                "error": "Disconnect from the station first: the name selects "
                "this robot's workspace memory and agent identity.",
            }
        if cleaned.lower() in (n.lower() for n in self.peers.peer_names()):
            return {"ok": False, "error": f"A peer is already named {cleaned!r}."}
        old = self.robot_name
        self.robot_name = cleaned
        if old != cleaned:
            self.log("system", f"Robot renamed {old} -> {cleaned}.")
        self._emit_state()
        return {"ok": True, "robot_name": cleaned}

    def set_peer_token(self, token: str | None) -> None:
        """Set the token peers must present (and that we present to them)."""
        cleaned = token.strip() if token and token.strip() else None
        self.peer_token = cleaned
        self.peers.set_default_token(cleaned)

    def remove_peer(self, name_or_url: str) -> dict[str, object]:
        removed = self.peers.remove_peer(name_or_url)
        if not removed:
            return {"ok": False, "error": f"Peer {name_or_url!r} not found."}
        self.log("peer", f"Removed peer {name_or_url}.")
        self._emit_state()
        return {"ok": True}

    def submit_request(
        self,
        text: str,
        *,
        target: Literal["wrist", "scene"] = "wrist",
        start_observe: bool = True,
    ) -> dict[str, object]:
        cleaned = text.strip()
        if not cleaned:
            return {"ok": False, "error": "Empty request."}
        if self.phase != "connected":
            return {"ok": False, "error": "Not connected to a station."}
        if cleaned.lower().startswith("scene:"):
            target = "scene"
            cleaned = cleaned[6:].strip()
        if target == "scene":
            if self.scene_agent is None:
                return {
                    "ok": False,
                    "error": "Scene agent is unavailable (no calibrated scene camera).",
                }
            if self._job is not None and not self._job.done():
                return {"ok": False, "error": "Another task is already running."}
            self.log("user", f"[scene] {cleaned}")
            self._start_job(
                f"Scene: {cleaned}",
                self._run_scene_request(cleaned),
            )
            return {"ok": True}
        if self.halted:
            return {
                "ok": False,
                "error": "Arm is halted. Inspect it and click Acknowledge & Resume first.",
            }
        if self._job is not None and not self._job.done():
            return {"ok": False, "error": "Agent is busy; wait or press STOP."}
        self.log("user", cleaned)
        if self.peers.has_peers():
            self._start_job(
                cleaned,
                self._run_wrist_task(cleaned),
            )
        else:
            event = AgentEvent("task", {"type": "task", "request": cleaned})
            self._start_job(
                cleaned,
                self._run_wrist_event(event, start_observe=start_observe),
            )
        return {"ok": True}

    async def handle_peer_command(
        self,
        *,
        from_peer: str,
        request: str,
        wait: bool = True,
        start_observe: bool = True,
        timeout_s: float = 120.0,
    ) -> dict[str, object]:
        """Execute a single-hop command delegated from a peer GUI."""
        cleaned = request.strip()
        if not cleaned:
            return {"ok": False, "status_code": 400, "error": "Empty peer request."}
        if self.phase != "connected" or self.delegated_agent is None:
            return {
                "ok": False,
                "status_code": 409,
                "error": f"{self.robot_name} is {self.phase}.",
            }
        if self.halted:
            return {
                "ok": False,
                "status_code": 409,
                "error": f"{self.robot_name} is halted: {self.halt_reason}",
            }
        if self._job is not None and not self._job.done():
            return {
                "ok": False,
                "status_code": 409,
                "error": f"{self.robot_name} is busy: {self.busy_label}",
            }
        self.log("peer", f"[{from_peer} -> {self.robot_name}] {cleaned}")
        outcome: dict[str, object] = {}
        self._start_job(
            f"Peer ({from_peer}): {cleaned[:42]}",
            self._run_delegated_event(
                from_peer, cleaned, start_observe=start_observe, outcome=outcome
            ),
        )
        job = self._job
        assert job is not None
        if not wait:
            return {
                "ok": True,
                "robot_name": self.robot_name,
                "status": "started",
                "accepted": True,
            }
        try:
            await asyncio.wait_for(asyncio.shield(job), timeout=timeout_s)
        except TimeoutError:
            return {
                "ok": False,
                "status_code": 504,
                "robot_name": self.robot_name,
                "error": f"Timed out waiting for {self.robot_name} after {timeout_s:.0f}s",
            }
        except asyncio.CancelledError:
            return {
                "ok": False,
                "status_code": 409,
                "robot_name": self.robot_name,
                "error": f"{self.robot_name} task was cancelled",
            }
        return outcome

    async def run_action(
        self, action: str, payload: dict[str, object]
    ) -> dict[str, object]:
        settings_result = self._run_settings_action(action, payload)
        if settings_result is not None:
            return settings_result
        return await self._run_arm_action(action, payload)

    def _run_settings_action(
        self, action: str, payload: dict[str, object]
    ) -> dict[str, object] | None:
        if action == "clear_halt":
            self.halted = False
            self.halt_reason = None
            self.log("system", "Halt acknowledged by operator.")
            self._emit_state()
            return {"ok": True}
        if action == "reset_chat":
            if self.wrist_agent is not None:
                self.wrist_agent.reset()
            if self.delegated_agent is not None:
                self.delegated_agent.reset()
            if self.scene_agent is not None:
                self.scene_agent.reset()
            self.log("system", "Conversation history cleared.")
            return {"ok": True}
        if action == "clear_context":
            self.shared.clear()
            self.log("system", "Workspace context cleared.")
            self._emit_state()
            return {"ok": True}
        if action == "set_gemini_key":
            return self._apply_gemini_key(payload)
        if action == "set_thinking_level":
            return self._apply_thinking_level(payload)
        if action == "set_gripper_config":
            return self._apply_gripper_config(payload)
        if action == "set_phone_lock":
            return self._apply_phone_lock(payload)
        return None

    def _apply_gemini_key(self, payload: dict[str, object]) -> dict[str, object]:
        key = str(payload.get("api_key", "")).strip()
        if not key:
            return {"ok": False, "error": "API key cannot be empty."}
        os.environ["GEMINI_API_KEY"] = key
        if bool(payload.get("persist_env", True)):
            _save_env_key("GEMINI_API_KEY", key)
        self.log("system", "GEMINI_API_KEY configured.")
        self._emit_state()
        return {"ok": True}

    def _apply_thinking_level(self, payload: dict[str, object]) -> dict[str, object]:
        raw = str(payload.get("thinking_level", "medium")).lower()
        if raw not in ("minimal", "low", "medium", "high"):
            return {"ok": False, "error": f"Invalid thinking_level: {raw!r}"}
        level = cast_thinking(raw)
        self.thinking_level = level
        if self.wrist_agent is not None:
            self.wrist_agent.thinking_level = level
        if self.delegated_agent is not None:
            self.delegated_agent.thinking_level = level
        if self.scene_agent is not None:
            self.scene_agent.thinking_level = level
        self.log("system", f"Agent thinking level set to {level!r}.")
        self._emit_state()
        return {"ok": True}

    def _apply_gripper_config(self, payload: dict[str, object]) -> dict[str, object]:
        flipped = bool(payload.get("jaws_flipped", grasp_pose.JAWS_FLIPPED))
        range_rad = _as_float(
            payload.get("gripper_range_rad"), grasp_pose.OPEN_ANGLE_RAD
        )
        grasp_pose.configure_gripper(jaws_flipped=flipped, open_angle_rad=range_rad)
        if self.profile is not None and self.profile.config_path.exists():
            self.profile.config.jaws_flipped = flipped
            self.profile.config.gripper_range_rad = range_rad
            self.profile.config.save()
        self.log(
            "system",
            f"Updated gripper config: jaws_flipped={flipped}, range={range_rad:.3f} rad.",
        )
        self._emit_state()
        return {"ok": True}

    def _apply_phone_lock(self, payload: dict[str, object]) -> dict[str, object]:
        if self.ctx is None:
            return {"ok": False, "error": "Not connected."}
        locked = bool(payload.get("locked", True))
        self.ctx.phone_search_locked = locked
        if self.profile is not None and self.profile.config_path.exists():
            self.profile.config.phone_search_locked = locked
            self.profile.config.save()
        self.log("system", f"Scene-camera search lock: {'ON' if locked else 'OFF'}.")
        self._emit_state()
        return {"ok": True}

    async def _run_arm_action(
        self, action: str, payload: dict[str, object]
    ) -> dict[str, object]:
        if self.station is None or self.arm is None or self.ctx is None:
            return {"ok": False, "error": "Not connected to a station."}
        if action == "enable":
            result = await self.station.arm(self.arm).enable()
            self.log("motion", f"Enable torque: {result.outcome}")
            self._emit_state()
            return {"ok": result.completed, "outcome": str(result.outcome)}
        if action == "disable":
            result = await self.station.arm(self.arm).disable()
            self.log("motion", f"Torque off: {result.outcome}")
            self._emit_state()
            return {"ok": result.completed, "outcome": str(result.outcome)}
        if self.halted:
            return {
                "ok": False,
                "error": "Arm is halted. Acknowledge after inspection first.",
            }
        if self._job is not None and not self._job.done():
            return {"ok": False, "error": "Another task is already running."}
        if action == "observe":
            angle = _as_float(payload.get("angle_deg"), 0.0)
            self._start_job(
                f"Observe pose ({angle:+.0f}°)",
                self._run_direct_observe(angle),
            )
            return {"ok": True}
        if action == "survey":
            self._start_job("Workspace survey", self._run_direct_survey())
            return {"ok": True}
        if action == "scene_observe":
            if self.scene_agent is None:
                return {"ok": False, "error": "No calibrated scene camera active."}
            self._start_job(
                "Scene observe",
                self._run_scene_request("List what you see now with scene_observe."),
            )
            return {"ok": True}
        return {"ok": False, "error": f"Unknown action: {action!r}"}

    def _start_job(self, label: str, coro: Coroutine[Any, Any, None]) -> None:
        self.busy_label = label

        async def runner() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                self.log("stop", f"Cancelled: {label}")
            except Exception as error:
                self.log("error", f"{label} failed: {type(error).__name__}: {error}")
                if self.station is not None and self.arm is not None:
                    with contextlib.suppress(Exception):
                        await self.station.arm(self.arm).stop()
                self.halted = True
                self.halt_reason = f"Unhandled error: {error}"
            finally:
                self.busy_label = None
                self._emit_state()

        self._job = asyncio.create_task(runner())
        self._emit_state()

    async def _ensure_powered(self) -> None:
        assert self.station is not None
        assert self.arm is not None
        state = await self.station.arm(self.arm).state()
        if state.mode == ArmMode.disabled:
            self.log("motion", "Enabling arm torque (holding current pose)...")
            enabled = await self.station.arm(self.arm).enable()
            if not enabled.completed:
                raise RuntimeError(
                    f"Could not enable arm: {enabled.outcome} {enabled.detail}"
                )

    async def _gather_multi_robot_context(
        self, peer_name: str | None = None
    ) -> tuple[dict[str, object], dict[str, bytes]]:
        """Fetch live views and shared context from peers and self."""
        if peer_name is not None and self._is_self_name(peer_name):
            # The model asked to inspect itself: return only the local view.
            snaps: dict[str, PeerSnapshot] = {}
        elif peer_name is not None:
            endpoint = self.peers.resolve_endpoint(peer_name)
            if endpoint is None:
                return {
                    "error": f"Unknown peer {peer_name!r}",
                    "available_peers": self.peers.peer_names(),
                }, {}
            snap = await self.peers.refresh_endpoint(
                endpoint, include_wrist=True, include_scene=True
            )
            snaps = {snap.name: snap}
        else:
            snaps = await self.peers.refresh_all(include_wrist=True, include_scene=True)

        images: dict[str, bytes] = {}
        self_wrist = self.latest_jpeg_by_role("wrist", raw=True)
        if self_wrist is not None:
            images[f"self_{self.robot_name}_wrist"] = self_wrist
        self_scene = self.latest_jpeg_by_role("scene", raw=True)
        if self_scene is not None:
            images[f"self_{self.robot_name}_scene"] = self_scene

        peers_payload: dict[str, object] = {}
        for name, snap in snaps.items():
            peers_payload[name] = {
                "reachable": snap.reachable,
                "phase": snap.phase,
                "mode": snap.mode,
                "busy": snap.busy,
                "busy_label": snap.busy_label,
                "halted": snap.halted,
                "halt_reason": snap.halt_reason,
                "has_scene_camera": snap.has_scene_camera,
                "telemetry": snap.telemetry,
                "shared_context": snap.shared_context,
                "error": snap.error,
            }
            if snap.wrist_jpeg is not None:
                images[f"peer_{name}_wrist"] = snap.wrist_jpeg
            if snap.scene_jpeg is not None:
                images[f"peer_{name}_scene"] = snap.scene_jpeg

        payload: dict[str, object] = {
            "self_robot": {
                "name": self.robot_name,
                "mode": None if self.profile is None else self.profile.mode,
                "has_scene_camera": (
                    self.profile is not None and self.profile.scene_camera is not None
                ),
                "telemetry": self.telemetry,
                "shared_context": self.shared.by_angle(),
            },
            "peers": peers_payload,
        }
        return payload, images

    async def _skill_peer_inspect(
        self, peer_name: str | None
    ) -> tuple[dict[str, object], dict[str, bytes]]:
        return await self._gather_multi_robot_context(peer_name)

    def _is_self_name(self, name: str) -> bool:
        return name.strip().lower() == self.robot_name.lower()

    async def _skill_peer_command(
        self, peer_name: str, request: str, wait: bool
    ) -> SkillResult:
        if self._is_self_name(peer_name):
            return SkillResult.error(
                f"{peer_name!r} is you, not a peer: carry this out with your own "
                "tools instead of peer_command.",
                available_peers=self.peers.peer_names(),
            )
        self.log("peer", f"[{self.robot_name} -> {peer_name}] {request}")
        result, snap = await self.peers.send_command(
            peer_name,
            request,
            from_peer=self.robot_name,
            wait=wait,
        )
        cameras: dict[str, bytes] = {}
        if snap is not None:
            if snap.wrist_jpeg is not None:
                cameras[f"peer_{snap.name}_wrist"] = snap.wrist_jpeg
            if snap.scene_jpeg is not None:
                cameras[f"peer_{snap.name}_scene"] = snap.scene_jpeg
        if not result.get("ok"):
            return SkillResult.error(
                str(result.get("error", f"Peer {peer_name!r} failed")),
                peer=peer_name,
                **{k: v for k, v in result.items() if k != "ok"},
            )
        reply = result.get("reply")
        if reply:
            self.log("peer", f"[{peer_name} -> {self.robot_name}] {reply}")
        return SkillResult({"peer": peer_name, **result}, cameras=cameras)

    async def _run_wrist_task(self, request: str) -> None:
        context_data, images = await self._gather_multi_robot_context()
        event = AgentEvent(
            "task",
            {"type": "task", "request": request, **context_data},
            images=images,
        )
        # Defer go_high when peers exist so a non-acting arm never moves first.
        await self._run_wrist_event(event, start_observe=False)

    async def _run_delegated_event(
        self,
        from_peer: str,
        request: str,
        *,
        start_observe: bool,
        outcome: dict[str, object],
    ) -> None:
        assert self.ctx is not None
        assert self.delegated_router is not None
        assert self.delegated_agent is not None
        try:
            await self._ensure_powered()
            if start_observe:
                async with self.delegated_router.motion_lock():
                    moved = await go_high(self.ctx, keep_turn=True)
                if moved is not None:
                    self.log("motion", f"Observe pose skipped: {moved.text}")
            event = AgentEvent(
                "peer_command",
                {
                    "type": "peer_command",
                    "from_peer": from_peer,
                    "request": request,
                    "self_robot": self.robot_name,
                },
            )
            reply = await self.delegated_agent.handle(event)
            self.log("peer", f"[{self.robot_name} reply to {from_peer}] {reply}")
            halted_by_reply = reply.startswith("Stopped: a call halted")
            if halted_by_reply:
                self.halted = True
                self.halt_reason = reply
            outcome.update(
                {
                    "ok": not halted_by_reply,
                    "robot_name": self.robot_name,
                    "status": "halted" if halted_by_reply else "completed",
                    "reply": reply,
                    "halted": self.halted,
                    "halt_reason": self.halt_reason,
                    "telemetry": self.telemetry,
                }
            )
            self._emit_state()
        except Exception as error:
            outcome.update(
                {
                    "ok": False,
                    "status_code": 500,
                    "robot_name": self.robot_name,
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            raise

    async def _run_wrist_event(self, event: AgentEvent, *, start_observe: bool) -> None:
        assert self.ctx is not None
        assert self.wrist_router is not None
        assert self.wrist_agent is not None
        await self._ensure_powered()
        if start_observe:
            async with self.wrist_router.motion_lock():
                moved = await go_high(self.ctx, keep_turn=True)
            if moved is not None:
                self.log("motion", f"Observe pose skipped: {moved.text}")
        reply = await self.wrist_agent.handle(event)
        self.log("agent", reply)
        if reply.startswith("Stopped: a call halted"):
            self.halted = True
            self.halt_reason = reply
        self._emit_state()

    async def _run_scene_request(self, text: str) -> None:
        assert self.scene_agent is not None
        reply = await self.scene_agent.handle(
            AgentEvent("task", {"type": "task", "request": text})
        )
        self.log("scene", reply)
        self._emit_state()

    async def _run_direct_observe(self, angle_deg: float) -> None:
        assert self.ctx is not None
        assert self.wrist_router is not None
        await self._ensure_powered()
        async with self.wrist_router.motion_lock():
            failed = await go_observe(self.ctx, angle_deg)
        if failed is not None:
            self.log("error", f"Observe ({angle_deg:+.0f}°): {failed.text}")
            if failed.halt:
                self.halted = True
                self.halt_reason = failed.text
        else:
            self.log("motion", f"Moved to observe pose at {angle_deg:+.0f}°.")
        self._emit_state()

    async def _run_direct_survey(self) -> None:
        assert self.ctx is not None
        assert self.wrist_router is not None
        await self._ensure_powered()
        async with self.wrist_router.motion_lock():
            result = await sweep(self.ctx)
        if isinstance(result, Survey):
            labels = [item.label for item in result.items]
            self.log(
                "agent",
                f"Workspace survey complete ({len(labels)} items): {', '.join(labels) or 'none'}.",
            )
        elif isinstance(result, SkillResult):
            self.log("error", f"Survey failed: {result.text}")
            if result.halt:
                self.halted = True
                self.halt_reason = result.text
        self._emit_state()

    async def shutdown(self) -> None:
        if self._peer_poll_task is not None:
            self._peer_poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._peer_poll_task
            self._peer_poll_task = None
        await self.disconnect(stop_managed=True)


def _sanitize_robot_name(raw: str) -> str:
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in raw.strip())
    return safe.strip("-") or "arm"


def cast_thinking(raw: str) -> ThinkingChoice:
    if raw == "minimal":
        return "minimal"
    if raw == "low":
        return "low"
    if raw == "high":
        return "high"
    return "medium"


def _as_float(value: object, default: float) -> float:
    if isinstance(value, (int, float, str)):
        return float(value)
    return default


def _save_env_key(name: str, value: str) -> None:
    env_file = APP_DIR.parents[2] / ".env"
    lines = env_file.read_text().splitlines() if env_file.exists() else []
    updated = False
    out: list[str] = []
    for line in lines:
        if line.startswith(f"{name}="):
            out.append(f"{name}={value}")
            updated = True
        else:
            out.append(line)
    if not updated:
        out.append(f"{name}={value}")
    with os.fdopen(
        os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w"
    ) as stream:
        stream.write("\n".join(out) + "\n")


def _scene_calibration_size(ctx: ArmContext) -> tuple[int, int] | None:
    if ctx.scene is None:
        return None
    intr = ctx.scene.camera.calibration.intrinsics
    return (intr.image_width, intr.image_height)


def _update_camera_timing(
    metrics: CameraMetrics, captured_ns: int | None, now: float
) -> None:
    if captured_ns is None:
        metrics.timestamps.append((now, now))
        metrics.age_ms = None
    else:
        captured = captured_ns / 1e9
        if not metrics.timestamps or captured != metrics.timestamps[-1][0]:
            metrics.timestamps.append((captured, now))
        metrics.age_ms = max(0.0, (now - captured) * 1000.0)
    if len(metrics.timestamps) >= 2:
        span = max(metrics.timestamps[-1][1] - metrics.timestamps[0][1], 0.001)
        metrics.fps = (len(metrics.timestamps) - 1) / span


def _annotate_wrist(
    image: NDArray[np.uint8], ctx: ArmContext, now: float
) -> NDArray[np.uint8]:
    shown = image.copy()
    if ctx.tracker is not None and ctx.tracker.last is not None:
        tracked = ctx.tracker.last
        if (
            not tracked.lost
            and not tracked.rejected
            and tracked.score >= MIN_CONFIDENCE
        ):
            _draw_box(
                shown,
                tracked.box,
                f"{ctx.tracker.label or 'target'} ({tracked.score:.2f})",
                (70, 230, 100),
            )
            return shown
    if ctx.last_located is not None and now - ctx.last_located[0] < LOCATED_OVERLAY_S:
        found = ctx.last_located[1]
        _draw_box(shown, found.box_px, found.label, (60, 200, 255))
    return shown


def _draw_box(
    image: NDArray[np.uint8],
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    y_text = max(22, y1 - 8)
    cv2.putText(
        image, label, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4
    )
    cv2.putText(image, label, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
