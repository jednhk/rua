"""Run the Point and Pick agent on the arm: type a request, the agent uses the skills.

UNTESTED ON THE ARM. Tools: `locate`, `overview_n_turn` and `track_n_pick`
(see point_and_pick/skills/motion.py), plus RUA's `observe`, `preview_pose`
and `stop`. Every moving skill runs as a dry run first and needs that plan's
id to move; moves are capped at 0.5 rad/s; a trip, fault or interruption stops
the agent. `track_n_pick` stops at the hover pose: grasping isn't built yet.

With `--scene-camera` (the simulator's sim_scene, another station camera, or
a local device such as /dev/video0), a scene memory is kept from that camera
(vision-model listings every 15 s, about $0.20/h) and the agent gets
`context_get`: the items on the table, by number, label and side as seen from
that camera, and what the person seems to be doing. Item numbers work as
targets ("pick item 2"); the arm still finds the item in its wrist view by
name, because the scene camera is not calibrated to the robot. No gesture
events yet: type requests such as "what's on the table?", "find the black
bottle" or "look to the left for a cup". Press Ctrl+C to quit; you are offered
torque off on the way out.

`--watch` opens one window with the scene camera (its scene memory drawn on
it) and the wrist camera (the last object the arm located). `./run.sh` starts
the station or the simulator and runs this with everything on.
"""

import asyncio
import json
import os
import time
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from calibrate_wrist_camera import CALIBRATION_FILE
from cyclopts import App, Parameter
from numpy.typing import NDArray
from point_and_pick.arm_power import offer_release, power_on, require_camera
from point_and_pick.camera_intrinsics import fit_to_size
from point_and_pick.laptop_camera import (
    TYPICAL_HORIZONTAL_FOV_DEG,
    LaptopCamera,
    estimated_calibration,
    horizontal_fov_from_file,
)
from point_and_pick.object_finder import ObjectFinder, Provider
from point_and_pick.object_tracker import DEFAULT_MODEL as TRACKER_MODEL
from point_and_pick.scene_camera import SceneCamera, SceneSource
from point_and_pick.scene_watcher import SceneWatcher, draw_memory
from point_and_pick.shared_context import SharedContext, context_file_for
from point_and_pick.skills.agent_loop import DEFAULT_MODEL, AgentLoop
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.context_get import ContextGet
from point_and_pick.skills.drop import TrackNDropSide, TrackNDropTop
from point_and_pick.skills.events import AgentEvent
from point_and_pick.skills.grasp import TrackNPickSide, TrackNPickTop
from point_and_pick.skills.look import LookAt
from point_and_pick.skills.motion import LocateSkill, OverviewNTurn
from point_and_pick.skills.router import SkillRouter
from point_and_pick.skills.sequence import (
    PickAndDrop,
    execute_direct_intent,
    parse_direct_intent,
)
from point_and_pick.skills.survey import FindItem, ObserveWorkspace
from point_and_pick.station_frames import decode_jpeg
from point_and_pick.workspace import go_high
from point_and_pick.wrist_camera import WristCameraCalibration
from point_and_pick.wrist_tracker import WristTracker

from hebbian_rua import RobotTools, StationClient
from hebbian_rua.client.environment import load_environment

DEFAULT_CAMERA = os.environ.get("POINT_AND_PICK_CAMERA", "wrist")
DEFAULT_CALIBRATION = Path(
    os.environ.get("POINT_AND_PICK_CALIBRATION", CALIBRATION_FILE)
)
DEFAULT_SCENE_CAMERA = os.environ.get("POINT_AND_PICK_SCENE_CAMERA") or None
CALIBRATION_DIRECTORY = Path(__file__).resolve().parent / "calibration"
SCENE_FRAME_EVERY_S = 0.5
WINDOW = "Point and Pick: scene | wrist  (Q closes the window)"
VIEW_EVERY_S = 0.1
SHOW_FOUND_S = 15.0
"""How often a scene frame is offered; listings take two photos ~7 s apart."""

command_line = App(help=__doc__, version_flags=())


@command_line.default
def main(
    *,
    camera: Annotated[
        str, Parameter(help="The wrist camera's station name.")
    ] = DEFAULT_CAMERA,
    calibration: Annotated[
        Path,
        Parameter(
            help="Wrist calibration file (sim: calibration/sim_wrist_camera.json)."
        ),
    ] = DEFAULT_CALIBRATION,
    requested_arm: Annotated[
        str | None,
        Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
    ] = None,
    scene_camera: Annotated[
        str | None,
        Parameter(
            help="Scene camera for context_get: a station camera (sim: sim_scene) "
            "or a local device path. Default: $POINT_AND_PICK_SCENE_CAMERA, else none."
        ),
    ] = DEFAULT_SCENE_CAMERA,
    scene_faces_robot: Annotated[
        bool,
        Parameter(
            negative="--scene-beside-robot",
            help="The scene camera faces the robot, so its left is the robot's "
            "right (true for sim_scene and a laptop across the table).",
        ),
    ] = True,
    watch: Annotated[
        bool, Parameter(help="Show the scene and wrist cameras in a window.")
    ] = False,
    agent_model: Annotated[str, Parameter(help="The agent's model.")] = (DEFAULT_MODEL),
    provider: Annotated[Provider, Parameter(help="Vision model provider.")] = "gemini",
    model: Annotated[
        str | None, Parameter(help="Vision model ID. Defaults to the provider's.")
    ] = None,
) -> None:
    load_environment()
    asyncio.run(
        _run(
            camera,
            requested_arm,
            agent_model,
            ObjectFinder(provider, model),
            WristCameraCalibration.load(calibration),
            scene_camera,
            scene_faces_robot,
            watch,
        )
    )


async def _run(
    camera: str,
    requested_arm: str | None,
    agent_model: str,
    finder: ObjectFinder,
    calibration: WristCameraCalibration,
    scene_camera: str | None = None,
    scene_faces_robot: bool = True,
    watch: bool = False,
) -> None:
    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        await require_camera(station, camera)
        try:
            async with station.holding_lease(
                "point and pick: agent", required_cameras=[camera]
            ) as lease:
                await power_on(station, arm)
                ctx = ArmContext(station, lease, arm, camera, calibration, finder)
                ctx.shared = SharedContext.load(
                    context_file_for("sim" if camera.startswith("sim_") else "real")
                )  # what was seen where, by angle
                ctx.motion_log = print
                if TRACKER_MODEL.is_file():
                    # Between steps the tracker answers "where is it" while it
                    # is confident, instead of a vision-model call.
                    ctx.tracker = WristTracker(station, camera)
                    _background(
                        ctx.tracker.run(),
                        "wrist tracker (locate now asks the model every time)",
                    )
                skills = [
                    FindItem(ctx),
                    ObserveWorkspace(ctx),
                    LocateSkill(ctx),
                    OverviewNTurn(ctx),
                    TrackNPickTop(ctx),
                    TrackNPickSide(ctx),
                    TrackNDropTop(ctx),
                    TrackNDropSide(ctx),
                    PickAndDrop(ctx),
                ]
                scene: SceneFeed | None = None
                if scene_camera is not None:
                    scene = await _start_scene(station, scene_camera, finder)
                    ctx.memory = scene.watcher.memory  # item numbers -> labels
                    calibrated = SceneCamera.load(
                        scene_camera,
                        CALIBRATION_DIRECTORY / f"{scene_camera}_camera.json",
                    )
                    if calibrated is not None:
                        feed = scene
                        ctx.scene = SceneSource(calibrated, lambda: feed.latest)
                        skills.append(LookAt(ctx))
                        print(
                            f"{scene_camera} is calibrated to the robot: look_at "
                            "and triangulation are on."
                        )
                    skills.insert(
                        0,
                        ContextGet(
                            scene.watcher,
                            _view(scene_faces_robot, calibrated is not None),
                            calibrated,
                            faces_robot=scene_faces_robot,
                        ),
                    )
                if watch:
                    _background(_show_views(ctx, scene), "camera window")
                robot_tools = RobotTools(station, lease, arm, [camera])
                robot_context = await robot_tools.context()
                router = SkillRouter(
                    skills,
                    robot=robot_tools,
                    log=print,
                )
                agent = AgentLoop(
                    router,
                    model=agent_model,
                    instructions=AgentLoop(router, model=agent_model).instructions
                    + "\nRobot context: "
                    + json.dumps(robot_context),
                )
                print("Type a request and press Enter. Ctrl+C to quit.")
                while True:
                    request = (await asyncio.to_thread(input, "> ")).strip()
                    if not request:
                        continue
                    direct = parse_direct_intent(request)
                    if direct is not None:
                        reply, res = await execute_direct_intent(ctx, router, direct)
                        print(f"Agent: {reply}")
                        if res.halt:
                            break
                        continue
                    # Every request starts from the survey pose (high, camera
                    # tilted down at the table, base turn kept).
                    async with router.motion_lock():
                        moved = await go_high(ctx, keep_turn=True)
                    if moved is not None:
                        print(f"Couldn't move up first: {moved.text}")
                    reply = await agent.handle(
                        AgentEvent("task", {"type": "task", "request": request})
                    )
                    print(f"Agent: {reply}")
                    if reply.startswith("Stopped: a call halted"):
                        break
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            await station.arm(arm).stop()
            await offer_release(station, arm)


def _view(faces_robot: bool, calibrated: bool = False) -> str:
    side = (
        "It faces the robot from across the table, so its left is the robot's right."
        if faces_robot
        else "It looks the same way as the robot."
    )
    where = (
        " It is calibrated to the robot: table_mm is each item's position in the "
        "robot frame (x forward, y to the robot's left), about 1 cm off; look_at "
        "turns the wrist camera to an item."
        if calibrated
        else ""
    )
    return (
        "Use robot_side (and robot_bearing_deg, + = the robot's right) for "
        "directions: they are already from the robot's point of view. "
        f"camera_side and camera_bearing_deg are as the scene camera sees it. {side} "
        f"Item numbers can be used as targets; the arm finds them in its wrist "
        f"view.{where}"
    )


@dataclass
class SceneFeed:
    watcher: SceneWatcher
    latest: NDArray[np.uint8]
    """The newest scene frame, for the window."""


async def _start_scene(
    station: StationClient, source: str, finder: ObjectFinder
) -> SceneFeed:
    """Start feeding the scene camera to a scene watcher in the background."""
    local = source.startswith("/dev/")
    laptop = LaptopCamera(source) if local else None
    lens = CALIBRATION_DIRECTORY / f"{source}_camera.json"
    hfov = (
        horizontal_fov_from_file(lens) if lens.exists() else TYPICAL_HORIZONTAL_FOV_DEG
    )

    lens_size = None
    if lens.exists():
        data = json.loads(lens.read_text())
        if "image_width" in data:
            lens_size = (int(data["image_width"]), int(data["image_height"]))

    async def frame() -> tuple:
        if laptop is not None:
            image, captured = await asyncio.to_thread(lambda: next(laptop.frames()))
        else:
            snapshot = await station.camera_jpeg(source)
            image, captured = decode_jpeg(snapshot.jpeg), time.time()
        # Every frame at the lens's size: a phone over LiveKit switches
        # resolution, and boxes, table positions and rays all assume one size.
        if lens_size is not None:
            image = fit_to_size(image, *lens_size)
        return image, captured

    image, _ = await frame()
    height, width = image.shape[:2]
    watcher = SceneWatcher(finder, estimated_calibration(width, height, hfov))
    scene = SceneFeed(watcher, image)

    async def feed() -> None:
        try:
            while True:
                image, captured = await frame()
                scene.latest = image
                watcher.offer(image, captured)
                watcher.poll()
                await asyncio.sleep(SCENE_FRAME_EVERY_S)
        finally:
            watcher.close()
            if laptop is not None:
                laptop.close()

    _background(feed(), "scene camera (context_get is now stale)")
    print(f"Scene memory from {source}: first listing in about 15 s.")
    return scene


async def _show_views(ctx: ArmContext, scene: SceneFeed | None) -> None:
    """Scene camera with its memory, and the wrist camera with the last object
    located, side by side. Q closes the window; the agent keeps running."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    try:
        while True:
            wrist = decode_jpeg((await ctx.station.camera_jpeg(ctx.camera)).jpeg)
            now = time.time()
            if (
                ctx.last_located is not None
                and now - ctx.last_located[0] < SHOW_FOUND_S
            ):
                found = ctx.last_located[1]
                x1, y1, x2, y2 = found.box_px
                cv2.rectangle(wrist, (x1, y1), (x2, y2), (0, 220, 0), 2)
                _label(wrist, found.label, (x1, max(y1 - 8, 20)))
            _label(wrist, "wrist", (10, wrist.shape[0] - 12))
            panels = [wrist]
            if scene is not None:
                shown = scene.latest.copy()
                draw_memory(shown, scene.watcher.memory, now)
                _label(shown, "scene", (10, shown.shape[0] - 12))
                panels.insert(0, shown)
            height = min(panel.shape[0] for panel in panels)
            cv2.imshow(
                WINDOW,
                np.hstack(
                    [
                        cv2.resize(p, (round(p.shape[1] * height / p.shape[0]), height))
                        for p in panels
                    ]
                ),
            )
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                return
            await asyncio.sleep(VIEW_EVERY_S)
    finally:
        cv2.destroyWindow(WINDOW)


def _label(image: NDArray[np.uint8], text: str, at: tuple[int, int]) -> None:
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


_BACKGROUND: set[asyncio.Task[None]] = set()


def _background(work: Coroutine[None, None, None], what: str) -> None:
    """Run in the background and say if it fails (asyncio would stay silent)."""

    def report(task: asyncio.Task[None]) -> None:
        _BACKGROUND.discard(task)
        if not task.cancelled() and task.exception() is not None:
            print(f"\nStopped: {what}: {task.exception()!r}")

    task = asyncio.create_task(work)
    task.add_done_callback(report)
    _BACKGROUND.add(task)


if __name__ == "__main__":
    command_line()
