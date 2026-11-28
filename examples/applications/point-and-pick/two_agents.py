"""Two agents sharing one context: the wrist agent moves the arm, the scene agent advises.

  wrist agent  observe pose and base turns (go_observe), the workspace sweep,
               find_item, locate, the picks, stop; reads and writes the shared
               context. The only one that moves the arm.
  scene agent  looks with the scene camera (scene_observe) and asks the wrist
               agent to look at a base angle (request_look); reads the shared
               context. Never moves the arm.

The shared context lists what is around the robot by base angle at the
observe pose (+ = the robot's left), from both cameras
(point_and_pick/shared_context.py, saved to runs/shared_context.json).

Type a request and press Enter: it goes to the wrist agent; start the line
with "scene:" to talk to the scene agent. Every wrist request (typed, or
asked for by the scene agent) starts from the observe pose, keeping the base
turn. The scene agent only looks when asked. Ctrl+C quits (torque off is
offered on the way out).

Run from this folder (station started with sop/start_station.sh):

  POINT_AND_PICK_JAWS_FLIPPED=1 POINT_AND_PICK_GRIPPER_RANGE_RAD=1.905 \\
    uv run --project ../../python --no-sync python two_agents.py [--scene-camera phone_scene]
"""

import asyncio
import os
from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter
from point_and_pick.arm_power import offer_release, power_on, require_camera
from point_and_pick.camera_intrinsics import fit_to_size
from point_and_pick.object_finder import ObjectFinder
from point_and_pick.object_tracker import DEFAULT_MODEL as TRACKER_MODEL
from point_and_pick.scene_camera import SceneCamera, SceneSource
from point_and_pick.shared_context import SharedContext
from point_and_pick.skills.agent_loop import DEFAULT_MODEL, INSTRUCTIONS, AgentLoop
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.drop import TrackNDropSide, TrackNDropTop
from point_and_pick.skills.events import AgentEvent
from point_and_pick.skills.grasp import TrackNPickSide, TrackNPickTop
from point_and_pick.skills.motion import LocateSkill
from point_and_pick.skills.router import SkillRouter
from point_and_pick.skills.survey import (
    ContextRead,
    FindItem,
    GoObserve,
    ObserveWorkspace,
    RequestLook,
    SceneObserve,
)
from point_and_pick.station_frames import decode_jpeg
from point_and_pick.workspace import go_high
from point_and_pick.wrist_camera import WristCameraCalibration
from point_and_pick.wrist_tracker import WristTracker

from hebbian_rua import RobotTools, StationClient
from hebbian_rua.client.environment import load_environment

HERE = Path(__file__).resolve().parent
WRIST_CAMERA = os.environ.get("POINT_AND_PICK_CAMERA", "wrist")
SCENE_EVERY_S = 0.3

WRIST_INSTRUCTIONS = (
    INSTRUCTIONS
    + """
You are the wrist agent: the only one that moves the arm. The observe pose is
the arm high with the wrist camera tilted down at the table; "look at angle X"
means go_observe(X): the observe pose with only the base turned to X degrees
(+ = the robot's left). context_read lists what both cameras saw, by angle.
A look_request event comes from the scene agent: it names an angle and what to
look for there; go there with go_observe and say what you see (use locate or
find_item for a named item). You decide; decline if it is unsafe or unclear.
"""
)

SCENE_INSTRUCTIONS = """\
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

command_line = App(help=__doc__, version_flags=())


@command_line.default
def main(
    *,
    scene_camera: Annotated[
        str | None,
        Parameter(
            help="Scene camera's station name (e.g. phone_scene); none: no scene agent tools that need it."
        ),
    ] = None,
    agent_model: str = DEFAULT_MODEL,
) -> None:
    asyncio.run(_run(scene_camera, agent_model))


async def _run(scene_camera: str | None, agent_model: str) -> None:
    load_environment()
    shared = SharedContext.load()
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        await require_camera(station, WRIST_CAMERA)
        try:
            async with station.holding_lease(
                "point and pick: two agents", required_cameras=[WRIST_CAMERA]
            ) as lease:
                await power_on(station, arm)
                ctx = ArmContext(
                    station,
                    lease,
                    arm,
                    WRIST_CAMERA,
                    WristCameraCalibration.load(HERE / "calibration/wrist_camera.json"),
                    ObjectFinder("openai", None),
                )
                ctx.shared = shared
                feeds = []
                if scene_camera is not None:
                    feeds.append(
                        asyncio.create_task(_scene_feed(station, scene_camera, ctx))
                    )
                if TRACKER_MODEL.is_file():
                    ctx.tracker = WristTracker(station, WRIST_CAMERA)
                    feeds.append(asyncio.create_task(ctx.tracker.run()))
                wrist_router = SkillRouter(
                    [
                        GoObserve(ctx),
                        FindItem(ctx),
                        ObserveWorkspace(ctx),
                        LocateSkill(ctx),
                        TrackNPickTop(ctx),
                        TrackNPickSide(ctx),
                        TrackNDropTop(ctx),
                        TrackNDropSide(ctx),
                        ContextRead(shared),
                    ],
                    robot=RobotTools(station, lease, arm, [WRIST_CAMERA]),
                    robot_tools={"stop"},
                    log=lambda line: print(f"[wrist] {line}"),
                )
                wrist_agent = AgentLoop(
                    wrist_router, model=agent_model, instructions=WRIST_INSTRUCTIONS
                )
                inbox: asyncio.Queue[tuple[str, str]] = asyncio.Queue()

                def request_look(angle: float, reason: str) -> None:
                    inbox.put_nowait(("look", f"{angle}\x1f{reason}"))

                scene_router = SkillRouter(
                    [
                        SceneObserve(ctx, shared),
                        RequestLook(request_look),
                        ContextRead(shared),
                    ],
                    log=lambda line: print(f"[scene] {line}"),
                )
                scene_agent = AgentLoop(
                    scene_router, model=agent_model, instructions=SCENE_INSTRUCTIONS
                )
                feeds.append(asyncio.create_task(_read_lines(inbox)))
                print(
                    'Type a request (wrist agent); start with "scene:" for the scene agent. Ctrl+C quits.'
                )
                while True:
                    kind, text = await inbox.get()
                    if kind == "line" and text.lower().startswith("scene:"):
                        reply = await scene_agent.handle(
                            AgentEvent(
                                "task", {"type": "task", "request": text[6:].strip()}
                            )
                        )
                        print(f"Scene agent: {reply}")
                        continue
                    async with wrist_router.motion_lock():
                        moved = await go_high(ctx, keep_turn=True)
                    if moved is not None:
                        print(f"Couldn't move to the observe pose first: {moved.text}")
                    if kind == "line":
                        event = AgentEvent("task", {"type": "task", "request": text})
                    else:
                        angle, reason = text.split("\x1f", 1)
                        event = AgentEvent(
                            "look_request",
                            {
                                "from": "scene agent",
                                "angle_deg": float(angle),
                                "reason": reason,
                            },
                        )
                    reply = await wrist_agent.handle(event)
                    print(f"Wrist agent: {reply}")
                    if reply.startswith("Stopped: a call halted"):
                        break
        except (KeyboardInterrupt, EOFError, asyncio.CancelledError):
            pass
        finally:
            await station.arm(arm).stop()
            await offer_release(station, arm)


async def _read_lines(inbox: "asyncio.Queue[tuple[str, str]]") -> None:
    while True:
        line = (await asyncio.to_thread(input, "> ")).strip()
        if line:
            inbox.put_nowait(("line", line))


async def _scene_feed(station: StationClient, name: str, ctx: ArmContext) -> None:
    """Keep the scene camera's newest frame (at its lens size) for scene_observe."""
    camera = SceneCamera.load(name, HERE / f"calibration/{name}_camera.json")
    if camera is None:
        print(f"{name} has no calibration to the robot: scene_observe is unavailable")
        return
    size = (
        camera.calibration.intrinsics.image_width,
        camera.calibration.intrinsics.image_height,
    )
    latest = {
        "image": fit_to_size(decode_jpeg((await station.camera_jpeg(name)).jpeg), *size)
    }
    ctx.scene = SceneSource(camera, lambda: latest["image"])
    while True:
        latest["image"] = fit_to_size(
            decode_jpeg((await station.camera_jpeg(name)).jpeg), *size
        )
        await asyncio.sleep(SCENE_EVERY_S)


if __name__ == "__main__":
    command_line()
