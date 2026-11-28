"""Run the Point and Pick agent on the arm: type a request, the agent uses the skills.

UNTESTED ON THE ARM. Tools: `locate`, `overview_n_turn` and `track_n_pick`
(see point_and_pick/skills/motion.py), plus RUA's `observe`, `preview_pose`
and `stop`. Every moving skill runs as a dry run first and needs that plan's
id to move; moves are capped at 0.5 rad/s; a trip, fault or interruption stops
the agent. `track_n_pick` stops at the hover pose: grasping isn't built yet.

There is no scene camera on the arm yet, so there is no `context_get` and no
gesture events: type requests such as "find the black bottle", "look to the
left for a cup" or "pick item ..." (by label). Press Ctrl+C to quit; you are
offered torque off on the way out.
"""

import asyncio
from typing import Annotated

from calibrate_wrist_camera import CALIBRATION_FILE
from cyclopts import App, Parameter
from point_and_pick.arm_power import offer_release, power_on
from point_and_pick.object_finder import ObjectFinder, Provider
from point_and_pick.skills.agent_loop import DEFAULT_MODEL, AgentLoop
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.events import AgentEvent
from point_and_pick.skills.motion import LocateSkill, OverviewNTurn, TrackNPick
from point_and_pick.skills.router import SkillRouter
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import RobotTools, StationClient
from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())


@command_line.default
def main(
    *,
    camera: Annotated[str, Parameter(help="The wrist camera's station name.")] = (
        "wrist"
    ),
    requested_arm: Annotated[
        str | None,
        Parameter(name="--arm", help="Arm name. Defaults to the station's sole arm."),
    ] = None,
    agent_model: Annotated[str, Parameter(help="The agent's model (OpenAI).")] = (
        DEFAULT_MODEL
    ),
    provider: Annotated[Provider, Parameter(help="Vision model provider.")] = "openai",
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
            WristCameraCalibration.load(CALIBRATION_FILE),
        )
    )


async def _run(
    camera: str,
    requested_arm: str | None,
    agent_model: str,
    finder: ObjectFinder,
    calibration: WristCameraCalibration,
) -> None:
    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        try:
            async with station.holding_lease(
                "point and pick: agent", required_cameras=[camera]
            ) as lease:
                await power_on(station, arm)
                ctx = ArmContext(station, lease, arm, camera, calibration, finder)
                router = SkillRouter(
                    [LocateSkill(ctx), OverviewNTurn(ctx), TrackNPick(ctx)],
                    robot=RobotTools(station, lease, arm, [camera]),
                )
                agent = AgentLoop(router, model=agent_model)
                print("Type a request and press Enter. Ctrl+C to quit.")
                while True:
                    request = (await asyncio.to_thread(input, "> ")).strip()
                    if not request:
                        continue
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


if __name__ == "__main__":
    command_line()
