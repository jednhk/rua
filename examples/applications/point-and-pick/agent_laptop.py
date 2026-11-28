"""Run the Point and Pick agent on the laptop camera. No robot needed.

The camera loop is the same as laptop_pointing.py (scene memory, pointing,
held-out hands), but gestures go to an agent instead of being decided locally:
each gesture becomes a `gesture_detected` event, and the agent decides what to
do using its tools. Without an arm its only tool is `context_get`, so it says
what it would do (shown on screen and printed). The arm skills join the same
tool list in agent_arm.py.
"""

from typing import Annotated

import cv2
from cyclopts import App, Parameter
from laptop_pointing import WINDOW, LaptopSession
from point_and_pick.hand_detector import HandDetector
from point_and_pick.laptop_camera import (
    TYPICAL_HORIZONTAL_FOV_DEG,
    LaptopCamera,
    default_device,
    estimated_calibration,
)
from point_and_pick.object_finder import ObjectFinder, Provider
from point_and_pick.scene_watcher import DEFAULT_INTERVAL_S
from point_and_pick.skills.agent_loop import DEFAULT_MODEL, AgentLoop
from point_and_pick.skills.context_get import ContextGet
from point_and_pick.skills.events import EventQueue
from point_and_pick.skills.router import SkillRouter

from hebbian_rua.client.environment import load_environment

command_line = App(help=__doc__, version_flags=())


@command_line.default
def main(
    *,
    device: Annotated[
        str | None, Parameter(help="Camera device. Defaults to the built-in camera.")
    ] = None,
    hfov_deg: Annotated[
        float, Parameter(help="The camera's horizontal field of view, in degrees.")
    ] = TYPICAL_HORIZONTAL_FOV_DEG,
    agent_model: Annotated[str, Parameter(help="The agent's model (OpenAI).")] = (
        DEFAULT_MODEL
    ),
    provider: Annotated[Provider, Parameter(help="Vision model provider.")] = "openai",
    model: Annotated[
        str | None, Parameter(help="Vision model ID. Defaults to the provider's.")
    ] = None,
    scene_interval_s: Annotated[
        float, Parameter(help="Seconds between background scene listings.")
    ] = DEFAULT_INTERVAL_S,
) -> None:
    load_environment()
    camera = LaptopCamera(device or default_device())
    detector = HandDetector()
    finder = ObjectFinder(provider, model)
    events = EventQueue()
    session: LaptopSession | None = None
    agent: AgentLoop | None = None
    print("Point at something, or hold a hand out still for 2 s. Q to quit.")
    try:
        for image, captured in camera.frames():
            if session is None:
                height, width = image.shape[:2]
                session = LaptopSession(
                    calibration=estimated_calibration(width, height, hfov_deg),
                    detector=detector,
                    finder=finder,
                    scene=True,
                    scene_interval_s=scene_interval_s,
                    ask=True,
                    box_tracker=None,
                    events=events,
                )
                assert session.watcher is not None
                shown_on = session

                def reply(text: str, shown_on: LaptopSession = shown_on) -> None:
                    print(f"Agent: {text}")
                    shown_on.show_agent_note(text)

                agent = AgentLoop(
                    SkillRouter([ContextGet(session.watcher)]),
                    model=agent_model,
                    on_reply=reply,
                )
                agent.start(events)
            cv2.imshow(WINDOW, session.step(image, captured))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        if agent is not None:
            agent.stop()
        if session is not None:
            session.close()
        camera.close()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    command_line()
