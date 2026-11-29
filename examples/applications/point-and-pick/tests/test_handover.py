"""Hand-over pieces that need no robot: the scene agent's observe-first rule
and turning a pointed table spot into an object."""

import asyncio
import time

import numpy as np
from point_and_pick.shared_context import ContextItem, SharedContext
from point_and_pick.skills.handover import (
    GestureSession,
    PromptInput,
    PromptWrist,
    nearest_item,
)


def test_prompt_wrist_refuses_until_scene_observe_ran() -> None:
    session = GestureSession()
    sent: list[str] = []
    skill = PromptWrist(session, sent.append)
    first = asyncio.run(skill.run(PromptInput(message="give the pen")))
    assert first.is_error
    assert sent == []
    session.observed = True
    second = asyncio.run(skill.run(PromptInput(message="give the pen")))
    assert not second.is_error
    assert sent == ["give the pen"]


def test_nearest_item_to_a_pointed_spot(tmp_path) -> None:  # noqa: ANN001
    now = time.time()
    shared = SharedContext(
        [
            ContextItem("red pen", 10.0, "wrist", now, [250, 40]),
            ContextItem("blue block", 0.0, "wrist", now, [210, 0]),
        ],
        tmp_path / "context.json",
    )
    assert nearest_item(shared, np.array([0.245, 0.035, 0.0])) == "red pen"
    assert nearest_item(shared, np.array([0.40, 0.30, 0.0])) is None
