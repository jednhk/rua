"""The SDK fallback's own guards: speeds capped (R3), halts stop it (R2)."""

from types import SimpleNamespace

from point_and_pick.sdk_fallback import (
    MAX_SPEED_DEG_S,
    SPEED_KEY,
    cap_speeds,
    must_stop,
)
from point_and_pick.skills.sequence import DirectIntent, describe_intent


def test_action_sequence_steps_are_capped_and_filled_in() -> None:
    capped = cap_speeds(
        "action_sequence",
        {
            "steps": [
                {"goal": {"pose": [0.2, 0, 0.1]}, SPEED_KEY: 120},
                {"gripper_opening": 1.0},
            ]
        },
    )
    assert isinstance(capped, dict)
    assert [step[SPEED_KEY] for step in capped["steps"]] == [
        MAX_SPEED_DEG_S,
        MAX_SPEED_DEG_S,
    ]


def test_slow_speeds_and_other_tools_are_left_alone() -> None:
    slow = cap_speeds(
        "action_sequence", {"steps": [{"gripper_opening": 0.0, SPEED_KEY: 10}]}
    )
    assert isinstance(slow, dict)
    assert slow["steps"][0][SPEED_KEY] == 10
    assert cap_speeds("stop", {}) == {}


def test_a_halt_or_interruption_stops_the_fallback() -> None:
    ok = SimpleNamespace(halt=False, interrupted=False)
    assert not must_stop([ok])  # type: ignore[list-item]
    assert must_stop([ok, SimpleNamespace(halt=True, interrupted=False)])  # type: ignore[list-item]
    assert must_stop([SimpleNamespace(halt=False, interrupted=True)])  # type: ignore[list-item]


def test_describe_intent() -> None:
    assert (
        describe_intent(DirectIntent("pick", pick_label="red pen"))
        == "Pick up the red pen and lift it."
    )
    assert "to the left" in describe_intent(
        DirectIntent("drop", drop_label="table", drop_angle_deg=60)
    )


def test_fast_path_failure_goes_to_the_fallback_once(monkeypatch) -> None:  # noqa: ANN001
    import asyncio
    import contextlib

    from point_and_pick.skills import sequence
    from point_and_pick.skills.base import SkillResult

    calls: list[str] = []

    async def failing(ctx, router, intent):  # noqa: ANN001, ANN202
        return "Stopped: move stopped_short", SkillResult.error("move stopped_short")

    async def fallback(station, lease, arm, cameras, task, failure, **kw):  # noqa: ANN001, ANN003, ANN202
        calls.append(task)
        return "Fallback stopped: a move tripped", True

    monkeypatch.setattr(sequence, "_execute_direct_intent", failing)
    monkeypatch.setattr(sequence, "run_sdk_fallback", fallback)
    ctx = SimpleNamespace(station=None, lease=None, arm="arm", camera="wrist")
    router = SimpleNamespace(motion_lock=contextlib.asynccontextmanager(_nothing))
    reply, result = asyncio.run(
        sequence.execute_direct_intent(
            ctx, router, DirectIntent("pick", pick_label="tin")
        )  # type: ignore[arg-type]
    )
    assert calls == ["Pick up the tin and lift it."]
    assert result.halt
    assert "Fallback stopped" in reply


async def _nothing():  # noqa: ANN202
    yield
