"""track_n_drop planning: the most vertical tilt whose poses all solve wins."""

import asyncio
from typing import cast

import numpy as np
import pytest  # ty: ignore[import-not-found] - the test runner, installed with `--with pytest`
from point_and_pick.grasp_pose import TILTS_DEG, GraspPlan
from point_and_pick.skills import drop
from point_and_pick.skills.arm import ArmContext


def test_plan_drop_takes_most_vertical_reachable_tilt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[int] = []

    async def fake_solve(
        station: object, arm: str, requests: list, exact: list[bool]
    ) -> list:
        per = len(requests) // (len(TILTS_DEG["top"]) * 2)
        seen.append(per)
        answers = []
        for index in range(len(requests)):
            combo = index // per
            # The first two tilts (both jaw sides each) don't reach.
            answers.append(None if combo < 4 else [float(combo)] * 6)
        return answers

    monkeypatch.setattr(drop, "_solve", fake_solve)
    ctx = type("Ctx", (), {"station": None, "arm": "a"})()
    plan = asyncio.run(
        drop._plan_drop(cast(ArmContext, ctx), "top", np.array([0.3, 0.0, 0.05]))
    )
    assert not isinstance(plan, str)
    path, lift, tilt = plan
    assert tilt == TILTS_DEG["top"][2]
    assert len(seen) == 1  # one batch
    assert len(path) == seen[0] - 1
    assert lift == [4.0] * 6


def test_plan_drop_reports_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none_solve(
        station: object, arm: str, requests: list, exact: list[bool]
    ) -> list:
        return [None] * len(requests)

    monkeypatch.setattr(drop, "_solve", none_solve)
    ctx = type("Ctx", (), {"station": None, "arm": "a"})()
    plan = asyncio.run(
        drop._plan_drop(cast(ArmContext, ctx), "side", np.array([0.5, 0.0, 0.05]))
    )
    assert isinstance(plan, str)
    assert "no side drop" in plan


def test_table_words() -> None:
    for label in ("table", "the table", "Table top", "ground", "free spot on the desk"):
        assert drop.is_table(label), label
    for label in ("checkerboard paper", "table tennis ball", "red tape roll", ""):
        assert not drop.is_table(label), label


def test_release_height_places_after_a_pick() -> None:
    # Gripped 15 mm up: the object hangs 15 mm below the fingertips.
    assert drop.release_height_mm(None, 0.015) == 15 + drop.PLACE_CLEARANCE_MM
    # Nothing recorded: the old drop height.
    assert drop.release_height_mm(None, None) == drop.DEFAULT_DROP_HEIGHT_MM
    # Asked for explicitly: as asked.
    assert drop.release_height_mm(60, 0.015) == 60


def test_jaw_side_avoids_a_close_neighbour() -> None:
    from point_and_pick.grasp_pose import sides_by_clearance, sideways_unit

    block = np.array([0.21, 0.0, 0.015])
    left = sideways_unit(block)  # +1 side
    # A cylinder 75 mm to the +1 side: the +1 body would hit it, so -1 first.
    cylinder = block + 0.075 * left
    assert sides_by_clearance(block, 0.02, (1.0, -1.0), [cylinder]) == (-1.0, 1.0)
    # Far away: keep the preferred (camera on top) order.
    far = block + 0.3 * left
    assert sides_by_clearance(block, 0.02, (1.0, -1.0), [far]) == (1.0, -1.0)
    # A side asked for explicitly is never swapped.
    assert sides_by_clearance(block, 0.02, (1.0,), [cylinder]) == (1.0,)


def test_widen_only_after_a_centred_close_stops_short() -> None:
    from types import SimpleNamespace

    from point_and_pick.skills.base import SkillResult
    from point_and_pick.skills.grasp import _stopped_on_top

    short = SkillResult.error("move stopped_short", detail="something is in the way")
    centred = cast(GraspPlan, SimpleNamespace(strategy="centred"))
    pressed = cast(GraspPlan, SimpleNamespace(strategy="offset_and_press"))
    assert _stopped_on_top(short, centred)
    assert not _stopped_on_top(short, pressed)
    tripped = SkillResult({"error": "move stopped_short"}, is_error=True, halt=True)
    assert not _stopped_on_top(tripped, centred)
    rejected = SkillResult.error("move rejected")
    assert not _stopped_on_top(rejected, centred)
