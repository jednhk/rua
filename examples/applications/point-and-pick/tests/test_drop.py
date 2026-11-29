"""track_n_drop planning: the most vertical tilt whose poses all solve wins."""

import asyncio

import numpy as np
import pytest
from point_and_pick.grasp_pose import TILTS_DEG
from point_and_pick.skills import drop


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
    plan = asyncio.run(drop._plan_drop(ctx, "top", np.array([0.3, 0.0, 0.05])))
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
    plan = asyncio.run(drop._plan_drop(ctx, "side", np.array([0.5, 0.0, 0.05])))
    assert isinstance(plan, str)
    assert "no side drop" in plan


def test_table_words() -> None:
    for label in ("table", "the table", "Table top", "ground", "free spot on the desk"):
        assert drop.is_table(label), label
    for label in ("checkerboard paper", "table tennis ball", "red tape roll", ""):
        assert not drop.is_table(label), label
