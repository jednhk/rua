"""`context_get`: what is on the table and what the person seems to be doing.

Read only; nothing moves. Answers from the scene memory, which the background
listings keep up to date (see `scene_watcher`). With `fresh`, it asks for a new
listing first and waits for it (10-15 s).

Directions are reliable, distances are not, so items carry a side and a
bearing from the scene camera, not positions. Bearings are in that camera's
view: they are not robot directions until the scene camera is calibrated to
the robot.
"""

import asyncio
import time

from pydantic import Field

from point_and_pick.scene_camera import FIXED_POSE, SceneCamera
from point_and_pick.scene_memory import SceneMemory
from point_and_pick.scene_watcher import SceneWatcher
from point_and_pick.skills.arm import object_geometry
from point_and_pick.skills.base import Skill, SkillInput, SkillResult

FRESH_TIMEOUT_S = 40.0


class ContextGetInput(SkillInput):
    fresh: bool = Field(
        False,
        description="Take a new scene listing first (10-15 s). Default: use the memory.",
    )


class ContextGet(Skill[ContextGetInput]):
    name = "context_get"
    description = (
        "What objects are on the table (number, label, side and bearing from the "
        "scene camera, how long ago each was seen, whether it is on screen now), "
        "what the person seems to be doing and may want next, the relations "
        "between items, and recent events. Nothing moves."
    )
    input_model = ContextGetInput

    def __init__(
        self,
        watcher: SceneWatcher,
        view: str = "",
        calibrated: SceneCamera | None = None,
    ) -> None:
        """`view`: how the scene camera sits, told to the agent with every answer
        (for example that it faces the robot, so its left is the robot's right)."""
        self._watcher = watcher
        self._view = view
        self._calibrated = calibrated

    async def run(self, args: ContextGetInput) -> SkillResult:
        waited = False
        if args.fresh:
            done = self._watcher.listings_done
            self._watcher.request_listing()
            deadline = time.time() + FRESH_TIMEOUT_S
            while self._watcher.listings_done == done and time.time() < deadline:
                await asyncio.sleep(0.25)
            waited = self._watcher.listings_done > done
            if not waited:
                return SkillResult.error(
                    "no new listing arrived in time; answering from memory",
                    **self._context(),
                )
        return SkillResult(self._context())

    def _context(self) -> dict[str, object]:
        context = scene_context(self._watcher.memory, time.time(), self._calibrated)
        return {**context, "camera_view": self._view} if self._view else context


def scene_context(
    memory: SceneMemory, now: float, calibrated: SceneCamera | None = None
) -> dict[str, object]:
    """With a scene camera calibrated to the robot, each item also gets
    `table_mm`, from its latest box (no model call)."""
    on_screen = {item.number for item in memory.visible()}
    items = [
        {
            "item": item.number,
            "label": item.label,
            "side": item.side(),
            "bearing_deg": round(item.bearing_deg),
            "seen_s_ago": round(now - item.last_seen),
            "on_screen": item.number in on_screen,
            **_table_mm(item.box_px, calibrated),
        }
        for item in memory.current(now)
    ]
    activity = memory.activity
    return {
        "items": items,
        "activity": activity[0] if activity else "",
        "likely_next": activity[1] if activity else "",
        "relations": [line for line in memory.relations(now) if " is between " in line],
        "recent_events": memory.context(now).splitlines(),
        "listing_age_s": (
            None if memory.last_listing is None else round(now - memory.last_listing)
        ),
    }


def _table_mm(
    box_px: tuple[int, int, int, int], calibrated: SceneCamera | None
) -> dict[str, list[int]]:
    if calibrated is None:
        return {}
    point, _, _ = object_geometry(calibrated.calibration, FIXED_POSE, box_px)
    return {} if point is None else {"table_mm": [round(v * 1000) for v in point[:2]]}
