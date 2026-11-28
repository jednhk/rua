"""`context_get`: what is on the table and what the person seems to be doing.

Read only; nothing moves. Answers from the scene memory, which the background
listings keep up to date (see `scene_watcher`). With `fresh`, it asks for a new
listing first and waits for it (10-15 s).

Directions are reliable, distances are not, so items carry a side and a
bearing from the scene camera, not positions.

On the arm, each item's side is also given from the robot's point of view
(`robot_side`), worked out here rather than left to the agent: the scene
camera usually faces the robot, so its left is the robot's right, and an
agent reading a plain "side": "right" for the yellow tin (on the robot's
left) would turn the arm the wrong way. The camera's own fields are named
`camera_side` and `camera_bearing_deg` there. With the scene camera
calibrated to the robot, `robot_bearing_deg` is the item's direction from the
shoulder-pan axis, in `overview_n_turn`'s convention (+ = the robot's right).
"""

import asyncio
import math
import time

from pydantic import Field

from point_and_pick.grasp_pose import PAN_AXIS_XY_M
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
        "What objects are on the table (number, label, robot_side: which side of "
        "the robot it is on, already converted from the scene camera's view; "
        "how long ago each was seen, whether it is on screen now), "
        "what the person seems to be doing and may want next, the relations "
        "between items, and recent events. Nothing moves."
    )
    input_model = ContextGetInput

    def __init__(
        self,
        watcher: SceneWatcher,
        view: str = "",
        calibrated: SceneCamera | None = None,
        faces_robot: bool | None = None,
    ) -> None:
        """`view`: how the scene camera sits, told to the agent with every answer.
        `faces_robot`: True if the camera looks back at the robot (its left is
        the robot's right), False if it looks the same way as the robot, None
        with no robot (sides stay the camera's, as on the laptop)."""
        self._watcher = watcher
        self._view = view
        self._calibrated = calibrated
        self._faces_robot = faces_robot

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
        context = scene_context(
            self._watcher.memory, time.time(), self._calibrated, self._faces_robot
        )
        return {**context, "camera_view": self._view} if self._view else context


def scene_context(
    memory: SceneMemory,
    now: float,
    calibrated: SceneCamera | None = None,
    faces_robot: bool | None = None,
) -> dict[str, object]:
    """With a scene camera calibrated to the robot, each item also gets
    `table_mm`, from its latest box (no model call). With `faces_robot` set
    (on the arm), sides are given from the robot's point of view too."""
    on_screen = {item.number for item in memory.visible()}
    items = []
    for item in memory.current(now):
        camera = {"side": item.side(), "bearing_deg": round(item.bearing_deg)}
        where = _table_mm(item.box_px, calibrated)
        if faces_robot is not None:
            camera = {
                "camera_side": camera["side"],
                "camera_bearing_deg": camera["bearing_deg"],
                **_robot_direction(item.side(), faces_robot, where.get("table_mm")),
            }
        items.append(
            {
                "item": item.number,
                "label": item.label,
                **camera,
                "seen_s_ago": round(now - item.last_seen),
                "on_screen": item.number in on_screen,
                **where,
            }
        )
    activity = memory.activity
    events = memory.context(now).splitlines()
    if faces_robot:
        # The memory orders items in the camera's view, which is mirrored.
        events = [
            line.replace("Left to right: ", "From the robot's right to its left: ", 1)
            for line in events
        ]
    return {
        "items": items,
        "activity": activity[0] if activity else "",
        "likely_next": activity[1] if activity else "",
        "relations": [line for line in memory.relations(now) if " is between " in line],
        "recent_events": events,
        "listing_age_s": (
            None if memory.last_listing is None else round(now - memory.last_listing)
        ),
    }


def _robot_direction(
    camera_side: str, faces_robot: bool, table_mm: list[int] | None
) -> dict[str, object]:
    """The item's side (and bearing, if placed on the table) as the robot sees it."""
    if table_mm is not None:
        # From the pan axis; + = the robot's right (robot y points left).
        bearing = -math.degrees(
            math.atan2(
                table_mm[1] / 1000 - PAN_AXIS_XY_M[1],
                table_mm[0] / 1000 - PAN_AXIS_XY_M[0],
            )
        )
        side = "right" if bearing > 10 else "left" if bearing < -10 else "ahead"
        return {"robot_side": side, "robot_bearing_deg": round(bearing)}
    if camera_side == "ahead" or not faces_robot:
        return {"robot_side": camera_side}
    return {"robot_side": "left" if camera_side == "right" else "right"}


def _table_mm(
    box_px: tuple[int, int, int, int], calibrated: SceneCamera | None
) -> dict[str, list[int]]:
    if calibrated is None:
        return {}
    point, _, _ = object_geometry(calibrated.calibration, FIXED_POSE, box_px)
    return {} if point is None else {"table_mm": [round(v * 1000) for v in point[:2]]}
