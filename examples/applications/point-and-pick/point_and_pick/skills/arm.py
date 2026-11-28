"""What the arm skills share: the target format, move checks, plans, `locate`.

Targets: an item number from the scene memory, a label, or a box in a named
camera's image (a wrist box must be from the current wrist view). Only the wrist camera is calibrated to the robot, so a box from
the scene camera is refused until the scene camera is calibrated too; an item
or label is found in the wrist view by the vision model instead.

Plans: every motion skill runs as a dry run first (nothing moves) and returns a
`plan_id`. The real run must quote a plan that is fresh, for the same skill and
target, made while the arm stood where it stands now; each plan is used once.
This enforces "dry run, then move" in code, not only in the prompt.

Move checks follow the safety rules: tripped, faulted or interrupted means halt
(stop, a person inspects, no blind retry); anything else short of a complete,
unlimited move is an error the agent sees.
"""

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from hebbian_rua import StationClient
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import CommandResult, ResultOutcome
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.object_finder import ObjectFinder
from point_and_pick.scene_memory import SceneMemory
from point_and_pick.skills.base import SkillInput, SkillResult
from point_and_pick.station_frames import PosedFrame, grab_posed_frame, tool_pose_of
from point_and_pick.wrist_camera import WristCameraCalibration

CONTACT_SPEED_RAD_S = 0.5
"""Speed cap for every skill move (rule R3: at most 0.5 rad/s near contact)."""
PLAN_FRESH_S = 60.0
PLAN_MAX_JOINT_CHANGE_RAD = 0.02
TABLE_HEIGHT_M = 0.0
EDGE_MARGIN = 5
"""A box within this (of 1000) of the image edge is cut off."""
STRAIGHT_DOWN_PX = 20.0
"""If 5 cm of height spans fewer pixels than this at the object, the camera
looks (nearly) straight down on it."""
MAX_HALF_WIDTH_M = 0.035
"""Cap on the step from an object's near edge to its centre. A tall object seen
at a slant fills a diagonal box, which overstates its width (a 50 mm bottle's
box read as 268 px across); anything the gripper can hold is under ~70 mm."""
FRAME_ATTEMPTS = 5
HALT_OUTCOMES = {
    ResultOutcome.TRIPPED,
    ResultOutcome.FAULTED,
    ResultOutcome.INTERRUPTED,
}


class Target(SkillInput):
    """Exactly one of item, label or box (with its camera)."""

    item: int | None = Field(None, description="Item number from context_get.")
    label: str | None = Field(None, description='A description, e.g. "black bottle".')
    box: list[int] | None = Field(
        None,
        min_length=4,
        max_length=4,
        description="[ymin, xmin, ymax, xmax], 0-1000 of the image.",
    )
    camera: Literal["wrist", "scene"] | None = Field(
        None, description="Which camera's image `box` is in."
    )

    @model_validator(mode="after")
    def _exactly_one(self) -> "Target":
        given = [v for v in (self.item, self.label, self.box) if v is not None]
        if len(given) != 1:
            raise ValueError("give exactly one of item, label or box")
        if self.box is not None and self.camera is None:
            raise ValueError("a box needs its camera")
        return self

    def key(self) -> str:
        return json.dumps(self.model_dump(), sort_keys=True)


@dataclass
class Plan:
    skill: str
    target_key: str
    joints_at_plan: list[float]
    created: float
    payload: dict[str, object]


class PlanStore:
    def __init__(self) -> None:
        self._plans: dict[str, Plan] = {}

    def add(self, plan: Plan) -> str:
        plan_id = uuid.uuid4().hex[:8]
        self._plans[plan_id] = plan
        return plan_id

    def take(
        self, plan_id: str | None, skill: str, target_key: str, joints: list[float]
    ) -> Plan | str:
        """The plan if it may run now (and forget it), else why not."""
        if plan_id is None:
            return "run with dry_run=true first, then pass its plan_id"
        plan = self._plans.pop(plan_id, None)
        if plan is None:
            return "unknown or already used plan_id: make a new dry run"
        if plan.skill != skill or plan.target_key != target_key:
            return "that plan was for another skill or target: make a new dry run"
        if time.time() - plan.created > PLAN_FRESH_S:
            return f"the plan is older than {PLAN_FRESH_S:.0f} s: make a new dry run"
        moved = np.max(np.abs(np.subtract(joints, plan.joints_at_plan)))
        if moved > PLAN_MAX_JOINT_CHANGE_RAD:
            return "the arm moved since the plan: make a new dry run"
        return plan


@dataclass
class ArmContext:
    station: StationClient
    lease: Lease
    arm: str
    camera: str
    calibration: WristCameraCalibration
    finder: ObjectFinder
    memory: SceneMemory | None = None
    plans: PlanStore = field(default_factory=PlanStore)
    last_located: "tuple[float, Located] | None" = None
    """The latest `locate` result and when, for a live view to draw."""

    async def joints(self) -> list[float]:
        return list((await self.station.arm(self.arm).state()).measured_joints)

    async def kinematics(self) -> ArmKinematics:
        state = await self.station.arm(self.arm).state()
        tool = tool_pose_of(state)
        if tool is None:
            raise RuntimeError("the station reports no tool pose")
        return ArmKinematics.matching(state.measured_joints, tool)

    async def wrist_frame(self) -> PosedFrame:
        """A wrist frame taken while the arm was still, with its pose."""
        for _ in range(FRAME_ATTEMPTS):
            frame = await grab_posed_frame(self.station, self.arm, self.camera)
            if frame is not None:
                return frame
        raise RuntimeError("no still wrist frame: the arm kept moving")

    async def move(self, joints: list[float]) -> SkillResult | None:
        """Move at the capped speed; None if it completed unlimited, else the failure."""
        result = await self.lease.arm(self.arm).move_to_joints(
            joints, max_joint_speed=CONTACT_SPEED_RAD_S
        )
        return check_move(result)


def check_move(result: CommandResult) -> SkillResult | None:
    if result.outcome in HALT_OUTCOMES:
        return SkillResult(
            {
                "error": f"move {result.outcome}: stop and inspect, do not retry",
                "detail": result.detail,
            },
            is_error=True,
            halt=True,
            interrupted=result.outcome is ResultOutcome.INTERRUPTED,
        )
    if not result.completed or result.was_limited:
        return SkillResult.error(
            f"move {result.outcome}{' (limited)' if result.was_limited else ''}",
            detail=result.detail,
        )
    return None


@dataclass(frozen=True)
class Located:
    label: str
    box_px: tuple[int, int, int, int]
    box_2d: list[int]
    table_point_m: np.ndarray | None
    """The object's estimated centre on the table, robot frame; None if the
    pixel's ray doesn't reach the table."""
    frame: PosedFrame
    width_m: float | None = None
    """Across the line of sight, capped at 2 * MAX_HALF_WIDTH_M."""
    height_m: float | None = None
    """From the box's upper edge; rough (about 1 cm) and an overestimate when
    seen steeply from above."""

    @property
    def cut_off(self) -> bool:
        """The box touches the image edge: part of the object is out of view, so
        its size and position are not reliable."""
        ymin, xmin, ymax, xmax = self.box_2d
        return min(ymin, xmin) <= EDGE_MARGIN or max(ymax, xmax) >= 1000 - EDGE_MARGIN

    def summary(self) -> dict[str, object]:
        return {
            "label": self.label,
            "box_2d": self.box_2d,
            "cut_off_at_image_edge": self.cut_off,
            "table_point_mm": (
                None
                if self.table_point_m is None
                else [round(v * 1000) for v in self.table_point_m]
            ),
            "width_mm": None if self.width_m is None else round(self.width_m * 1000),
            "height_mm": None if self.height_m is None else round(self.height_m * 1000),
        }


async def locate(ctx: ArmContext, target: Target, rebox: bool = False) -> Located | str:
    """Find the target in a fresh wrist frame; the reason if it can't be found.

    With `rebox`, a second vision call tightens the box on an enlarged crop
    around it (one more call, ~3 s): for the close views before a grasp, where
    the size matters."""
    if target.camera == "scene":
        return (
            "the scene camera is not calibrated to the robot yet: "
            "give the item number or a label instead"
        )
    frame = await ctx.wrist_frame()
    height, width = frame.image_bgr.shape[:2]
    if target.box is not None:
        # The box must be from the current wrist view. The model names the
        # object at its centre and tightens the box, so later steps can find
        # it again by name.
        ymin, xmin, ymax, xmax = target.box
        centre = ((xmin + xmax) / 2000 * width, (ymin + ymax) / 2000 * height)
        answer = await ctx.finder.find(frame.image_bgr, centre)
        if answer.found is None:
            return f"nothing pickable at that box in the wrist view ({answer.reason})"
        box, label = answer.found.box_px, answer.found.label
    else:
        description = target.label
        if target.item is not None:
            item = ctx.memory.item(target.item) if ctx.memory is not None else None
            if item is None:
                return f"no item {target.item} in the scene memory"
            description = item.label
        answer = await ctx.finder.find_named(frame.image_bgr, str(description))
        if answer.found is None:
            return f"{description!r} is not in the wrist view ({answer.reason})"
        box, label = answer.found.box_px, answer.found.label
    if rebox:
        tighter = await ctx.finder.rebox(frame.image_bgr, box, label)
        if tighter.found is not None:
            box = tighter.found.box_px
    x1, y1, x2, y2 = box
    box_2d = [
        round(y1 / height * 1000),
        round(x1 / width * 1000),
        round(y2 / height * 1000),
        round(x2 / width * 1000),
    ]
    geometry = _object_geometry(ctx, frame, box)
    found = Located(label, box, box_2d, geometry[0], frame, geometry[1], geometry[2])
    ctx.last_located = (time.time(), found)
    return found


def _object_geometry(
    ctx: ArmContext, frame: PosedFrame, box: tuple[int, int, int, int]
) -> tuple[np.ndarray | None, float | None, float | None]:
    """The object's centre on the table (robot frame), its width and its height.

    The base is the side of the box towards world-down, which is not always the
    image bottom: look poses can roll the camera. So: find which way world-down
    points in the image at the box centre; walk from the centre that way to the
    box edge (the base nearest the camera); cast that pixel onto the table; then
    step half the object's width further along the line of sight, to its centre.
    Measured in the simulator: taking the box's bottom edge instead put a 160 mm
    bottle 128 mm off when the image was rolled 90 degrees.

    The height: walk from the centre the other way (world-up) to the box edge,
    and see where that pixel's line of sight passes the object's far side.
    """
    x1, y1, x2, y2 = box
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    on_table = _cast(ctx, frame, tuple(centre))
    if on_table is None:
        return None, None, None
    pixels = ctx.calibration.project_world_points(
        frame.tool, np.array([on_table, on_table + np.array([0.0, 0.0, 0.05])])
    )
    down = pixels[0] - pixels[1]  # image direction of world-down here
    if np.linalg.norm(down) < STRAIGHT_DOWN_PX:
        # Looking (nearly) straight down: world-down has no reliable image
        # direction (normalising a 2 px vector sent the base walk the wrong
        # way, 55 mm off, with a 660 mm "height"). The box centre is the
        # object's centre; the height can't be seen.
        return on_table, None, None
    down /= np.linalg.norm(down)
    base_pixel = centre + _to_box_edge(box, centre, down) * down
    origin = ctx.calibration.world_from_camera(frame.tool)[:3, 3]
    base = _cast(ctx, frame, tuple(base_pixel))
    if base is None:
        return None, None, None
    # The object's width across the line of sight, from the box's extent
    # perpendicular to world-down in the image.
    across = abs(down[1]) * (x2 - x1) + abs(down[0]) * (y2 - y1)
    focal_px = float(ctx.calibration.intrinsics.camera_matrix[0, 0])
    half_width_m = min(
        across / 2 / focal_px * float(np.linalg.norm(base - origin)), MAX_HALF_WIDTH_M
    )
    away = (base - origin) * [1.0, 1.0, 0.0]
    if np.linalg.norm(away) < 1e-6:
        return base, 2 * half_width_m, None
    away /= np.linalg.norm(away)
    centre_m = base + half_width_m * away
    top_pixel = centre - _to_box_edge(box, centre, -down) * down
    ray_origin, ray = ctx.calibration.pixel_ray_in_world(frame.tool, tuple(top_pixel))
    height = _height_where_ray_passes(ray_origin, ray, centre_m + half_width_m * away)
    return centre_m, 2 * half_width_m, height


def _to_box_edge(
    box: tuple[int, int, int, int], start: np.ndarray, direction: np.ndarray
) -> float:
    """How far from `start` along unit `direction` the box edge is, in pixels."""
    x1, y1, x2, y2 = box
    steps = [
        ((x2 if direction[0] > 0 else x1) - start[0]) / direction[0]
        if abs(direction[0]) > 1e-6
        else np.inf,
        ((y2 if direction[1] > 0 else y1) - start[1]) / direction[1]
        if abs(direction[1]) > 1e-6
        else np.inf,
    ]
    return float(min(steps))


def _height_where_ray_passes(
    origin: np.ndarray, ray: np.ndarray, foot: np.ndarray
) -> float | None:
    """Height on the vertical line through `foot` nearest to the ray."""
    up = np.array([0.0, 0.0, 1.0])
    # Closest points of two lines: foot + h*up and origin + s*ray.
    a, b, c = 1.0, float(up @ ray), float(ray @ ray)
    w = foot - origin
    denominator = a * c - b * b
    if denominator < 1e-9:
        return None
    height = (b * float(w @ ray) - c * float(w @ up)) / denominator
    return float(height) if height > 0 else None


def _cast(
    ctx: ArmContext, frame: PosedFrame, pixel: tuple[float, float]
) -> np.ndarray | None:
    """Where a pixel's line of sight meets the table, or None if it doesn't."""
    origin, direction = ctx.calibration.pixel_ray_in_world(frame.tool, pixel)
    if direction[2] >= -1e-6:
        return None
    return origin + (TABLE_HEIGHT_M - origin[2]) / direction[2] * direction
