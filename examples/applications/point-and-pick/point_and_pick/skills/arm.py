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
    """Where the box's bottom centre meets the table, robot frame; None if the
    pixel's ray doesn't reach the table."""
    frame: PosedFrame

    def summary(self) -> dict[str, object]:
        return {
            "label": self.label,
            "box_2d": self.box_2d,
            "table_point_mm": (
                None
                if self.table_point_m is None
                else [round(v * 1000) for v in self.table_point_m]
            ),
        }


async def locate(ctx: ArmContext, target: Target) -> Located | str:
    """Find the target in a fresh wrist frame; the reason if it can't be found."""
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
    x1, y1, x2, y2 = box
    box_2d = [
        round(y1 / height * 1000),
        round(x1 / width * 1000),
        round(y2 / height * 1000),
        round(x2 / width * 1000),
    ]
    return Located(label, box, box_2d, _table_point(ctx, frame, box), frame)


def _table_point(
    ctx: ArmContext, frame: PosedFrame, box: tuple[int, int, int, int]
) -> np.ndarray | None:
    # The bottom centre of the box is where the object meets the table.
    x1, _, x2, y2 = box
    origin, direction = ctx.calibration.pixel_ray_in_world(
        frame.tool, ((x1 + x2) / 2, y2)
    )
    if direction[2] >= -1e-6:
        return None
    distance = (TABLE_HEIGHT_M - origin[2]) / direction[2]
    return origin + distance * direction
