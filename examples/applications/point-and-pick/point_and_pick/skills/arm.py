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
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from hebbian_rua import RobotTools, StationClient
from hebbian_rua.client.contract.station_api import (
    PosePreviewCandidate,
    PreviewPose,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import CommandResult, ResultOutcome
from point_and_pick.camera_intrinsics import fit_to_size
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.object_finder import ObjectFinder, encode_jpeg
from point_and_pick.scene_camera import (
    FIXED_POSE,
    SceneSource,
    box_centre,
)
from point_and_pick.scene_memory import SceneMemory
from point_and_pick.silhouette import object_mask
from point_and_pick.skills.base import SkillInput, SkillResult
from point_and_pick.station_frames import (
    PosedFrame,
    ToolPose,
    grab_posed_frame,
    tool_pose_of,
)
from point_and_pick.wrist_camera import WristCameraCalibration
from point_and_pick.wrist_tracker import WristTracker

OUT_OF_RANGE = re.compile(r"Joint (\d+) target \S+ rad is outside \[(\S+), (\S+)\] rad")
LIMIT_MARGIN_RAD = 0.01
NUDGE_LIMIT_RAD = 0.02
"""Largest change made to a refused target to bring a joint inside its limit."""
LOW_TOOL_M = 0.07
RISE_TO_M = 0.12
RISE_HEIGHTS_M = (RISE_TO_M, 0.10, 0.09, 0.08)
RISE_TOLERANCE_M = 0.02
"""A tool below LOW_TOOL_M first rises straight up to RISE_TO_M before a skill moves."""
WRIST_ROLL = 4
WRIST_FLEX = 3
UNFOLD_BELOW_M = 0.03
"""Below this the tool is folded at the table: un-flex the wrist before rising."""
UNFOLD_WRIST_RAD = 0.08
UNFOLD_MIN_GAIN_M = 0.002
UNFOLD_SPEED_RAD_S = 0.25
ROLL_FIRST_RAD = np.radians(30)
"""A travel move that turns wrist roll more than this rolls first, on its own."""
CONTACT_SPEED_RAD_S = 0.5
CAMERA_INTERLOCK = "A camera the lease requires is unavailable"
CAMERA_CAPTURE_TRIES = 3
TRAVEL_SPEED_RAD_S = 1.0
"""Moves with the tool high and away from objects (observe pose, hover, look,
base turns at the observe pose); everything near an object stays at the
contact speed. Under the profile's 2.5 rad/s ceiling."""
REBOX_SKIP_FRACTION = 0.25
"""Speed cap for every skill move (rule R3: at most 0.5 rad/s near contact)."""
PLAN_FRESH_S = 60.0
PLAN_MAX_JOINT_CHANGE_RAD = 0.02
TABLE_HEIGHT_M = 0.0
EDGE_MARGIN = 5
"""A box within this (of 1000) of the image edge is cut off."""
STRAIGHT_DOWN_PX = 20.0
"""If 5 cm of height spans fewer pixels than this at the object, the camera
looks (nearly) straight down on it."""
MAX_RAY_GAP_M = 0.025
"""Lines of sight from the two cameras passing further apart than this are
probably on different objects (or one box is poor)."""
MAX_VIEW_DISAGREEMENT_M = 0.04
"""A triangulated point further than this from either camera's own estimate
doesn't count."""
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
    scene: SceneSource | None = None
    """A scene camera calibrated to the robot, if there is one: scene positions
    and triangulation with the wrist camera."""
    phone_search_locked: bool = False
    """Switch the scene camera's item searches off for the whole session (the
    live dashboard sets it when the phone is disconnected)."""
    wrist_acquired: set[str] = field(default_factory=set)
    """Things the wrist camera has found: the phone isn't asked to find these
    again (user rule), but may still look for other objects."""
    motion_log: Callable[[str], None] | None = None
    last_located: "tuple[float, Located] | None" = None
    """The latest `locate` result and when, for a live view to draw."""
    shared: object | None = None
    """The context both agents share (`shared_context.SharedContext`)."""
    workspace: object | None = None
    """The latest wrist-camera survey (`workspace.Survey`): what was seen where."""
    lying_flat: dict[str, bool] = field(default_factory=dict)
    """Per label, whether the vision model said the object lies flat."""
    held_hang_m: float | None = None
    """How far the held object reaches below the fingertips (tool point), set by
    a pick: it gripped this high above the table with the object standing on
    it. A drop releases just above the surface by this much; None (nothing
    picked, or put down since) falls back to the drop's default height."""
    tracker: "WristTracker | None" = None
    """Follows the object in the wrist camera; `locate` uses its box instead
    of a vision-model call while it is confident (see wrist_tracker.py)."""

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
                lens = self.calibration.intrinsics
                image = fit_to_size(
                    frame.image_bgr, lens.image_width, lens.image_height
                )
                if image is frame.image_bgr:
                    return frame
                return replace(frame, image_bgr=image, jpeg=encode_jpeg(image))
        raise RuntimeError("no still wrist frame: the arm kept moving")

    async def clear_of_table(self) -> SkillResult | None:
        """If the tool is low, first rise straight up, keeping its orientation.

        Going anywhere from a low pose (the folded rest pose has the tool at
        table level) swings the fingers across the table: a wrist turn from
        there pushed a block into a ball that rolled away, and moves to a hover
        nudged a neighbouring cylinder. None if clear (or now clear), else the
        failure."""
        state = await self.station.arm(self.arm).state()
        if state.tool is None or state.tool.position[2] >= LOW_TOOL_M:
            return None
        if state.tool.position[2] < UNFOLD_BELOW_M:
            unfolded = await self._unflex_wrist(list(state.measured_joints))
            if unfolded is not None:
                return unfolded
            state = await self.station.arm(self.arm).state()
            if state.tool is None:
                return SkillResult.error("the station reports no tool pose")
        # Highest that reaches with the orientation kept: after a pick (tool
        # ~7 cm up, fingers tilted, 34 cm out) 12 cm didn't, and the next
        # request was refused; anything above LOW_TOOL_M is clear.
        candidates = [
            PosePreviewCandidate(
                id=str(uuid.uuid4()),
                pose=PreviewPose(
                    position=[*state.tool.position[:2], height],
                    orientation=QuaternionOrientation(
                        quaternion=list(state.tool.quaternion)
                    ),
                ),
            )
            for height in RISE_HEIGHTS_M
            if height > state.tool.position[2]
        ]
        if candidates:
            batch = await self.station.arm(self.arm).preview_poses(candidates)
            for entry in batch.results:
                if entry.answer.status != "projected":
                    continue
                outcome = entry.answer.projection.outcome
                if (
                    isinstance(outcome, ProjectedPoseOutcome)
                    and outcome.pose.position_error_meters <= RISE_TOLERANCE_M
                ):
                    return await self.move(list(outcome.pose.joints))
        return SkillResult.error(
            "the tool is low and it can't rise straight up from here",
            hint="move the arm to an open pose above the table",
        )

    async def _unflex_wrist(self, joints: list[float]) -> SkillResult | None:
        """From a folded pose with the tips at the table, turn the wrist a
        little (UNFOLD_WRIST_RAD, whichever way lifts the tips) before rising.

        In the simulator's folded rest pose the gripper rests against the
        shoulder link with the tips at the table; the straight rise then
        stalled the elbow at its effort cap and tripped on tracking error at
        any speed (0.25-0.5 rad/s). A 0.08 rad wrist turn first took the worst
        error from 0.43 to 0.04 rad; 0.2 rad swung the tips into a block 3 cm
        away. Skipped when neither direction lifts the tips UNFOLD_MIN_GAIN_M."""
        kinematics = await self.kinematics()
        base = float(kinematics.world_from_tool(joints)[2, 3])
        best: tuple[float, list[float]] | None = None
        for turn in (-UNFOLD_WRIST_RAD, UNFOLD_WRIST_RAD):
            target = list(joints)
            target[WRIST_FLEX] += turn
            # Only this joint moves; others may rest a hair outside their limits.
            inside = float(kinematics.inside_limits(target)[WRIST_FLEX])
            if abs(inside - target[WRIST_FLEX]) > 1e-9:
                continue
            gain = float(kinematics.world_from_tool(target)[2, 3]) - base
            if gain >= UNFOLD_MIN_GAIN_M and (best is None or gain > best[0]):
                best = (gain, target)
        if best is None:
            return None
        return await self.move(best[1], max_speed_rad_s=UNFOLD_SPEED_RAD_S)

    async def travel(
        self, joints: list[float], *, max_speed_rad_s: float = TRAVEL_SPEED_RAD_S
    ) -> SkillResult | None:
        """Move to a pose away from the table (hover, look): roll first if it's a big roll.

        Look poses can differ by more than half a turn of wrist roll, and in
        one combined move the roll runs alongside large shoulder and wrist
        swings (one tripped on wrist roll, blocked mid-move). Rolling alone
        keeps the fingertips nearly in place, so with the tool high it can't
        reach anything; then the rest of the move has no roll in it. Only
        rolls first when the tool is high: low down, `clear_of_table` first."""
        current = await self.joints()
        if abs(joints[WRIST_ROLL] - current[WRIST_ROLL]) > ROLL_FIRST_RAD:
            state = await self.station.arm(self.arm).state()
            if state.tool is not None and state.tool.position[2] >= LOW_TOOL_M:
                rolled = list(current)
                rolled[WRIST_ROLL] = joints[WRIST_ROLL]
                failed = await self.move(rolled, max_speed_rad_s=max_speed_rad_s)
                if failed is not None:
                    return failed
        return await self.move(joints, max_speed_rad_s=max_speed_rad_s)

    async def move(
        self, joints: list[float], *, max_speed_rad_s: float = CONTACT_SPEED_RAD_S
    ) -> SkillResult | None:
        """Move at the capped speed; None if it completed unlimited, else the failure.

        An arm can rest a hair outside a joint limit, and a target that keeps
        that joint where it is gets refused (seen: -1.74544 against -1.74533).
        The SDK doesn't publish limits, so like `joint_stream` this learns one
        from the refusal and, only if the joint is within NUDGE_LIMIT_RAD of
        it, moves that joint just inside and sends once more."""
        targets = list(joints)
        camera_refreshed = False
        result: CommandResult | None = None
        for _ in range(len(targets) + 2):
            result = await self.lease.arm(self.arm).move_to_joints(
                targets, max_joint_speed=min(max_speed_rad_s, TRAVEL_SPEED_RAD_S)
            )
            if (
                result.outcome is ResultOutcome.REJECTED
                and CAMERA_INTERLOCK in (result.detail or "")
                and not camera_refreshed
            ):
                # The station marks a required camera unavailable if it ever
                # misses a frame (e.g. while the lease starts) and clears the
                # mark only on a successful observation capture, which these
                # skills never made: every move stayed refused with the camera
                # streaming fine. Capture one (waits up to 5 s for a frame),
                # then send once more; a camera that is really down stays
                # refused.
                camera_refreshed = True
                tools = RobotTools(self.station, self.lease, self.arm, [self.camera])
                error: Exception | None = None
                for _ in range(CAMERA_CAPTURE_TRIES):
                    try:
                        await tools.capture(wait_milliseconds=5000)
                        error = None
                        break
                    except Exception as failure:
                        error = failure
                if error is not None:
                    return SkillResult.error(
                        "the wrist camera is unavailable",
                        detail=f"{type(error).__name__}: {error}",
                    )
                continue
            match = OUT_OF_RANGE.search(result.detail or "")
            if result.outcome is not ResultOutcome.REJECTED or match is None:
                return check_move(result)
            joint = int(match.group(1))
            lower, upper = float(match.group(2)), float(match.group(3))
            inside = float(
                np.clip(
                    targets[joint], lower + LIMIT_MARGIN_RAD, upper - LIMIT_MARGIN_RAD
                )
            )
            if abs(inside - targets[joint]) > NUDGE_LIMIT_RAD:
                return check_move(result)
            targets[joint] = inside
        assert result is not None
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
    triangulated_m: np.ndarray | None = None
    """The object's centre from the wrist and scene cameras together."""
    ray_gap_m: float | None = None
    """How close the two lines of sight passed: large means the two boxes are
    probably not on the same thing."""
    scene_point_m: np.ndarray | None = None
    """Where the scene camera alone put it on the table."""
    lying_flat: bool | None = None
    """Whether the vision model reported the object lies flat on the table."""

    @property
    def triangulation_agrees(self) -> bool:
        """The rays nearly meet, and where they meet is near what each camera
        says on its own. A small gap alone isn't enough: with the arm partly
        hiding the object from the scene camera, the rays met 5 mm apart but
        31 mm from the object."""
        if self.triangulated_m is None or self.ray_gap_m is None:
            return False
        if self.ray_gap_m > MAX_RAY_GAP_M:
            return False
        return all(
            point is None
            or float(np.linalg.norm(point[:2] - self.triangulated_m[:2]))
            <= MAX_VIEW_DISAGREEMENT_M
            for point in (self.table_point_m, self.scene_point_m)
        )

    @property
    def both_views_agree(self) -> bool:
        """The wrist and scene cameras put it on the table within
        MAX_VIEW_DISAGREEMENT_M of each other."""
        return (
            self.table_point_m is not None
            and self.scene_point_m is not None
            and float(np.linalg.norm(self.table_point_m[:2] - self.scene_point_m[:2]))
            <= MAX_VIEW_DISAGREEMENT_M
        )

    @property
    def best_point_m(self) -> np.ndarray | None:
        """Where it stands on the table.

        Best: the mean of the wrist and scene cameras' own estimates when they
        agree. They look from opposite sides, so their errors from the
        object's size (which push each estimate away from its camera) largely
        cancel: on a 160 mm bottle, the mean was within 8 mm in x over four
        views, where either alone was up to 21 mm off and triangulating the
        two box centres up to 27 mm (each box's centre is a different point
        on a tall object). Then the triangulated point if the views agree,
        the scene camera's (2-7 mm off in the simulator on low objects), and
        last the wrist camera's (from a low view it was once 106 mm off)."""
        if self.both_views_agree:
            assert self.table_point_m is not None
            assert self.scene_point_m is not None
            mean = (self.table_point_m + self.scene_point_m) / 2
            return np.array([mean[0], mean[1], 0.0])
        if self.triangulation_agrees:
            assert self.triangulated_m is not None
            return np.array([self.triangulated_m[0], self.triangulated_m[1], 0.0])
        if self.scene_point_m is not None:
            return self.scene_point_m
        return self.table_point_m

    @property
    def best_height_m(self) -> float | None:
        """Twice the triangulated centre's height if the views agree (it stands
        on the table), else the single-view estimate."""
        if self.triangulation_agrees:
            assert self.triangulated_m is not None
            return 2 * float(self.triangulated_m[2])
        return self.height_m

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
            **(
                {
                    "width_at_least_mm": round(2 * MAX_HALF_WIDTH_M * 1000),
                    "width_note": "not measurable from this view (it overstates "
                    "widths); judge the size from the image",
                }
                if self.width_m is not None
                and self.width_m >= 2 * MAX_HALF_WIDTH_M - 1e-6
                else {
                    "width_mm": None
                    if self.width_m is None
                    else round(self.width_m * 1000)
                }
            ),
            "height_mm": None if self.height_m is None else round(self.height_m * 1000),
            **(
                {}
                if self.triangulated_m is None or self.ray_gap_m is None
                else {
                    "triangulated_centre_mm": [
                        round(v * 1000) for v in self.triangulated_m
                    ],
                    "ray_gap_mm": round(self.ray_gap_m * 1000),
                    "triangulation_agrees": self.triangulation_agrees,
                }
            ),
        }


async def locate(ctx: ArmContext, target: Target, rebox: bool = False) -> Located | str:
    """Find the target in a fresh wrist frame; the reason if it can't be found.

    With `rebox`, a second vision call tightens the box on an enlarged crop
    around it (one more call, ~3 s): for the close views before a grasp, where
    the size matters. Once found, the wrist owns acquisition: further phone
    item searches are disabled for this context, including after a miss."""
    if target.camera == "scene":
        return (
            "the scene camera is not calibrated to the robot yet: "
            "give the item number or a label instead"
        )
    frame = await ctx.wrist_frame()
    height, width = frame.image_bgr.shape[:2]
    tracked = None
    description: str | None = None
    answer = None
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
        tracked = (
            None
            if ctx.tracker is None
            else await ctx.tracker.box_in(frame.image_bgr, str(description))
        )
        if tracked is not None:
            box, label = tracked, str(description)
        else:
            answer = await ctx.finder.find_named(frame.image_bgr, str(description))
            if answer.found is None:
                return f"{description!r} is not in the wrist view ({answer.reason})"
            box, label = answer.found.box_px, answer.found.label
    ctx.wrist_acquired.update(
        {label, description} if description is not None else {label}
    )
    # The second, zoomed box only adds detail for small boxes; one already a
    # quarter of the image or more gains little for its 3-4 s.
    large = min(box[2] - box[0], box[3] - box[1]) >= REBOX_SKIP_FRACTION * min(
        height, width
    )
    if rebox and tracked is None and not large:
        tighter = await ctx.finder.rebox(frame.image_bgr, box, label)
        if tighter.found is not None:
            box = tighter.found.box_px
    if ctx.tracker is not None and tracked is None:
        ctx.tracker.start(frame.image_bgr, box, label)
    x1, y1, x2, y2 = box
    box_2d = [
        round(y1 / height * 1000),
        round(x1 / width * 1000),
        round(y2 / height * 1000),
        round(x2 / width * 1000),
    ]
    # Lying flat or standing: the vision model says so with its box, and the
    # tracker's boxes reuse what it said for that object.
    if tracked is None and answer is not None and answer.found is not None:
        lying = answer.found.lying_flat
        if lying is not None:
            ctx.lying_flat[label] = lying
            if description is not None:
                ctx.lying_flat[description] = lying
    else:
        lying = ctx.lying_flat.get(label)
    geometry = (
        lying_geometry(ctx.calibration, frame.tool, box, frame.image_bgr)
        if lying
        else object_geometry(ctx.calibration, frame.tool, box, frame.image_bgr)
    )
    found = Located(
        label,
        box,
        box_2d,
        geometry[0],
        frame,
        geometry[1],
        geometry[2],
        lying_flat=lying,
    )
    ctx.last_located = (time.time(), found)
    return found


@dataclass(frozen=True)
class SceneSighting:
    label: str
    box_px: tuple[int, int, int, int]
    table_point_m: np.ndarray | None
    height_m: float | None
    ray: tuple[np.ndarray, np.ndarray]
    """Line of sight through the box centre, robot frame."""
    jpeg: bytes


async def find_in_scene(ctx: ArmContext, description: str) -> SceneSighting | str:
    """Box the object in the newest scene-camera frame (then tighten the box on
    a crop) and place it in the robot frame; the reason if not."""
    if ctx.phone_search_locked:
        return "phone item searches are switched off for this session"
    if any(same_thing(seen, description) for seen in ctx.wrist_acquired):
        return "the item was acquired in the wrist view; the phone isn't asked to find it again"
    if ctx.scene is None:
        return "no scene camera calibrated to the robot"
    image = ctx.scene.latest()
    answer = await ctx.finder.find_named(image, description)
    if answer.found is None:
        return f"{description!r} is not in the scene camera's view ({answer.reason})"
    # One call: a tighter box on a crop matters for sizes close up, not for
    # where a distant camera places the object.
    box = answer.found.box_px
    camera = ctx.scene.camera
    point, _, height = object_geometry(camera.calibration, FIXED_POSE, box, image)
    return SceneSighting(
        answer.found.label,
        box,
        point,
        height,
        camera.ray(box_centre(box)),
        encode_jpeg(image),
    )


def lying_geometry(
    calibration: WristCameraCalibration,
    tool: ToolPose,
    box: tuple[int, int, int, int],
    image_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float | None, float | None]:
    """Centre on the table, width and height of an object lying flat (a pen).

    `object_geometry` assumes it stands: the box's bottom edge is its base and
    the box's height its height. A pen lying along the reach then put its
    near end at the "base" and its length as a 119 mm height, and a closer
    view, seeing it at another angle, placed it 7 cm away. Lying flat, its
    middle is where the middle of its outline (else of its box) meets the
    table, and it is about as tall as it is wide."""
    x1, y1, x2, y2 = box
    centre = ((x1 + x2) / 2, (y1 + y2) / 2)
    if image_bgr is not None:
        mask = object_mask(image_bgr, box)
        if mask is not None:
            ys, xs = np.nonzero(mask)
            if len(xs):
                centre = (float(xs.mean()), float(ys.mean()))
    point = _cast(calibration, tool, centre)
    if point is None:
        return None, None, None
    origin = calibration.world_from_camera(tool)[:3, 3]
    focal_px = float(calibration.intrinsics.camera_matrix[0, 0])
    outline = None if image_bgr is None else _outline_width(image_bgr, box)
    across_px = outline if outline is not None else min(x2 - x1, y2 - y1)
    width = min(
        across_px / focal_px * float(np.linalg.norm(point - origin)),
        MAX_HALF_WIDTH_M * 2,
    )
    return point, width, width


def object_geometry(
    calibration: WristCameraCalibration,
    tool: ToolPose,
    box: tuple[int, int, int, int],
    image_bgr: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float | None, float | None]:
    """The object's centre on the table (robot frame), its width and its height,
    from its box in a camera's image taken at `tool` (a fixed scene camera:
    `scene_camera.FIXED_POSE`).

    The base is the side of the box towards world-down, which is not always the
    image bottom: look poses can roll the camera. So: find which way world-down
    points in the image at the box centre; walk from the centre that way to the
    box edge (the base nearest the camera); cast that pixel onto the table; then
    step half the object's width further along the line of sight, to its centre.
    Measured in the simulator: taking the box's bottom edge instead put a 160 mm
    bottle 128 mm off when the image was rolled 90 degrees.

    The height: walk from the centre the other way (world-up) to the box edge,
    and see where that pixel's line of sight passes the object's far side.

    With the image, the width is also read from the object's outline (the
    smaller is used): a bottle leaning across the image widens its box, and
    the box's width put a 50 mm bottle 8-14 mm too far from the camera (the
    half-width step overshot).
    """
    x1, y1, x2, y2 = box
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    on_table = _cast(calibration, tool, tuple(centre))
    if on_table is None:
        return None, None, None
    pixels = calibration.project_world_points(
        tool, np.array([on_table, on_table + np.array([0.0, 0.0, 0.05])])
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
    origin = calibration.world_from_camera(tool)[:3, 3]
    base = _cast(calibration, tool, tuple(base_pixel))
    if base is None:
        return None, None, None
    # The object's width across the line of sight, from the box's extent
    # perpendicular to world-down in the image.
    across = abs(down[1]) * (x2 - x1) + abs(down[0]) * (y2 - y1)
    if image_bgr is not None:
        outline = _outline_width(image_bgr, box)
        across = across if outline is None else min(across, outline)
    focal_px = float(calibration.intrinsics.camera_matrix[0, 0])
    half_width_m = min(
        across / 2 / focal_px * float(np.linalg.norm(base - origin)), MAX_HALF_WIDTH_M
    )
    away = (base - origin) * [1.0, 1.0, 0.0]
    if np.linalg.norm(away) < 1e-6:
        return base, 2 * half_width_m, None
    away /= np.linalg.norm(away)
    centre_m = base + half_width_m * away
    top_pixel = centre - _to_box_edge(box, centre, -down) * down
    ray_origin, ray = calibration.pixel_ray_in_world(tool, tuple(top_pixel))
    height = _height_where_ray_passes(ray_origin, ray, centre_m + half_width_m * away)
    return centre_m, 2 * half_width_m, height


def _outline_width(
    image_bgr: np.ndarray, box: tuple[int, int, int, int]
) -> float | None:
    """The object's width in pixels across its own image axis: the short side
    of the smallest rectangle around its outline. Unlike the box, it doesn't
    grow when an upright bottle leans across the image (186 px box, 113 px
    outline). None if the outline is unclear."""
    mask = object_mask(image_bgr, box)
    if mask is None:
        return None
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    _, (width, height), _ = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    return float(min(width, height)) or None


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
    calibration: WristCameraCalibration, tool: ToolPose, pixel: tuple[float, float]
) -> np.ndarray | None:
    """Where a pixel's line of sight meets the table, or None if it doesn't."""
    origin, direction = calibration.pixel_ray_in_world(tool, pixel)
    if direction[2] >= -1e-6:
        return None
    return origin + (TABLE_HEIGHT_M - origin[2]) / direction[2] * direction


_COLOURS = {
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "white",
    "black",
    "grey",
    "gray",
    "silver",
    "gold",
    "brown",
    "clear",
}
_FILLER = {"the", "a", "an", "on", "in", "of", "at", "by", "with", "near", "next", "to"}


def _words(text: str) -> set[str]:
    return {w for w in text.lower().replace(",", " ").split() if w not in _FILLER}


def same_thing(seen: str, asked: str) -> bool:
    """The vision model's label and the asked-for description name the same
    thing: equal, or sharing two words that aren't filler ("red tape roll"
    and "red tape roll on the checkerboard paper"); a one-word request needs
    only that word ("fox" and "orange fox plush"). Different colours are
    different objects: the vision model once boxed a white roll for a red one."""
    if seen.strip().lower() == asked.strip().lower():
        return True
    a, b = _words(seen), _words(asked)
    if (a & _COLOURS) and (b & _COLOURS) and not (a & b & _COLOURS):
        return False
    return bool(b) and len(a & b) >= min(2, len(b))
