"""Survey the workspace with the wrist camera alone, and remember what is where.

Without a scene camera, the wrist camera surveys: from a fixed survey pose
(tool high and close to the base, camera tilted down at the table, image
upright) the base alone turns through the front half (SWEEP_DEG), a still
photo is taken at each turn, and all the photos go to the vision model in one
call. It lists each object once, in the view that shows it best. For each
object the survey keeps its label, the turn and box it was seen at, a rough
table position, and the exact base angle that brings it to the centre of the
wrist image (`look.pan_to_face`), so finding it later is one base turn.

Turning only the base at a high pose keeps the tool close to the robot: it
never reaches toward anyone in front of it, and it can't touch the table.
The survey pose is found once with the station's pose check and kept in
calibration/survey_pose.json (delete the file to choose it again).
"""

import json
import math
import time
import uuid
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PosePreviewCandidate,
    PreviewPose,
    ProjectedPoseOutcome,
)
from point_and_pick.arm_config import (
    ArmProfileConfig,
    config_path_for,
    mode_for_camera,
)
from point_and_pick.camera_intrinsics import project_points
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.object_finder import ViewObject
from point_and_pick.rigid_transforms import invert
from point_and_pick.scene_camera import FIXED_POSE
from point_and_pick.shared_context import ContextItem
from point_and_pick.skills.arm import (
    TRAVEL_SPEED_RAD_S,
    ArmContext,
    object_geometry,
    same_thing,
)
from point_and_pick.skills.base import SkillResult
from point_and_pick.skills.look import pan_to_face
from point_and_pick.station_frames import PosedFrame

SURVEY_FILE = Path(__file__).resolve().parents[1] / "calibration" / "survey_pose.json"


def survey_file_for(camera: str) -> Path:
    """Keep real-arm (`wrist`) and simulator (`sim_wrist`) survey poses separate,
    since real calibrated joint limits can differ from the simulator's URDF."""
    if camera == "wrist":
        return SURVEY_FILE
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in camera)
    return SURVEY_FILE.with_name(f"survey_pose_{safe}.json")


def _within_urdf_limits(kinematics: ArmKinematics, joints: list[float]) -> bool:
    if len(joints) != len(kinematics.lower):
        return False
    arr = np.asarray(joints, float)
    return bool(np.all(arr >= kinematics.lower) and np.all(arr <= kinematics.upper))


SWEEP_DEG = (-80.0, -40.0, 0.0, 40.0, 80.0)
"""Base turns for the survey photos (+ = the robot's left). The wrist camera
sees ~66 deg across, so these overlap by about 25 deg and cover the front 180."""
PAN = 0
PAN_AXIS_XY_M = np.array([0.0388, 0.0])
SURVEY_STALE_S = 300.0
"""An older survey is redone before it is trusted to find something."""
PATH_MIN_Z_M = 0.05
"""The move to the survey pose must keep the fingertips this high."""
AT_POSE_RAD = 0.015
"""Skip commanding a move to the observe pose when every joint is already this close."""

# Survey pose search: tool this far out from the pan axis and this high,
# aimed at a point this far out on the table.
REACH_M = (0.08, 0.12, 0.16)
HEIGHT_M = (0.22, 0.26, 0.30)
AIM_AT_M = (0.30, 0.38, 0.46)
JAW_YAWS_RAD = (0.0, math.pi / 2, -math.pi / 2, math.pi)
MIN_SURVEY_HEIGHT_M = 0.16
UPRIGHT_MIN = 0.7
"""Image-down, flattened onto the table, must point back at the base within
about 45 deg (1 = exactly), so the image's bottom is the robot's side."""


@dataclass(frozen=True)
class WorkspaceItem:
    label: str
    turn_deg: float
    """The base turn of the view it was seen in (+ = the robot's left)."""
    box_px: tuple[int, int, int, int]
    table_mm: list[int] | None
    """Rough position on the table (wrist camera from the survey pose, ~3 cm)."""
    face_joints: list[float] | None
    """The survey pose turned so it sits at the wrist image's horizontal centre."""
    angle_deg: float | None = None
    """The observe-pose turn of `face_joints` (+ = the robot's left)."""


@dataclass
class Survey:
    taken_unix_s: float
    survey_joints: list[float]
    items: list[WorkspaceItem] = field(default_factory=list)
    frames: list[tuple[float, PosedFrame]] = field(default_factory=list)
    """(turn in degrees, still photo) per view."""
    model_seconds: float = 0.0

    @property
    def age_s(self) -> float:
        return time.time() - self.taken_unix_s

    def best_match(self, description: str) -> WorkspaceItem | None:
        """The listed item that is `description` (colour-aware), if any."""
        matches = [item for item in self.items if same_thing(item.label, description)]
        return matches[0] if matches else None

    def summary(self) -> list[dict[str, object]]:
        return [
            {
                "label": item.label,
                "seen_at_turn_deg": round(item.turn_deg),
                "table_mm": item.table_mm,
                "can_face": item.face_joints is not None,
            }
            for item in self.items
        ]


def heading_of(kinematics: ArmKinematics, joints: list[float]) -> float:
    """Direction of the tool from the pan axis, radians (+ = the robot's left)."""
    x, y = kinematics.world_from_tool(joints)[:2, 3]
    return math.atan2(y - PAN_AXIS_XY_M[1], x - PAN_AXIS_XY_M[0])


def with_turn(
    kinematics: ArmKinematics, survey: list[float], turn_deg: float
) -> list[float] | None:
    """The survey pose with only the pan changed so the tool points `turn_deg`
    from straight ahead; None if that's past the pan's limits."""
    want = math.radians(turn_deg)
    low, high = kinematics.lower[PAN] + 0.01, kinematics.upper[PAN] - 0.01

    def error(pan: float) -> float:
        trial = list(survey)
        trial[PAN] = pan
        # No wrapping: within the pan's +-110 deg the heading stays inside
        # +-180, and wrapping made the ends look alike (+-80 deg "failed").
        return heading_of(kinematics, trial) - want

    a, b = low, high
    fa, fb = error(a), error(b)
    if fa == 0 or fb == 0 or (fa > 0) == (fb > 0):
        return None
    for _ in range(50):
        mid = (a + b) / 2
        fm = error(mid)
        if (fm > 0) == (fa > 0):
            a, fa = mid, fm
        else:
            b = mid
    result = list(survey)
    result[PAN] = (a + b) / 2
    return result


async def survey_pose(ctx: ArmContext, *, refresh: bool = False) -> list[float] | str:
    """The survey pose's joints (straight ahead), from the mode config or found now."""
    kinematics = await ctx.kinematics()
    mode = mode_for_camera(ctx.camera)
    cfg_path = config_path_for(mode)
    legacy_path = survey_file_for(ctx.camera)
    if not refresh:
        saved = _load_saved_survey(cfg_path, legacy_path)
        if saved is not None and (
            mode != "sim" or _within_urdf_limits(kinematics, saved)
        ):
            return saved
    candidates, details = [], {}
    for reach, height, aim_x, yaw in product(REACH_M, HEIGHT_M, AIM_AT_M, JAW_YAWS_RAD):
        position = np.array([PAN_AXIS_XY_M[0] + reach, 0.0, height])
        aim = np.array([aim_x, 0.0, 0.0]) - position
        aim /= np.linalg.norm(aim)
        candidate_id = str(uuid.uuid4())
        candidates.append(
            PosePreviewCandidate(
                id=candidate_id,
                pose=PreviewPose(
                    position=[float(v) for v in position],
                    orientation=GraspOrientation(
                        approach=ApproachDirection([float(v) for v in aim]),
                        jaw_yaw_radians=yaw,
                    ),
                ),
            )
        )
        details[candidate_id] = np.array([aim_x, 0.0, 0.0])
    results = (await ctx.station.arm(ctx.arm).preview_poses(candidates)).results
    best: tuple[float, list[float]] | None = None
    for result in results:
        if result.answer.status != "projected":
            continue
        outcome = result.answer.projection.outcome
        if not isinstance(outcome, ProjectedPoseOutcome):
            continue
        joints = list(outcome.pose.joints)
        if kinematics.world_from_tool(joints)[2, 3] < MIN_SURVEY_HEIGHT_M:
            continue
        # The station solves these only approximately and leaves the image
        # rolled anywhere (upside down to sideways): choose the wrist roll
        # that makes it upright, keeping the aimed-at point in view.
        upright = _upright_roll(ctx, kinematics, joints, details[result.id])
        if upright is None:
            continue
        score, joints = upright
        if best is None or score < best[0]:
            best = (score, joints)
    if best is None:
        return "no reachable high pose looks down at the table with an upright image"
    joints = best[1]
    straight = with_turn(kinematics, joints, 0.0) or joints
    _save_survey(cfg_path, legacy_path, straight)
    return straight


def _load_saved_survey(cfg_path: Path, legacy_path: Path) -> list[float] | None:
    if cfg_path.exists():
        cfg = ArmProfileConfig.load(cfg_path)
        if cfg.survey_pose is not None:
            return cfg.survey_pose
    if legacy_path.exists():
        return [float(v) for v in json.loads(legacy_path.read_text())["joints"]]
    return None


def _save_survey(cfg_path: Path, legacy_path: Path, joints: list[float]) -> None:
    if cfg_path.exists():
        cfg = ArmProfileConfig.load(cfg_path)
        cfg.survey_pose = [float(v) for v in joints]
        cfg.save(cfg_path)
        return
    legacy_path.parent.mkdir(exist_ok=True)
    legacy_path.write_text(json.dumps({"joints": joints}, indent=2))


async def go_observe(ctx: ArmContext, angle_deg: float) -> SkillResult | None:
    """Go to the observe pose turned to `angle_deg` (+ = the robot's left):
    the observe pose with only the shoulder pan changed. None when there."""
    kinematics = await ctx.kinematics()
    for attempt in range(2):
        survey = await survey_pose(ctx, refresh=attempt == 1)
        if isinstance(survey, str):
            return SkillResult.error(survey)
        target = with_turn(kinematics, survey, angle_deg)
        if target is None:
            return SkillResult.error(
                f"a {angle_deg:+.0f} deg turn is past the base's limits"
            )
        failed = await ctx.clear_of_table()
        if failed is not None:
            return failed
        current = np.array(await ctx.joints())
        if float(np.max(np.abs(current - np.array(target)))) <= AT_POSE_RAD:
            return None
        lowest = min(
            float(
                kinematics.world_from_tool(
                    current + k / 30 * (np.array(target) - current)
                )[2, 3]
            )
            for k in range(31)
        )
        if lowest < PATH_MIN_Z_M:
            return SkillResult.error(
                f"the way up would take the fingertips to {lowest * 1000:.0f} mm",
                hint="raise the arm first",
            )
        moved = await ctx.travel(target)
        if (
            moved is not None
            and attempt == 0
            and "invalid_target" in moved.text
            and "is outside" in moved.text
        ):
            continue
        return moved
    return None


async def go_high(ctx: ArmContext, keep_turn: bool = True) -> SkillResult | None:
    """Go to the observe pose; with `keep_turn`, at the base's current turn,
    else straight ahead."""
    angle = 0.0
    if keep_turn:
        kinematics = await ctx.kinematics()
        angle = math.degrees(heading_of(kinematics, await ctx.joints()))
        limit = math.degrees(min(-kinematics.lower[PAN], kinematics.upper[PAN])) - 5
        angle = max(-limit, min(limit, angle))
    return await go_observe(ctx, angle)


async def sweep(ctx: ArmContext) -> Survey | SkillResult:
    """Survey the front half: base turns at the survey pose, one photo each,
    one vision-model call for all of them."""
    survey = await survey_pose(ctx)
    if isinstance(survey, str):
        return SkillResult.error(survey)
    failed = await go_high(ctx, keep_turn=True)
    if failed is not None:
        return failed
    kinematics = await ctx.kinematics()
    views: list[tuple[float, list[float], PosedFrame]] = []
    for turn in SWEEP_DEG:
        joints = with_turn(kinematics, survey, turn)
        if joints is None:
            continue
        failed = await ctx.move(joints, max_speed_rad_s=TRAVEL_SPEED_RAD_S)
        if failed is not None:
            return failed
        views.append((turn, joints, await ctx.wrist_frame()))
    if not views:
        return SkillResult.error("no survey turn is within the base's limits")
    objects, seconds = await ctx.finder.list_views(
        [
            (f"Turned {turn:+.0f} deg (+ = robot's left).", frame.image_bgr)
            for turn, _, frame in views
        ]
    )
    result = Survey(time.time(), list(survey), model_seconds=seconds)
    result.frames = [(turn, frame) for turn, _, frame in views]
    for found in objects:
        result.items.append(_item(ctx, kinematics, views[found.view], found))
    # End facing straight ahead, ready for the next request.
    straight = with_turn(kinematics, survey, 0.0)
    if straight is not None:
        failed = await ctx.move(straight, max_speed_rad_s=TRAVEL_SPEED_RAD_S)
        if failed is not None:
            return failed
    ctx.workspace = result
    shared = getattr(ctx, "shared", None)
    if shared is not None:
        shared.update(
            "wrist",
            [
                ContextItem(
                    item.label,
                    item.angle_deg,
                    "wrist",
                    result.taken_unix_s,
                    item.table_mm,
                )
                for item in result.items
                if item.angle_deg is not None
            ],
        )
    return result


def _item(
    ctx: ArmContext,
    kinematics: ArmKinematics,
    view: tuple[float, list[float], PosedFrame],
    found: ViewObject,
) -> WorkspaceItem:
    turn, joints, frame = view
    point, _, height = object_geometry(
        ctx.calibration, frame.tool, found.box_px, frame.image_bgr
    )
    face = None
    table_mm = None
    if point is not None:
        table_mm = [round(v * 1000) for v in point[:2]]
        aim = np.array([point[0], point[1], (height or 0.04) / 2])
        face = pan_to_face(ctx.calibration, kinematics, joints, aim)
    angle = None if face is None else math.degrees(heading_of(kinematics, face))
    return WorkspaceItem(found.label, turn, found.box_px, table_mm, face, angle)


ROLL = 4
SURVEY_TILT_DEG = 55.0
MIN_TILT_DEG = 35.0
MAX_TILT_DEG = 75.0
ROLL_STEP_RAD = math.radians(2)


def _upright_roll(
    ctx: ArmContext, kinematics: ArmKinematics, joints: list[float], target: np.ndarray
) -> tuple[float, list[float]] | None:
    """(score, joints with the wrist roll that makes the image most upright),
    if that is upright enough with `target` in view; lower scores are better
    (target near the image centre, tool high)."""
    width = ctx.calibration.intrinsics.image_width
    height = ctx.calibration.intrinsics.image_height
    best: tuple[float, float, list[float]] | None = None  # (uprightness, score, joints)
    low, high = kinematics.lower[ROLL] + 0.01, kinematics.upper[ROLL] - 0.01
    for roll in np.arange(low, high, ROLL_STEP_RAD):
        trial = list(joints)
        trial[ROLL] = float(roll)
        tool = kinematics.world_from_tool(trial)
        world_from_camera = tool @ ctx.calibration.tool_from_camera
        # Upright for a table survey: the bottom of the image towards the
        # robot, the top away (image-down, flattened onto the table, points
        # back at the base). Looking steeply down, image-down is nearly
        # horizontal, so "points at the floor" can't measure it.
        down_xy = world_from_camera[:2, 1]
        norm = float(np.linalg.norm(down_xy))
        if norm < 1e-6:
            continue
        toward_base = PAN_AXIS_XY_M - target[:2]
        toward_base /= float(np.linalg.norm(toward_base))
        uprightness = float(down_xy @ toward_base) / norm
        camera_from_world = invert(world_from_camera)
        if (camera_from_world @ np.append(target, 1.0))[2] <= 0:
            continue
        u, v = project_points(
            ctx.calibration.intrinsics, camera_from_world, np.array([target])
        )[0]
        if not (0.1 * width <= u <= 0.9 * width and 0.1 * height <= v <= 0.9 * height):
            continue
        # A survey wants to see across the table: prefer the optical axis
        # about SURVEY_TILT_DEG below horizontal (looking straight down from
        # 17 cm it saw a 20 x 13 cm patch).
        tilt = math.degrees(math.asin(float(np.clip(-world_from_camera[2, 2], -1, 1))))
        if not MIN_TILT_DEG <= tilt <= MAX_TILT_DEG:
            continue
        score = (
            math.hypot(u / width - 0.5, v / height - 0.5)
            - 0.5 * float(tool[2, 3])
            + 0.01 * abs(tilt - SURVEY_TILT_DEG)
        )
        if best is None or uprightness > best[0]:
            best = (uprightness, score, trial)
    if best is None or best[0] < UPRIGHT_MIN:
        return None
    return best[1], best[2]


async def scene_items(ctx: ArmContext) -> list[ContextItem] | str:
    """What the scene camera sees now, each as the observe-pose angle that
    would centre it in the wrist image (one vision-model call)."""
    if ctx.scene is None:
        return "no scene camera calibrated to the robot"
    survey = await survey_pose(ctx)
    if isinstance(survey, str):
        return survey
    image = ctx.scene.latest()
    objects, _ = await ctx.finder.list_views([("The scene camera's view.", image)])
    kinematics = await ctx.kinematics()
    now = time.time()
    items = []
    for found in objects:
        point, _, height = object_geometry(
            ctx.scene.camera.calibration, FIXED_POSE, found.box_px, image
        )
        if point is None:
            continue
        aim = np.array([point[0], point[1], (height or 0.04) / 2])
        face = pan_to_face(ctx.calibration, kinematics, survey, aim)
        if face is None:
            continue
        items.append(
            ContextItem(
                found.label,
                math.degrees(heading_of(kinematics, face)),
                "scene",
                now,
                [round(v * 1000) for v in point[:2]],
            )
        )
    return items
