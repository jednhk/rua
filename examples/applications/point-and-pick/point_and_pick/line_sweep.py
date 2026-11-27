"""Plan camera stops along a pointing line, to search it for the pointed object.

Two planners:

- `plan_gaze_sweep` (preferred): the arm stays where it is and only turns the
  camera (shoulder pan and wrist flex) to look at points along the line. The
  line need not pass anywhere near the arm. No stop moves the tool towards the
  person, so the whole line from just past the fingertip can be searched.
- `plan_sweep` (fallback): for points the camera can't turn to see, the arm
  moves to a station-checked look pose near each point (`plan_look_pose`).

Both stop where the line enters the table.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from hebbian_rua import StationClient
from point_and_pick.camera_aim import PAN, WRIST_FLEX, AimLimits, CameraAimer
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.look_pose import LookPlan, plan_look_pose, target_pixel
from point_and_pick.pointing import Ray
from point_and_pick.wrist_camera import WristCameraCalibration

SWEEP_END_M = 1.20
TABLE_HEIGHT_M = 0.0
MAX_STOPS = 6

GAZE_START_M = 0.05
GAZE_SAMPLES = 12
GAZE_LIMITS = AimLimits(pan=np.radians(100), wrist_flex=np.radians(70), step=np.pi)
"""How far the camera may turn from where it saw the hand; the station's own
joint limits and self-collision checks still apply to every move."""
MIN_GAZE_CHANGE_RAD = np.radians(4)
"""Stops closer together than this in both pan and wrist flex are dropped."""
IMAGE_MARGIN = 0.15
TABLE_EXTENSION_M = 0.15
"""Past where the line meets the table, keep looking this far along the table in
the same direction: people tend to point short, and objects stand above the table."""
TABLE_EXTENSION_SAMPLES = 3

TRAVEL_START_M = 0.30
"""ROBOT-SAFETY: travelling stops never look nearer than this to the fingertip."""
TRAVEL_STEP_M = 0.06
MIN_TOOL_DISTANCE_FROM_HAND_M = 0.30
"""ROBOT-SAFETY: no travelling stop may put the tool nearer than this to the fingertip."""


@dataclass(frozen=True)
class SweepStop:
    distance_m: float
    """How far along the line from the fingertip."""
    point_m: np.ndarray
    plan: LookPlan


def line_length(ray: Ray) -> float:
    """How far the line runs before it meets the table, capped at SWEEP_END_M."""
    if ray.direction[2] < -1e-6:
        to_table = (TABLE_HEIGHT_M - ray.origin[2]) / ray.direction[2]
        if 0 < to_table < SWEEP_END_M:
            return float(to_table)
    return SWEEP_END_M


def plan_gaze_sweep(
    kinematics: ArmKinematics,
    calibration: WristCameraCalibration,
    ray: Ray,
    current_joints: np.ndarray,
) -> list[SweepStop]:
    """Stops that only turn the camera (pan, wrist flex) from `current_joints`."""
    current = np.asarray(current_joints, dtype=np.float64)
    aimer = CameraAimer(calibration, kinematics, current, GAZE_LIMITS, gain=1.0)
    width = calibration.intrinsics.image_width
    height = calibration.intrinsics.image_height
    stops: list[SweepStop] = []
    for distance, point, meets_table in _gaze_samples(ray):
        joints = aimer.joints_to_aim_at(point, current)
        pixel = target_pixel(kinematics, calibration, list(joints), point)
        if pixel is None or not (
            IMAGE_MARGIN * width < pixel[0] < (1 - IMAGE_MARGIN) * width
            and IMAGE_MARGIN * height < pixel[1] < (1 - IMAGE_MARGIN) * height
        ):
            continue  # beyond how far the camera may turn
        if stops and _barely_differs(stops[-1].plan.joints, joints):
            if not meets_table:
                continue
            stops.pop()  # keep the point where the line meets the table instead
        turn = np.degrees(joints[[PAN, WRIST_FLEX]] - current[[PAN, WRIST_FLEX]])
        plan = LookPlan(
            joints=[float(v) for v in joints],
            target_m=point,
            target_pixel=pixel,
            tool_position_m=[
                float(v) for v in kinematics.world_from_tool(joints)[:3, 3]
            ],
            description=f"turning the camera (pan {turn[0]:+.0f} deg, tilt {turn[1]:+.0f} deg)",
        )
        stops.append(SweepStop(float(distance), point, plan))
    return _thin(stops)


def _gaze_samples(ray: Ray) -> Iterator[tuple[float, np.ndarray, bool]]:
    """(distance along the line, point, whether it is where the line meets the
    table); after the table hit the samples continue along the table."""
    length = line_length(ray)
    hits_table = length < SWEEP_END_M
    distances = np.linspace(GAZE_START_M, length, GAZE_SAMPLES)
    for index, distance in enumerate(distances):
        is_hit = hits_table and index == len(distances) - 1
        yield float(distance), ray.origin + distance * ray.direction, is_hit
    if not hits_table:
        return
    hit = ray.origin + length * ray.direction
    across = np.array([ray.direction[0], ray.direction[1], 0.0])
    if np.linalg.norm(across) < 1e-6:
        return  # pointing straight down: nowhere further along the table
    across /= np.linalg.norm(across)
    for step in range(1, TABLE_EXTENSION_SAMPLES + 1):
        extra = TABLE_EXTENSION_M * step / TABLE_EXTENSION_SAMPLES
        yield float(length + extra), hit + extra * across, False


async def plan_sweep(
    station: StationClient,
    arm: str,
    kinematics: ArmKinematics,
    calibration: WristCameraCalibration,
    ray: Ray,
) -> list[SweepStop]:
    """Stops that move the arm to a look pose near each point (fallback)."""
    stops: list[SweepStop] = []
    for distance in np.arange(TRAVEL_START_M, line_length(ray) + 1e-9, TRAVEL_STEP_M):
        point = ray.origin + distance * ray.direction
        plan = await plan_look_pose(station, arm, kinematics, calibration, point)
        if plan is None:
            continue
        tool = kinematics.world_from_tool(plan.joints)[:3, 3]
        if np.linalg.norm(tool - ray.origin) < MIN_TOOL_DISTANCE_FROM_HAND_M:
            continue
        stops.append(SweepStop(float(distance), point, plan))
    return _thin(stops)


def _barely_differs(previous: list[float], joints: np.ndarray) -> bool:
    change = np.abs(np.asarray(joints) - np.asarray(previous))
    return bool(
        change[PAN] < MIN_GAZE_CHANGE_RAD and change[WRIST_FLEX] < MIN_GAZE_CHANGE_RAD
    )


def _thin(stops: list[SweepStop]) -> list[SweepStop]:
    if len(stops) <= MAX_STOPS:
        return stops
    keep = sorted({round(i) for i in np.linspace(0, len(stops) - 1, MAX_STOPS)})
    return [stops[i] for i in keep]
