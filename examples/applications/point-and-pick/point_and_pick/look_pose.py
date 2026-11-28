"""Choose an arm pose whose wrist camera looks at a point on the table.

The camera looks along the fingers, so each candidate puts the tool at a hover
point (a height above the target, set back towards the base) with the fingers
aimed at the target. Pointing straight down is usually out of the SO-101's
wrist range, and the station's default near-horizontal orientation leaves the
target below the camera's narrow vertical field of view.

The candidates (hover points times gripper yaws) are sent to the station in one
batch preview. The station answers each with joint
angles that pass its own checks (inverse kinematics, joint limits, self-collision,
table guard) or refuses it. For each accepted answer, our forward kinematics
and the camera calibration predict where the target will appear in the image;
the pose that shows it closest to the image centre wins.
"""

import uuid
from dataclasses import dataclass
from itertools import product

import numpy as np

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PosePreviewCandidate,
    PreviewPose,
    ProjectedPoseOutcome,
)
from point_and_pick.camera_intrinsics import project_points
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.rigid_transforms import invert
from point_and_pick.wrist_camera import WristCameraCalibration

HEIGHTS_M = (0.10, 0.14, 0.20)
"""Tool heights above the target to try."""
SETBACKS_M = (0.06, 0.12, 0.18)
"""How far to stay back from the target, towards the base."""
JAW_YAWS_RAD = (0.0, np.pi / 2, -np.pi / 2, np.pi)
"""Rolls of the gripper about its pointing direction; this also rolls the image."""
PREFERRED_HEIGHT_M = 0.14
IMAGE_MARGIN = 0.1
"""Fraction of the image width/height the target must stay inside."""


@dataclass(frozen=True)
class LookPlan:
    joints: list[float]
    target_m: np.ndarray
    target_pixel: tuple[float, float]
    """Where the target should appear once the arm is at `joints`."""
    tool_position_m: list[float]
    description: str


async def plan_look_pose(
    station: StationClient,
    arm: str,
    kinematics: ArmKinematics,
    calibration: WristCameraCalibration,
    target_m: np.ndarray,
    *,
    joint_margin_rad: float | None = None,
) -> LookPlan | None:
    """The best pose that sees `target_m`, or None if none is reachable."""
    candidates, details = [], {}
    toward_base = -target_m[:2] / max(np.linalg.norm(target_m[:2]), 1e-6)
    for height, setback, yaw in product(HEIGHTS_M, SETBACKS_M, JAW_YAWS_RAD):
        xy = target_m[:2] + setback * toward_base
        position = np.array([xy[0], xy[1], target_m[2] + height])
        aim = (target_m - position) / np.linalg.norm(target_m - position)
        orientation = GraspOrientation(
            approach=ApproachDirection([float(v) for v in aim]), jaw_yaw_radians=yaw
        )
        candidate_id = str(uuid.uuid4())
        candidates.append(
            PosePreviewCandidate(
                id=candidate_id,
                pose=PreviewPose(
                    position=[float(v) for v in position], orientation=orientation
                ),
            )
        )
        tilt = np.degrees(np.arcsin(-aim[2]))
        details[candidate_id] = (
            [float(v) for v in position],
            height,
            f"{height * 100:.0f} cm up, {setback * 100:.0f} cm back, "
            f"aimed {tilt:.0f} deg down, yaw {np.degrees(yaw):.0f} deg",
        )

    answers = (await station.arm(arm).preview_poses(candidates)).results
    best: tuple[float, LookPlan] | None = None
    width = calibration.intrinsics.image_width
    height_px = calibration.intrinsics.image_height
    for result in answers:
        if result.answer.status != "projected":
            continue
        outcome = result.answer.projection.outcome
        # An approximate pose is fine for looking: the station still returns
        # real joints within limits, and the target pixel below is computed
        # from those joints, not from the requested pose. The move itself is
        # checked again by the station when it runs.
        if not isinstance(outcome, ProjectedPoseOutcome):
            continue
        joints = list(outcome.pose.joints)
        if joint_margin_rad is not None and (
            np.any(np.array(joints) < kinematics.lower + joint_margin_rad)
            or np.any(np.array(joints) > kinematics.upper - joint_margin_rad)
        ):
            continue
        pixel = target_pixel(kinematics, calibration, joints, target_m)
        if pixel is None:
            continue
        u, v = pixel
        if not (
            IMAGE_MARGIN * width < u < (1 - IMAGE_MARGIN) * width
            and IMAGE_MARGIN * height_px < v < (1 - IMAGE_MARGIN) * height_px
        ):
            continue
        position, height, description = details[result.id]
        off_center = np.hypot(u - width / 2, v - height_px / 2) / np.hypot(
            width, height_px
        )
        score = off_center + 0.2 * abs(height - PREFERRED_HEIGHT_M) / 0.04
        plan = LookPlan(joints, target_m, pixel, position, description)
        if best is None or score < best[0]:
            best = (score, plan)
    return None if best is None else best[1]


def target_pixel(
    kinematics: ArmKinematics,
    calibration: WristCameraCalibration,
    joints: list[float],
    target_m: np.ndarray,
) -> tuple[float, float] | None:
    """Where `target_m` appears in the image taken at `joints`, or None if behind."""
    world_from_camera = (
        kinematics.world_from_tool(joints) @ calibration.tool_from_camera
    )
    camera_from_world = invert(world_from_camera)
    depth = (camera_from_world @ np.append(target_m, 1.0))[2]
    if depth <= 0.05:
        return None  # behind or too close to the camera
    u, v = project_points(
        calibration.intrinsics, camera_from_world, np.array([target_m])
    )[0]
    return float(u), float(v)
