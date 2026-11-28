"""The overview pose: wrist camera raised, tilted up a little, facing a heading.

Used by `overview_n_turn` to look for something the wrist camera can't see
from where it is. FIRST VERSION, TO TUNE ON THE REAL ARM: every number that
shapes the pose is a constant below.

The pose is asked for in Cartesian terms (tool position and pointing
direction), and the station's inverse kinematics picks the joints, shoulder
pan included. That keeps it independent of joint sign conventions: a heading
is an angle in the robot's frame, measured from straight ahead (+X) towards
the robot's left (+Y), as usual for a right-handed frame with Z up.

Each heading tries the (radius, height) pairs in order, with the gripper rolled
both ways, in one batch preview, and keeps the first the station projects
within tolerance (or, failing that, the first it projects at all: the station
still returns real joints, and checks the move again when it runs).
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

POSITIONS_M = ((0.18, 0.22), (0.15, 0.25), (0.22, 0.18), (0.14, 0.20))
"""(distance from the base axis, height above the table), preferred first."""
TILT_UP_DEG = 10.0
"""How far above horizontal the fingers (and so the camera) point."""
JAW_YAWS_RAD = (0.0, np.pi)
"""Gripper rolls to try; 0 first. Rolling also rolls the image."""
MAX_HEADING_DEG = 100.0
"""Headings further round than this are not tried (shoulder pan is +-110 deg)."""


@dataclass(frozen=True)
class OverviewPlan:
    heading_deg: float
    joints: list[float]
    tool_position_mm: list[int]
    description: str
    within_tolerance: bool


async def plan_overview_pose(
    station: StationClient, arm: str, heading_rad: float
) -> OverviewPlan | None:
    """The overview pose facing `heading_rad`, or None if none is reachable."""
    if abs(np.degrees(heading_rad)) > MAX_HEADING_DEG:
        return None
    facing = np.array([np.cos(heading_rad), np.sin(heading_rad)])
    tilt = np.radians(TILT_UP_DEG)
    approach = [
        float(np.cos(tilt) * facing[0]),
        float(np.cos(tilt) * facing[1]),
        float(np.sin(tilt)),
    ]
    candidates, details = [], {}
    for rank, ((radius, height), yaw) in enumerate(product(POSITIONS_M, JAW_YAWS_RAD)):
        position = [float(radius * facing[0]), float(radius * facing[1]), height]
        candidate_id = str(uuid.uuid4())
        candidates.append(
            PosePreviewCandidate(
                id=candidate_id,
                pose=PreviewPose(
                    position=position,
                    orientation=GraspOrientation(
                        approach=ApproachDirection(approach), jaw_yaw_radians=yaw
                    ),
                ),
            )
        )
        details[candidate_id] = (
            rank,
            position,
            f"{radius * 100:.0f} cm out, {height * 100:.0f} cm up, "
            f"tilted {TILT_UP_DEG:.0f} deg up, roll {np.degrees(yaw):.0f} deg",
        )

    answers = (await station.arm(arm).preview_poses(candidates)).results
    best: tuple[tuple[bool, int], OverviewPlan] | None = None
    for result in answers:
        if result.answer.status != "projected":
            continue
        outcome = result.answer.projection.outcome
        if not isinstance(outcome, ProjectedPoseOutcome):
            continue
        rank, position, description = details[result.id]
        plan = OverviewPlan(
            heading_deg=float(np.degrees(heading_rad)),
            joints=list(outcome.pose.joints),
            tool_position_mm=[round(v * 1000) for v in position],
            description=description,
            within_tolerance=bool(outcome.within_tolerance),
        )
        # Within tolerance beats approximate; then the preferred order.
        order = (not plan.within_tolerance, rank)
        if best is None or order < best[0]:
            best = (order, plan)
    return None if best is None else best[1]
