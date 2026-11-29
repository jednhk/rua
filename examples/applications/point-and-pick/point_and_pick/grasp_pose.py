"""Plan grasp poses for an object on the table: from above (top) or from the side.

What the simulator showed about the SO-101 gripper and arm:
- The arm swings in a vertical plane through the shoulder-pan axis, which is
  at x = 38.8 mm, not the world origin; aiming from the origin left objects off
  the centre line 7-11 mm short. So every pose's approach lies in the plane
  through the pan axis and that pose's own position.
- The tool point is at the very ends of the fingertips; tool +Z points from
  palm to fingertips; the jaws close along tool X
  (profiles/so101-soft-gripper-camera-assembly.toml, measured on the model).
- The fixed jaw never moves: its inner face is at tool x = +5 mm. Opening
  swings only the other jaw, in an arc that comes down from above. So the
  tool point is not the midpoint of the open jaws. For short objects, centre
  that gap over the object and let the moving jaw push it onto the fixed jaw.
  Tall objects stay beside the fixed jaw to avoid tipping them.
- A side grasp goes in past the object's centre (SIDE_DEPTH_FRACTION): the
  moving jaw must close on the far half, opposite the fixed jaw.
- The gripper stops at first contact, so it doesn't push the object across a
  gap reliably: tall objects use a slide PRESS_M past touching before closing.
- Jaws close sideways (horizontal, across the approach): that is the width the
  camera measures, since it looks along the approach, and it suits things
  standing on a table. The orientation is given to the station in full (tool Z
  = approach, tool X = sideways), because its jaw-yaw convention shifts with
  the tilt.

For each tilt (best first: most vertical for a top grasp, most level for a
side grasp) and each side for the fixed jaw, the station solves the grip pose,
then the approach from PRE_GRASP_M back (every STEP_M, so the fingers slide in
rather than swing in on a joint-space path), the press and a lift LIFT_M up,
each with its own IK, limit, self-collision and table checks.
"""

import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    PosePreviewCandidate,
    PreviewPose,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)

GraspKind = Literal["top", "side"]
GraspStrategy = Literal["centred", "offset_and_press"]

SHORT_HEIGHT_WIDTH_RATIO = 1.5
# Objects below this aspect ratio may slide onto the fixed jaw on closing.

JAWS_FLIPPED = os.environ.get("POINT_AND_PICK_JAWS_FLIPPED", "") == "1"
"""Set POINT_AND_PICK_JAWS_FLIPPED=1 for an arm whose gripper is mounted half a
turn round from the station's model relative to its wrist camera (arm
5B7B008348: the model's camera board sits at tool y = +71 mm, the calibrated
real camera at -68 mm once the jaws are made to match). The model then has
either the camera or the jaws on the wrong side; keeping the camera right keeps
the station's self-collision model true (with the jaws right, the model put
the camera mount inside the shoulder in the folded pose and refused to move),
and this flag swaps the jaws back for grasps."""

PAN_AXIS_XY_M = np.array([0.0388, 0.0])
"""Where the shoulder-pan axis meets the table, robot frame (from the model)."""
TILTS_DEG: dict[GraspKind, tuple[int, ...]] = {
    # Up to 60 deg: a tape roll ~39 cm out from the pan axis had no top
    # grasp at 40 deg or less; the most vertical reachable tilt still wins.
    "top": (0, 10, 20, 30, 40, 50, 55, 60),
    "side": (90, 80, 70, 60, 50),
}
"""Approach tilts from straight down to try, best first."""
FIXED_JAW_SIDES = (1.0, -1.0)
"""Tool X along +sideways (robot's left of the heading) or -sideways."""
FIXED_JAW_INNER_FACE_M = 0.005
JAW_CLEARANCE_M = 0.008
"""Gap left between the object and the fixed jaw on the way in."""
SIDE_DEPTH_FRACTION = 0.6
SIDE_DEPTH_MIN_M = 0.008
"""A side grasp puts the fingertips this share of the half width past the
object's centre (horizontally, along the heading), and at least the minimum.
With the tips at the centre the moving jaw met a 50 mm bottle behind its
centre, pushing it forward, about 50 degrees off opposing the fixed jaw, and
on the lift it squeezed out past the tips; 8-22 mm deeper held it (MuJoCo,
same plan, object moved back)."""
PRESS_M = 0.004
"""How far past touching the fixed jaw is pressed against the object."""
CLOSED_GAP_M = 0.010
GAP_PER_RAD_M = 0.081
"""Jaw gap near the fingertips: about 10 mm closed, plus this per radian."""
OPEN_ANGLE_RAD = float(os.environ.get("POINT_AND_PICK_GRIPPER_RANGE_RAD", "1.5"))
"""Jaw travel from closed to fully open (opening 0 to 1), in radians. The
simulator's profile has 1.5; arm 5B7B008348 runs -0.121 to -2.026 rad, so
POINT_AND_PICK_GRIPPER_RANGE_RAD=1.905 there. With 1.5 on that arm every
opening was ~27% wider than planned, and a "centred" gap sat 6-8 mm towards
the moving jaw."""


def configure_gripper(*, jaws_flipped: bool, open_angle_rad: float) -> None:
    """Apply runtime gripper geometry for the active arm (simulator vs real)."""
    global JAWS_FLIPPED, OPEN_ANGLE_RAD
    JAWS_FLIPPED = jaws_flipped
    OPEN_ANGLE_RAD = open_angle_rad


OPEN_MARGIN_M = 0.012
"""Room left on the moving jaw's side on the way in."""
MIN_OPENING = 0.3
TRANSIT_UP_M = 0.08
PRE_GRASP_M = 0.08
STEP_M = 0.02
LIFT_M = 0.06
PREVIEW_BATCH = 256
"""Poses per preview request (256 covers all 8 tilts x 2 jaw sides x 8 waypoints in one station batch)."""
EXACT_WITHIN_M = 0.045
"""Approach points closer than this to the grip pose must be solved exactly;
the pre-grasp point may be a little off."""
MAX_POSITION_ERROR_M = 0.003
MAX_ORIENTATION_ERROR_RAD = np.radians(3)
LOOSE_POSITION_ERROR_M = 0.01
LOOSE_ORIENTATION_ERROR_RAD = np.radians(5)


@dataclass(frozen=True)
class GraspPlan:
    kind: GraspKind
    strategy: GraspStrategy
    # Full measured height, distinct from the height where fingers close.
    object_height_m: float | None
    grip_m: np.ndarray
    """Tool point accounting for the open jaw midpoint or the fixed jaw's edge."""
    object_m: np.ndarray
    """The object's centre at the height the fingers close."""
    tilt_deg: int
    fixed_jaw_side: float
    transit: list[float]
    """Joints TRANSIT_UP_M above the pre-grasp pose, in the grasp orientation,
    if the arm reaches there (else the pre-grasp pose): the wrist turns up
    here, clear of things nearby (turning on the way down to a side grasp hit
    a 160 mm bottle)."""
    path: list[list[float]]
    """Joints from the pre-grasp pose to the grip pose, every STEP_M."""
    press: list[float] | None
    """Fixed-jaw press pose; absent for a centred close."""
    lift: list[float]
    """Joints LIFT_M straight up from the closing pose."""
    retreat: list[float] | None
    """Joints PRE_GRASP_M back along the approach from the lift pose, if
    reachable: where to go after a miss or a slip, so the next move doesn't
    start beside the object (one swept through a bottle's top from there)."""
    pre_grasp_m: np.ndarray
    opening: float
    """How far to open (0-1): enough for the object, no more."""

    @property
    def description(self) -> str:
        side = "left" if self.fixed_jaw_side > 0 else "right"
        return (
            f"{self.kind}, {self.strategy}: fingers {self.tilt_deg} deg from straight down, jaws "
            f"closing sideways (fixed jaw on the {side}), open to "
            f"{self.opening:.2f}, in from {PRE_GRASP_M * 100:.0f} cm back"
        )

    def table(self) -> list[dict[str, object]]:
        """The plan's steps, for the agent and the person."""
        mm = [round(v * 1000) for v in self.grip_m]
        return [
            {"step": 1, "action": f"open the gripper to {self.opening:.2f}"},
            {
                "step": 2,
                "action": f"turn the wrist {TRANSIT_UP_M * 100:.0f} cm above the "
                "pre-grasp pose, then go down to it",
                "tool_mm": [round(v * 1000) for v in self.pre_grasp_m],
            },
            {
                "step": 3,
                "action": "check it is centred with the wrist camera, correct once",
            },
            {
                "step": 4,
                "action": f"move in along the approach in {len(self.path) - 1} steps",
                "tool_mm": mm,
            },
            {
                "step": 5,
                "action": (
                    "close from the centred gap until stalled; check the gripper "
                    "stopped on the object"
                    if self.strategy == "centred"
                    else "slide the fixed jaw against it, close; check the "
                    "gripper stopped on the object"
                ),
            },
            {
                "step": 6,
                "action": f"lift {LIFT_M * 100:.0f} cm; check it is still held and "
                "moved with the gripper on camera",
            },
        ]


def heading_from_pan_axis(point_m: np.ndarray) -> np.ndarray:
    """Horizontal unit vector from the pan axis towards `point_m`."""
    heading = point_m[:2] - PAN_AXIS_XY_M
    heading = heading / max(float(np.linalg.norm(heading)), 1e-6)
    return np.array([heading[0], heading[1], 0.0])


def sideways_unit(point_m: np.ndarray) -> np.ndarray:
    """Horizontal, across the heading, towards the robot's left of it."""
    heading = heading_from_pan_axis(point_m)
    return np.array([-heading[1], heading[0], 0.0])


def approach_direction(point_m: np.ndarray, tilt_deg: float) -> np.ndarray:
    """Unit vector palm-to-fingertips: tilted from straight down towards the
    heading from the pan axis."""
    tilt = np.radians(tilt_deg)
    return np.sin(tilt) * heading_from_pan_axis(point_m) + np.cos(tilt) * np.array(
        [0.0, 0.0, -1.0]
    )


def opening_for(width_m: float, behind_tips_m: float = 0.0) -> float:
    """Gripper opening (0-1) that clears an object `width_m` wide on both sides,
    `behind_tips_m` back from the fingertips towards the palm.

    The moving jaw turns about a pivot near the palm, so the gap narrows from
    the tips back (GAP_PER_RAD_M is the lever at the tips). A side grasp puts
    the tips at the object's centre, so its near half sits up to a half width
    behind them: opened for the tips, the jaw met a 50 mm bottle's near face on
    the way in and pushed it over."""
    gap_m = width_m + JAW_CLEARANCE_M + OPEN_MARGIN_M
    lever_m = max(GAP_PER_RAD_M - behind_tips_m, GAP_PER_RAD_M / 2)
    angle = (gap_m - CLOSED_GAP_M) / lever_m
    return float(np.clip(angle / OPEN_ANGLE_RAD, MIN_OPENING, 1.0))


def tool_rotation(point_m: np.ndarray, tilt_deg: float, side: float) -> np.ndarray:
    """Tool axes as columns: X = jaws' closing line (sideways), Z = approach.

    `side` is where the real fixed jaw goes. With JAWS_FLIPPED the station's
    tool frame is asked for half a turn round about Z (X and Y negated), which
    puts the real fixed jaw there."""
    z = approach_direction(point_m, tilt_deg)
    x = (-side if JAWS_FLIPPED else side) * sideways_unit(point_m)
    return np.column_stack([x, np.cross(z, x), z])


NEIGHBOUR_CLEAR_M = 0.06
"""The gripper body (on the fixed jaw's side) wants this much room from any
other object; closer, the other side is tried first if it has more room."""
BODY_BEYOND_M = 0.025
"""Where the gripper body sits beyond the object's side, for that check."""


def sides_by_clearance(
    object_m: np.ndarray,
    half_width_m: float,
    sides: tuple[float, ...],
    neighbours: Sequence[np.ndarray],
) -> tuple[float, ...]:
    """`sides` reordered so the gripper body avoids nearby objects.

    The fixed jaw's side carries the gripper body. In the simulator a blue
    block was picked with the fixed jaw on the left and the body swung into a
    red cylinder 75 mm away (a shoulder_lift trip). The preferred side (camera
    on top) stays first unless its body comes within NEIGHBOUR_CLEAR_M of a
    neighbour and the other side has more room."""
    if len(sides) < 2:
        return sides

    def clearance(side: float) -> float:
        body = object_m + side * sideways_unit(object_m) * (
            half_width_m + BODY_BEYOND_M
        )
        return min(float(np.linalg.norm((body - n)[:2])) for n in neighbours)

    first, second = sides[0], sides[1]
    if clearance(first) < NEIGHBOUR_CLEAR_M and clearance(second) > clearance(first):
        return (second, first, *sides[2:])
    return sides


async def plan_grasp(
    station: StationClient,
    arm: str,
    kind: GraspKind,
    object_m: np.ndarray,
    half_width_m: float,
    fixed_jaw: Literal["left", "right"] | None = None,
    rim_wall_m: float | None = None,
    *,
    object_height_m: float | None = None,
    force_centred: bool = False,
    neighbours: Sequence[np.ndarray] = (),
    moving_jaw_extra_m: float = 0.0,
) -> GraspPlan | str:
    """The best grasp plan for an object centred at `object_m` (its height is
    where the fingers close), or why there is none. `fixed_jaw`: which side of
    the object (as seen from the robot) the fixed jaw goes; the station doesn't
    know about other objects, and a jaw coming down beside a taller neighbour
    hits it (seen in the simulator: a trip). Short objects use a centred open
    gap without pressing; unknown heights and explicit rim grasps keep the
    offset-and-press approach."""
    # A rim grasp (a ring, a tape roll, a cup): close across the wall at the
    # fixed jaw's edge, one jaw outside, the other in the hole, instead of
    # across the middle, where the jaws fell into the hole and closed on
    # nothing (real arm, a tape roll). The object's half width is then its
    # outer radius, and the grip is planned for the wall alone.
    outer_radius_m = half_width_m
    if rim_wall_m is not None:
        half_width_m = rim_wall_m / 2
    # force_centred: gripping a part of something (a tape roll's side wall)
    # that can't tip on its own, sized to the part.
    strategy: GraspStrategy = (
        "centred"
        if force_centred
        or (
            rim_wall_m is None
            and object_height_m is not None
            and 0 < object_height_m < SHORT_HEIGHT_WIDTH_RATIO * 2 * half_width_m
        )
        else "offset_and_press"
    )
    behind_tips_m = half_width_m if kind == "side" else 0.0
    opening = opening_for(2 * half_width_m, behind_tips_m)
    # Centre the actual open gap, not the tool point near the fixed jaw.
    lever_m = max(GAP_PER_RAD_M - behind_tips_m, GAP_PER_RAD_M / 2)
    gap_m = CLOSED_GAP_M + opening * OPEN_ANGLE_RAD * lever_m
    # moving_jaw_extra_m shifts a centred gap towards the moving jaw: the
    # fixed jaw stays that much nearer the centre and the moving jaw gets that
    # much more room (a widened retry keeps the fixed jaw where it was).
    offset = (
        gap_m / 2 - FIXED_JAW_INNER_FACE_M - moving_jaw_extra_m
        if strategy == "centred"
        else half_width_m + JAW_CLEARANCE_M - FIXED_JAW_INNER_FACE_M
    )
    rim_shift = 0.0 if rim_wall_m is None else outer_radius_m - rim_wall_m / 2
    # The wrist camera rides on the gripper at tool +Y. Asking for tool X
    # along +sideways keeps +Y up and towards the base (the camera on top,
    # clear of the table); -sideways turns it underneath. With the jaws
    # flipped, tool +X along +sideways puts the real fixed jaw on the right,
    # so the right is tried first there (left first put the camera under the
    # gripper, by the table, on the real arm).
    preferred = (-1.0, 1.0) if JAWS_FLIPPED else FIXED_JAW_SIDES
    # A centred close has both jaws clear of the object, so the side asked for
    # changes nothing but the wrist roll: keep the camera on top (an agent's
    # fixed_jaw="left" rolled the wrist half a turn, camera under the gripper,
    # on every pen pick). The side counts only when the fixed jaw presses.
    if strategy == "centred":
        fixed_jaw = None
    sides = {None: preferred, "left": (1.0,), "right": (-1.0,)}[fixed_jaw]
    if fixed_jaw is None and neighbours:
        sides = sides_by_clearance(object_m, half_width_m, sides, neighbours)
    # Every tilt and jaw side's poses go to the station in one batch (one
    # request per combination made re-planning slow); the first combination,
    # in order of preference, whose poses all solve is the plan.
    depth = (
        max(SIDE_DEPTH_FRACTION * half_width_m, SIDE_DEPTH_MIN_M)
        if kind == "side"
        else 0.0
    )
    combos = []
    for tilt, side in product(TILTS_DEG[kind], sides):
        # The grip point's own heading sets the sideways direction, which sets
        # the grip point: a few rounds settle it.
        grip_m = object_m
        for _ in range(3):
            grip_m = (
                object_m
                + side * sideways_unit(grip_m) * (rim_shift + offset)
                + heading_from_pan_axis(grip_m) * depth
            )
        closing = side * sideways_unit(grip_m)
        approach = approach_direction(grip_m, tilt)
        steps = round(PRE_GRASP_M / STEP_M)
        points = [
            grip_m - approach * PRE_GRASP_M * (1 - k / steps) for k in range(steps + 1)
        ]
        press_point = (
            grip_m - closing * (JAW_CLEARANCE_M + PRESS_M)
            if strategy == "offset_and_press"
            else None
        )
        lift_point = (grip_m if press_point is None else press_point) + np.array(
            [0.0, 0.0, LIFT_M]
        )
        poses = [*points, *([] if press_point is None else [press_point]), lift_point]
        # Turn the wrist higher up if the arm reaches there; else at the
        # pre-grasp pose (straight down, 17 cm up is out of reach).
        transit_point = points[0] + np.array([0.0, 0.0, TRANSIT_UP_M])
        retreat_point = lift_point - approach * PRE_GRASP_M
        combos.append(
            (
                tilt,
                side,
                grip_m,
                points,
                press_point,
                poses,
                transit_point,
                retreat_point,
            )
        )
    requests: list[tuple[np.ndarray, np.ndarray]] = []
    exact: list[bool] = []
    for tilt, side, grip_m, _, _, poses, transit_point, retreat_point in combos:
        for point in [*poses, transit_point, retreat_point]:
            requests.append((point, tool_rotation(point, tilt, side)))
        exact += [
            float(np.linalg.norm(point - grip_m)) <= EXACT_WITHIN_M for point in poses
        ]
        exact += [False, False]
    answers = await _solve(station, arm, requests, exact)
    start = 0
    for tilt, side, grip_m, points, press_point, poses, _, _ in combos:
        block = answers[start : start + len(poses) + 2]
        start += len(poses) + 2
        main, (transit, retreat) = block[: len(poses)], block[len(poses) :]
        if any(answer is None for answer in main):
            continue
        joints = [answer for answer in main if answer is not None]
        return GraspPlan(
            kind=kind,
            strategy=strategy,
            object_height_m=object_height_m,
            grip_m=grip_m,
            object_m=object_m,
            tilt_deg=tilt,
            fixed_jaw_side=side,
            transit=joints[0] if transit is None else transit,
            path=joints[: len(points)],
            press=None if press_point is None else joints[-2],
            lift=joints[-1],
            retreat=retreat,
            pre_grasp_m=points[0],
            opening=opening,
        )
    tilts = TILTS_DEG[kind]
    return (
        f"no exact {kind} grasp at {[round(v * 1000) for v in object_m]} mm with the "
        f"fingers {tilts[-1]}-{tilts[0]} deg from straight down (or its pre-grasp, "
        "approach, press or lift is out of reach)"
    )


def quaternion_xyzw(rotation: np.ndarray) -> list[float]:
    """Unit quaternion (x, y, z, w) of a rotation matrix."""
    m = rotation
    trace = float(np.trace(m))
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [
            (m[2, 1] - m[1, 2]) / s,
            (m[0, 2] - m[2, 0]) / s,
            (m[1, 0] - m[0, 1]) / s,
            0.25 * s,
        ]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    norm = float(np.linalg.norm(q))
    return [float(v) / norm for v in q]


async def _solve(
    station: StationClient,
    arm: str,
    poses: list[tuple[np.ndarray, np.ndarray]],
    exact: list[bool],
) -> list[list[float] | None]:
    """Joints for each (position, tool rotation), or None unless the station
    solved it exactly (or nearly, where `exact` is False)."""
    ids = [str(uuid.uuid4()) for _ in poses]
    candidates = [
        PosePreviewCandidate(
            id=candidate_id,
            pose=PreviewPose(
                position=[float(v) for v in position],
                orientation=QuaternionOrientation(quaternion=quaternion_xyzw(rotation)),
            ),
        )
        for candidate_id, (position, rotation) in zip(ids, poses, strict=True)
    ]
    results = {}
    for begin in range(0, len(candidates), PREVIEW_BATCH):
        answer = await station.arm(arm).preview_poses(
            candidates[begin : begin + PREVIEW_BATCH]
        )
        results.update({result.id: result for result in answer.results})
    solutions: list[list[float] | None] = []
    for candidate_id, strict in zip(ids, exact, strict=True):
        result = results[candidate_id]
        outcome = (
            result.answer.projection.outcome
            if result.answer.status == "projected"
            else None
        )
        position_limit = MAX_POSITION_ERROR_M if strict else LOOSE_POSITION_ERROR_M
        angle_limit = (
            MAX_ORIENTATION_ERROR_RAD if strict else LOOSE_ORIENTATION_ERROR_RAD
        )
        if (
            isinstance(outcome, ProjectedPoseOutcome)
            and outcome.pose.position_error_meters <= position_limit
            and outcome.pose.orientation_error_radians <= angle_limit
        ):
            solutions.append(list(outcome.pose.joints))
        else:
            solutions.append(None)
    return solutions
