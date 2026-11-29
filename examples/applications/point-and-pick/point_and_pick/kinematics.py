"""SO-101 forward kinematics from the URDF the station uses.

The station reports the tool pose only for the arm's current joints. Aiming the
camera needs "where would the camera point for these other joints?", so we
evaluate the same URDF chain here. `ArmKinematics.matching(state)` checks the
result against the station's own tool pose before it is used.
"""

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from point_and_pick.rigid_transforms import Matrix4, invert, make_transform
from point_and_pick.station_frames import ToolPose

Joints = Sequence[float] | NDArray[Any]
"""Joint angles in radians: a list or an array."""

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
WRIST_LINK = "gripper_link"
"""The link that wrist_roll turns; the gripper body, tool point and camera ride on it."""

DEFAULT_URDF = (
    Path(__file__).resolve().parents[4] / "robots/so101/robot-soft-gripper-camera.urdf"
)


@dataclass(frozen=True)
class _Joint:
    name: str
    parent_from_joint: Matrix4
    axis: np.ndarray | None
    limits: tuple[float, float] | None = None


class ArmKinematics:
    def __init__(self, chain: list[_Joint], gripper_from_tool: Matrix4) -> None:
        self._chain = chain
        self.gripper_from_tool = gripper_from_tool
        moving = [joint for joint in chain if joint.axis is not None]
        self.lower = np.array(
            [-np.inf if j.limits is None else j.limits[0] for j in moving]
        )
        self.upper = np.array(
            [np.inf if j.limits is None else j.limits[1] for j in moving]
        )
        """Joint limits from the URDF (the station's SO-101 profile uses the
        same; a local profile may be tighter, which the station still refuses)."""

    def inside_limits(self, joints: Joints, margin: float = 0.01) -> np.ndarray:
        """`joints` clipped to `margin` inside the URDF limits."""
        return np.clip(
            np.asarray(joints, float), self.lower + margin, self.upper - margin
        )

    @classmethod
    def matching(
        cls, joints: Joints, tool: ToolPose | None, urdf: Path = DEFAULT_URDF
    ) -> "ArmKinematics":
        """Build the chain and anchor the tool point to one station reading.
        `tool` is the station's tool pose (`tool_pose_of(state)`), which is None
        before the arm has one: that is refused with a clear error."""
        if tool is None:
            raise RuntimeError(
                "the station reports no tool pose yet; is the arm enabled?"
            )
        chain = _load_chain(urdf, WRIST_LINK)
        bare = cls(chain, np.eye(4))
        return cls(
            chain, invert(bare.world_from_gripper(joints)) @ tool.world_from_tool
        )

    def world_from_gripper(self, joints: Joints) -> Matrix4:
        angles = dict(zip(JOINT_NAMES, joints, strict=True))
        transform = np.eye(4)
        for joint in self._chain:
            transform = transform @ joint.parent_from_joint
            if joint.axis is not None:
                transform = transform @ make_transform(
                    _axis_angle(joint.axis, angles[joint.name]), [0, 0, 0]
                )
        return transform

    def world_from_tool(self, joints: Joints) -> Matrix4:
        return self.world_from_gripper(joints) @ self.gripper_from_tool

    def disagreement_mm(self, joints: Joints, tool: ToolPose) -> float:
        """How far our tool position is from the station's, for a sanity check."""
        ours = self.world_from_tool(joints)[:3, 3]
        return float(np.linalg.norm(ours - np.asarray(tool.position_m)) * 1000)


def _load_chain(urdf: Path, end_link: str) -> list[_Joint]:
    joints_by_child = {}
    for element in ET.parse(urdf).getroot().findall("joint"):
        origin = element.find("origin")
        xyz = [
            float(v)
            for v in (
                origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
            ).split()
        ]
        rpy = [
            float(v)
            for v in (
                origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
            ).split()
        ]
        axis = element.find("axis")
        moving = element.get("type") in ("revolute", "continuous")
        limit = element.find("limit")
        lower = None if limit is None else limit.get("lower")
        upper = None if limit is None else limit.get("upper")
        limits = (
            (float(lower), float(upper))
            if element.get("type") == "revolute"
            and lower is not None
            and upper is not None
            else None
        )
        joints_by_child[_attribute(element, "child", "link")] = (
            _attribute(element, "parent", "link"),
            _Joint(
                name=element.get("name") or "",
                parent_from_joint=make_transform(_rotation_from_rpy(*rpy), xyz),
                axis=np.array([float(v) for v in (axis.get("xyz") or "0 0 1").split()])
                if moving and axis is not None
                else None,
                limits=limits,
            ),
        )
    chain, link = [], end_link
    while link in joints_by_child:
        link, joint = joints_by_child[link]
        chain.append(joint)
    chain.reverse()
    names = [joint.name for joint in chain if joint.axis is not None]
    if names != list(JOINT_NAMES):
        raise ValueError(f"Unexpected joint chain in {urdf}: {names}")
    return chain


def _rotation_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    unit = axis / np.linalg.norm(axis)
    cross = np.array(
        [[0, -unit[2], unit[1]], [unit[2], 0, -unit[0]], [-unit[1], unit[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _attribute(element: ET.Element, child: str, name: str) -> str:
    """`<child name="...">` of a URDF joint; a clear error if it is missing."""
    found = element.find(child)
    value = None if found is None else found.get(name)
    if value is None:
        raise ValueError(f"URDF joint {element.get('name')!r} has no {child} {name}")
    return value
