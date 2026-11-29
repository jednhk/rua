"""A scene camera calibrated to the robot, and triangulation with the wrist camera.

A scene camera that never moves is a wrist camera whose "tool" is the world
origin: its calibration file gives `world_from_camera`, which is loaded as
`tool_from_camera` and used with an identity tool pose. Then the same code
turns a box into a table point for either camera (`skills.arm.object_geometry`).

Triangulation: each camera's line of sight through the centre of its box
around the same object. Where the two lines pass closest is the object's
centre, without assuming it stands on the table; the gap between them says
whether both boxes are on the same thing.

The simulator writes an exact `calibration/sim_scene_camera.json`. A real
scene camera (the laptop's, or the planned depth camera) needs calibrating to
the robot first; until then there is no scene position or triangulation, and
the scene camera only gives directions.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from point_and_pick.camera_intrinsics import CameraIntrinsics
from point_and_pick.station_frames import ToolPose
from point_and_pick.wrist_camera import WristCameraCalibration

FIXED_POSE = ToolPose(position_m=(0.0, 0.0, 0.0), quaternion_xyzw=(0.0, 0.0, 0.0, 1.0))
"""The identity pose a fixed camera's calibration is used with."""


@dataclass(frozen=True)
class SceneCamera:
    name: str
    calibration: WristCameraCalibration
    """`tool_from_camera` holds world_from_camera; use with FIXED_POSE."""

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> "SceneCamera | None":
        """Parse a scene camera calibration dict, or None if no robot-frame pose."""
        if "world_from_camera" not in data:
            return None
        return cls(
            name=name,
            calibration=WristCameraCalibration(
                camera=str(data.get("camera", name)),
                intrinsics=CameraIntrinsics(
                    image_width=int(data["image_width"]),
                    image_height=int(data["image_height"]),
                    camera_matrix=np.array(data["camera_matrix"], dtype=float),
                    distortion=np.array(data["distortion"], dtype=float),
                ),
                tool_from_camera=np.array(data["world_from_camera"], dtype=float),
            ),
        )

    @classmethod
    def load(cls, name: str, path: Path) -> "SceneCamera | None":
        """The calibration in `path`, or None if it has no pose in the robot frame."""
        if not path.exists():
            return None
        return cls.from_dict(name, json.loads(path.read_text()))

    def ray(self, pixel: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        return self.calibration.pixel_ray_in_world(FIXED_POSE, pixel)


@dataclass
class SceneSource:
    """A calibrated scene camera and a way to get its newest frame."""

    camera: SceneCamera
    latest: Callable[[], NDArray[np.uint8]]


def box_centre(box_px: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = box_px
    return (x1 + x2) / 2, (y1 + y2) / 2


def triangulate(
    ray_a: tuple[np.ndarray, np.ndarray], ray_b: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, float] | None:
    """The point midway between two lines of sight where they pass closest, and
    the gap between them there (m); None if they are nearly parallel or the
    point would be behind either camera."""
    (origin_a, a), (origin_b, b) = ray_a, ray_b
    w = origin_a - origin_b
    aa, bb, ab = float(a @ a), float(b @ b), float(a @ b)
    denominator = aa * bb - ab * ab
    if denominator < 1e-6:
        return None
    s = (ab * float(b @ w) - bb * float(a @ w)) / denominator
    t = (aa * float(b @ w) - ab * float(a @ w)) / denominator
    if s <= 0 or t <= 0:
        return None
    on_a, on_b = origin_a + s * a, origin_b + t * b
    return (on_a + on_b) / 2, float(np.linalg.norm(on_a - on_b))
