"""4x4 rigid transforms.

Naming: `a_from_b` maps a point written in frame b into frame a, so transforms
chain left to right with matching inner names:

    world_from_camera = world_from_tool @ tool_from_camera
"""

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

type Matrix3 = NDArray[np.float64]
type Matrix4 = NDArray[np.float64]


def rotation_from_quaternion_xyzw(quaternion: Sequence[float]) -> Matrix3:
    x, y, z, w = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_from_rodrigues(rotation_vector: ArrayLike) -> Matrix3:
    rotation, _ = cv2.Rodrigues(np.asarray(rotation_vector, dtype=np.float64))
    return np.asarray(rotation, dtype=np.float64)


def make_transform(rotation: ArrayLike, translation: ArrayLike) -> Matrix4:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def invert(transform: Matrix4) -> Matrix4:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    return make_transform(rotation.T, -rotation.T @ translation)


def transform_point(transform: Matrix4, point: ArrayLike) -> NDArray[np.float64]:
    return transform[:3, :3] @ np.asarray(point, dtype=np.float64) + transform[:3, 3]


def rotation_angle_degrees(a: Matrix3, b: Matrix3) -> float:
    """Angle of the rotation that takes orientation `a` to orientation `b`."""
    cosine = (np.trace(a.T @ b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
