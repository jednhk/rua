"""The saved wrist-camera calibration and the geometry later steps use it for."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from point_and_pick.camera_intrinsics import CameraIntrinsics, project_points
from point_and_pick.rigid_transforms import Matrix4, invert
from point_and_pick.station_frames import ToolPose


@dataclass(frozen=True)
class WristCameraCalibration:
    camera: str
    intrinsics: CameraIntrinsics
    tool_from_camera: Matrix4
    quality: dict[str, float | int | str] = field(default_factory=dict)

    def world_from_camera(self, tool: ToolPose) -> Matrix4:
        return tool.world_from_tool @ self.tool_from_camera

    def project_world_points(
        self, tool: ToolPose, world_points: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Where world points (Nx3, metres) appear in the image, in pixels (Nx2)."""
        camera_from_world = invert(self.world_from_camera(tool))
        return project_points(self.intrinsics, camera_from_world, world_points)

    def pixel_ray_in_world(
        self, tool: ToolPose, pixel: tuple[float, float]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The line of sight through a pixel: (camera origin, unit direction), world frame."""
        return self.ray_through_pixel(self.world_from_camera(tool), pixel)

    def ray_through_pixel(
        self, world_from_camera: Matrix4, pixel: tuple[float, float]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        direction = world_from_camera[:3, :3] @ self.direction_in_camera(pixel)
        return world_from_camera[:3, 3], direction

    def direction_in_camera(self, pixel: tuple[float, float]) -> NDArray[np.float64]:
        """Unit line-of-sight direction through a pixel, camera frame (+Z forward)."""
        undistorted = cv2.undistortPoints(
            np.array([[pixel]], dtype=np.float64),
            self.intrinsics.camera_matrix,
            self.intrinsics.distortion,
        ).reshape(2)
        direction = np.array([undistorted[0], undistorted[1], 1.0])
        return direction / np.linalg.norm(direction)

    def check_image_size(self, image: NDArray[np.uint8]) -> None:
        height, width = image.shape[:2]
        expected = (self.intrinsics.image_width, self.intrinsics.image_height)
        if (width, height) != expected:
            raise ValueError(
                f"The camera now sends {width}x{height} images but was calibrated at "
                f"{expected[0]}x{expected[1]}; recalibrate or restore the resolution"
            )

    def save(self, path: Path) -> None:
        data = {
            "camera": self.camera,
            "image_width": self.intrinsics.image_width,
            "image_height": self.intrinsics.image_height,
            "camera_matrix": self.intrinsics.camera_matrix.tolist(),
            "distortion": self.intrinsics.distortion.tolist(),
            "tool_from_camera": self.tool_from_camera.tolist(),
            "quality": self.quality,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WristCameraCalibration":
        return cls(
            camera=str(data["camera"]),
            intrinsics=CameraIntrinsics(
                image_width=int(data["image_width"]),
                image_height=int(data["image_height"]),
                camera_matrix=np.array(data["camera_matrix"], dtype=float),
                distortion=np.array(data["distortion"], dtype=float),
            ),
            tool_from_camera=np.array(data["tool_from_camera"], dtype=float),
            quality=dict(data.get("quality", {})),
        )

    @classmethod
    def load(cls, path: Path) -> "WristCameraCalibration":
        return cls.from_dict(json.loads(path.read_text()))
