"""Camera intrinsics: focal length, image centre and lens distortion."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from point_and_pick.charuco_board import BoardDetection
from point_and_pick.rigid_transforms import (
    Matrix4,
    make_transform,
    rotation_from_rodrigues,
)


@dataclass(frozen=True)
class CameraIntrinsics:
    image_width: int
    image_height: int
    camera_matrix: NDArray[np.float64]
    """3x3: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] in pixels."""
    distortion: NDArray[np.float64]
    """OpenCV distortion coefficients (k1, k2, p1, p2, k3)."""

    @property
    def horizontal_fov_degrees(self) -> float:
        focal_x = self.camera_matrix[0, 0]
        return float(np.degrees(2 * np.arctan(self.image_width / (2 * focal_x))))

    @property
    def vertical_fov_degrees(self) -> float:
        focal_y = self.camera_matrix[1, 1]
        return float(np.degrees(2 * np.arctan(self.image_height / (2 * focal_y))))


@dataclass(frozen=True)
class IntrinsicsResult:
    intrinsics: CameraIntrinsics
    rms_error_px: float
    per_view_error_px: list[float]
    camera_from_board: list[Matrix4]
    """The board pose seen in each view, in the same order as the detections."""


def calibrate_intrinsics(
    detections: Sequence[BoardDetection], image_size: tuple[int, int]
) -> IntrinsicsResult:
    width, height = image_size
    rms, camera_matrix, distortion, rotation_vectors, translation_vectors = (
        cv2.calibrateCamera(
            [detection.object_points for detection in detections],
            [detection.image_points for detection in detections],
            (width, height),
            None,
            None,
        )
    )
    intrinsics = CameraIntrinsics(
        image_width=width,
        image_height=height,
        camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
        distortion=np.asarray(distortion, dtype=np.float64).reshape(-1),
    )
    camera_from_board = [
        make_transform(rotation_from_rodrigues(rotation), translation)
        for rotation, translation in zip(
            rotation_vectors, translation_vectors, strict=True
        )
    ]
    per_view_error = [
        reprojection_error_px(intrinsics, detection, pose)
        for detection, pose in zip(detections, camera_from_board, strict=True)
    ]
    return IntrinsicsResult(
        intrinsics=intrinsics,
        rms_error_px=float(rms),
        per_view_error_px=per_view_error,
        camera_from_board=camera_from_board,
    )


def project_points(
    intrinsics: CameraIntrinsics,
    camera_from_points: Matrix4,
    points: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Project 3D points (Nx3, in the frame `camera_from_points` maps from) to pixels."""
    rotation_vector, _ = cv2.Rodrigues(camera_from_points[:3, :3])
    pixels, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64).reshape(-1, 3),
        rotation_vector,
        camera_from_points[:3, 3],
        intrinsics.camera_matrix,
        intrinsics.distortion,
    )
    return np.asarray(pixels, dtype=np.float64).reshape(-1, 2)


def reprojection_error_px(
    intrinsics: CameraIntrinsics,
    detection: BoardDetection,
    camera_from_board: Matrix4,
) -> float:
    predicted = project_points(intrinsics, camera_from_board, detection.object_points)
    residuals = predicted - detection.image_points
    return float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))


ASPECT_TOLERANCE = 0.01


def fit_to_size(image: NDArray[np.uint8], width: int, height: int) -> NDArray[np.uint8]:
    """`image` resized to width x height, if it has the same shape (aspect ratio).

    A stream over LiveKit switches resolution with the network (a phone camera
    sent 960x540, then 640x360, of the same picture); a lens solved at one size
    holds at another of the same shape once the image is rescaled to it. A
    different shape (a rotated phone, another crop) is refused: the lens doesn't
    hold for it."""
    image_height, image_width = image.shape[:2]
    if (image_width, image_height) == (width, height):
        return image
    if (
        abs(image_width / image_height - width / height)
        > ASPECT_TOLERANCE * width / height
    ):
        raise ValueError(
            f"The camera sends {image_width}x{image_height}, a different shape from "
            f"the {width}x{height} its lens was solved at (did it rotate?)"
        )
    return np.asarray(
        cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
