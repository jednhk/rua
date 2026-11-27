"""Use the laptop's built-in camera instead of the robot's wrist camera.

For testing the vision side (pointing, line lock, the vision model) without the
arm. The camera is read directly with OpenCV. It never moves, so the world
frame is the camera frame. It can't be calibrated with the on-screen board (it
faces you, not the screen), so its lens is estimated from a typical field of
view; that is accurate enough for the pointing direction.
"""

import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from point_and_pick.camera_intrinsics import CameraIntrinsics
from point_and_pick.wrist_camera import WristCameraCalibration

TYPICAL_HORIZONTAL_FOV_DEG = 65.0
"""Common for 720p laptop cameras; pass the real value if you know it."""


def default_device() -> str:
    """The built-in camera's stable path if there is one, else /dev/video0."""
    by_id = sorted(Path("/dev/v4l/by-id").glob("*Integrated*video-index0"))
    return str(by_id[0]) if by_id else "/dev/video0"


class LaptopCamera:
    def __init__(
        self, device: str, width: int = 1280, height: int = 720, fps: int = 30
    ) -> None:
        self._capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open the camera at {device}")
        self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._capture.set(cv2.CAP_PROP_FPS, fps)
        # Keep only the newest frame so what we see is current.
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def frames(self) -> Iterator[tuple[NDArray[np.uint8], float]]:
        """Yield (image, capture time in Unix seconds) until the camera fails."""
        while True:
            ok, image = self._capture.read()
            if not ok:
                raise RuntimeError("The camera stopped delivering frames")
            yield image, time.time()

    def close(self) -> None:
        self._capture.release()


def estimated_calibration(
    width: int, height: int, horizontal_fov_deg: float = TYPICAL_HORIZONTAL_FOV_DEG
) -> WristCameraCalibration:
    """A pinhole camera model from the field of view, with the world at the camera."""
    focal = (width / 2) / np.tan(np.radians(horizontal_fov_deg) / 2)
    intrinsics = CameraIntrinsics(
        image_width=width,
        image_height=height,
        camera_matrix=np.array(
            [[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]]
        ),
        distortion=np.zeros(5),
    )
    return WristCameraCalibration(
        camera="laptop",
        intrinsics=intrinsics,
        tool_from_camera=np.eye(4),
        quality={
            "note": f"estimated from a {horizontal_fov_deg:.0f} deg field of view"
        },
    )
