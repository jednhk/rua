"""Use the laptop's built-in camera (or any station camera) instead of the robot's wrist camera.

For testing the vision side (pointing, line lock, the vision model) without the
arm. The camera is read directly with OpenCV. It never moves, so the world
frame is the camera frame. It can't be calibrated with the on-screen board (it
faces you, not the screen), so its lens is estimated from a typical field of
view; that is accurate enough for the pointing direction.
"""

import asyncio
import json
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
        # VideoWriter_fourcc exists at runtime but not in OpenCV's type stubs.
        fourcc = getattr(cv2, "VideoWriter_fourcc")(*"MJPG")  # noqa: B009
        self._capture.set(cv2.CAP_PROP_FOURCC, fourcc)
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
            yield np.asarray(image, dtype=np.uint8), time.time()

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


class StationCamera:
    """A station camera (such as the simulator's sim_wrist or sim_scene) read like
    the laptop camera, so the same viewer runs on it. Frames are polled one at a
    time from the station; directions stay in that camera's own frame."""

    def __init__(self, name: str) -> None:
        from hebbian_rua import StationClient

        self.name = name
        self._loop = asyncio.new_event_loop()
        self._client = StationClient()
        self._station = self._loop.run_until_complete(self._client.__aenter__())

    def frames(self) -> Iterator[tuple[NDArray[np.uint8], float]]:
        """Yield (image, capture time in Unix seconds) from the station."""
        while True:
            snapshot = self._loop.run_until_complete(
                self._station.camera_jpeg(self.name)
            )
            image = cv2.imdecode(
                np.frombuffer(snapshot.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if image is None:
                raise RuntimeError(f"{self.name} returned bytes that are not a JPEG")
            captured = (
                snapshot.captured_at_unix_ns / 1e9
                if snapshot.captured_at_unix_ns is not None
                else snapshot.retrieved_between_unix_seconds[0]
            )
            yield np.asarray(image, dtype=np.uint8), captured

    def close(self) -> None:
        self._loop.run_until_complete(self._client.__aexit__(None, None, None))
        self._loop.close()


def horizontal_fov_from_file(path: Path) -> float:
    """The horizontal field of view in a calibration file (degrees)."""
    data = json.loads(path.read_text())
    focal = float(data["camera_matrix"][0][0])
    return float(np.degrees(2 * np.arctan(data["image_width"] / 2 / focal)))
