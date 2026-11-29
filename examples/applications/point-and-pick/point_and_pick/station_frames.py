"""Read wrist-camera frames together with the arm pose that took them.

The station does not time-synchronize camera frames with arm state, so a frame
is only paired with a pose when the arm did not move while the frame was taken.
"""

import asyncio
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmState
from hebbian_rua.client.station_types import CameraJpeg
from point_and_pick.rigid_transforms import (
    Matrix4,
    make_transform,
    rotation_from_quaternion_xyzw,
)

STILL_JOINT_TOLERANCE_RAD = 0.003
"""Largest joint change (about 0.17 degrees) allowed while one frame is taken."""
CAMERA_BUSY_RETRIES = 5
CAMERA_BUSY_RETRY_S = 0.04


async def camera_jpeg_with_retry(station: StationClient, camera: str) -> CameraJpeg:
    """Fetch a camera snapshot, retrying brief 503 forwarding contention."""
    for attempt in range(CAMERA_BUSY_RETRIES):
        try:
            return await station.camera_jpeg(camera)
        except Exception as error:
            if attempt + 1 < CAMERA_BUSY_RETRIES and "Camera forwarding is busy" in str(
                error
            ):
                await asyncio.sleep(CAMERA_BUSY_RETRY_S * (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


@dataclass(frozen=True)
class ToolPose:
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]

    @property
    def world_from_tool(self) -> Matrix4:
        return make_transform(
            rotation_from_quaternion_xyzw(self.quaternion_xyzw), self.position_m
        )


@dataclass(frozen=True)
class PosedFrame:
    image_bgr: NDArray[np.uint8]
    jpeg: bytes
    joints_rad: tuple[float, ...]
    tool: ToolPose
    captured_unix_s: float
    """When the camera took the frame. Station frames arrive ~0.5-0.8 s old."""


def decode_jpeg(jpeg: bytes) -> NDArray[np.uint8]:
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The camera returned bytes that are not a JPEG image")
    return np.asarray(image, dtype=np.uint8)


async def grab_frame(
    station: StationClient, camera: str
) -> tuple[bytes, NDArray[np.uint8]]:
    jpeg = (await camera_jpeg_with_retry(station, camera)).jpeg
    return jpeg, decode_jpeg(jpeg)


def tool_pose_of(state: ArmState) -> ToolPose | None:
    if state.tool is None:
        return None
    x, y, z = state.tool.position
    qx, qy, qz, qw = state.tool.quaternion
    return ToolPose(position_m=(x, y, z), quaternion_xyzw=(qx, qy, qz, qw))


def largest_joint_change(before: ArmState, after: ArmState) -> float:
    return float(
        np.max(np.abs(np.subtract(after.measured_joints, before.measured_joints)))
    )


async def grab_posed_frame(
    station: StationClient, arm: str, camera: str
) -> PosedFrame | None:
    """Return a frame with the current tool pose, or None if the arm moved meanwhile.

    The frame itself may be older than the pose: callers must also check that the
    arm was already still at `captured_unix_s` (see AutoCapture).
    """
    before = await station.arm(arm).state()
    snapshot = await camera_jpeg_with_retry(station, camera)
    after = await station.arm(arm).state()

    tool = tool_pose_of(after)
    if tool is None or largest_joint_change(before, after) > STILL_JOINT_TOLERANCE_RAD:
        return None
    captured = (
        snapshot.captured_at_unix_ns / 1e9
        if snapshot.captured_at_unix_ns is not None
        else snapshot.retrieved_between_unix_seconds[0]
    )
    return PosedFrame(
        image_bgr=decode_jpeg(snapshot.jpeg),
        jpeg=snapshot.jpeg,
        joints_rad=tuple(after.measured_joints),
        tool=tool,
        captured_unix_s=captured,
    )
