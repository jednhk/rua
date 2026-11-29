"""Shared pieces for the pointing tools: new camera frames, per-frame pointing
analysis, and the camera overlay and top-down table map."""

import asyncio
import itertools
from collections.abc import AsyncIterator
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from hebbian_rua import StationClient
from point_and_pick.camera_intrinsics import project_points
from point_and_pick.hand_detector import Hand, HandDetector, draw_hand
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.pointing import (
    PointingClassifier,
    Ray,
    pointing_ray,
    table_point,
)
from point_and_pick.pointing_lock import PointingLock, RayLock
from point_and_pick.rigid_transforms import invert
from point_and_pick.state_history import StateHistory
from point_and_pick.station_frames import decode_jpeg
from point_and_pick.wrist_camera import WristCameraCalibration

MAP_SIZE_PX = 600
DRAWN_RAY_LENGTH_M = 0.8
MAP_MM_PER_PX = 2.0
MAP_BASE_PX = (MAP_SIZE_PX // 2, MAP_SIZE_PX - 80)


async def new_frames(
    station: StationClient, camera: str
) -> AsyncIterator[tuple[NDArray[np.uint8], float]]:
    """Yield (image, capture time in Unix seconds) for each new camera frame."""
    last_captured = 0.0
    while True:
        snapshot = await station.camera_jpeg(camera)
        captured = (
            snapshot.captured_at_unix_ns / 1e9
            if snapshot.captured_at_unix_ns is not None
            else snapshot.retrieved_between_unix_seconds[0]
        )
        if captured <= last_captured:
            await asyncio.sleep(0.01)
            continue
        last_captured = captured
        yield decode_jpeg(snapshot.jpeg), captured


@dataclass(frozen=True)
class PointingFrame:
    hand: Hand | None
    status: str
    joints: np.ndarray | None
    world_from_camera: np.ndarray | None
    ray: Ray | None
    target: np.ndarray | None
    """This frame's table point, if pointing at the table."""
    locked: np.ndarray | None
    """The steady table point, once the lock has engaged."""
    locked_ray: Ray | None = None
    """The steady pointing line, once it has held still (any direction)."""
    finger_scores: str = ""
    """Per-finger extension (straight about 2, curled about 1), to tune the gesture."""


class PointingTracker:
    """Turns camera frames into pointing rays, table points and a locked target."""

    def __init__(
        self,
        calibration: WristCameraCalibration,
        kinematics: ArmKinematics | None,
        history: StateHistory | None,
        detector: HandDetector,
        table_height_m: float = 0.0,
        fixed_world_from_camera: np.ndarray | None = None,
    ) -> None:
        """Pass `kinematics` and `history` for the wrist camera, whose pose comes
        from the arm; or `fixed_world_from_camera` for a camera that never moves
        (a laptop camera, with the world frame at the camera)."""
        if fixed_world_from_camera is None and (kinematics is None or history is None):
            raise ValueError(
                "Give the arm's kinematics and history, or a fixed camera pose"
            )
        self.calibration = calibration
        self.kinematics = kinematics
        self.history = history
        self.fixed_world_from_camera = fixed_world_from_camera
        self.detector = detector
        self.table_height_m = table_height_m
        self.lock = PointingLock()
        self.ray_lock = RayLock()
        self.classifier = PointingClassifier()

    def process(self, image: NDArray[np.uint8], captured: float) -> PointingFrame:
        self.calibration.check_image_size(image)
        joints, world_from_camera = self._camera_pose(captured)
        hand = self.detector.find(image, captured)
        ray = target = None
        pointing, scores = self.classifier.update(hand)
        if hand is None:
            status = "no hand"
        elif world_from_camera is None:
            status = "no arm pose for this frame yet"
        elif not pointing:
            status = "not pointing"
        else:
            status = "pointing"
            ray = pointing_ray(hand, self.calibration.intrinsics, world_from_camera)
            target = table_point(ray, self.table_height_m) if ray else None
            if target is None:
                status = "pointing (not at the table)"
        locked = self.lock.add(target)
        locked_ray = self.ray_lock.add(ray)
        return PointingFrame(
            hand,
            status,
            joints,
            world_from_camera,
            ray,
            target,
            locked,
            locked_ray,
            scores if hand is not None else "",
        )

    def _camera_pose(
        self, captured: float
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(arm joints, world_from_camera) when the frame was captured."""
        if self.fixed_world_from_camera is not None:
            return None, self.fixed_world_from_camera
        history = self.history
        if history is None:  # __init__ requires it without a fixed camera pose
            raise RuntimeError("a wrist-camera tracker needs the arm's joint history")
        if history.failure is not None:
            raise RuntimeError("Lost the arm's joint history") from history.failure
        joints = history.joints_at(captured)
        if joints is None:
            return None, None
        pose = (
            self.arm_kinematics.world_from_tool(joints)
            @ self.calibration.tool_from_camera
        )
        return joints, pose

    @property
    def arm_kinematics(self) -> ArmKinematics:
        """The arm's kinematics (a wrist-camera tracker always has them)."""
        if self.kinematics is None:
            raise RuntimeError(
                "this tracker uses a fixed camera: it has no arm kinematics"
            )
        return self.kinematics

    def annotate(self, image: NDArray[np.uint8], frame: PointingFrame) -> None:
        if frame.hand is not None:
            draw_hand(image, frame.hand)
            put_status(image, frame.finger_scores, row=1)
        if frame.ray is not None and frame.world_from_camera is not None:
            end = (
                frame.target
                if frame.target is not None
                else frame.ray.origin + DRAWN_RAY_LENGTH_M * frame.ray.direction
            )
            draw_ray(image, self.calibration, frame.world_from_camera, frame.ray, end)

    def table_map(
        self, frame: PointingFrame, locked: np.ndarray | None
    ) -> NDArray[np.uint8]:
        tool = (
            self.kinematics.world_from_tool(frame.joints)[:3, 3]
            if frame.joints is not None and self.kinematics is not None
            else None
        )
        return table_map(tool, frame.world_from_camera, frame.ray, frame.target, locked)


def ray_pixels(
    calibration: WristCameraCalibration,
    world_from_camera: np.ndarray,
    ray: Ray,
    end: np.ndarray,
    samples: int = 40,
) -> NDArray[np.float64]:
    """The ray from its origin to `end`, as image points in order (Nx2).

    Points behind or almost at the camera are left out; the rest may lie
    outside the image or, near the camera plane, be very large.
    """
    camera_from_world = invert(world_from_camera)
    steps = np.linspace(0.0, np.linalg.norm(end - ray.origin), samples)
    points = ray.origin + steps[:, None] * ray.direction
    depths = (camera_from_world[:3, :3] @ points.T).T[:, 2] + camera_from_world[2, 3]
    points = points[depths > 0.02]
    if len(points) == 0:
        return np.zeros((0, 2))
    return project_points(calibration.intrinsics, camera_from_world, points)


def draw_ray(
    image: NDArray[np.uint8],
    calibration: WristCameraCalibration,
    world_from_camera: np.ndarray,
    ray: Ray,
    target: np.ndarray,
) -> None:
    """Draw the visible part of the ray, from fingertip towards the table point."""
    pixels = ray_pixels(calibration, world_from_camera, ray, target)
    if len(pixels) < 2:
        return
    height, width = image.shape[:2]
    coordinate_limits = np.iinfo(np.int32)
    for start, end in itertools.pairwise(pixels):
        endpoints = np.array([start, end])
        # Distortion near the camera plane can exceed OpenCV's integer range.
        if (
            not np.isfinite(endpoints).all()
            or (endpoints < coordinate_limits.min).any()
            or (endpoints > coordinate_limits.max).any()
        ):
            continue
        (x0, y0), (x1, y1) = endpoints.astype(np.float64)
        visible, clipped_start, clipped_end = cv2.clipLine(
            (0, 0, width, height), (int(x0), int(y0)), (int(x1), int(y1))
        )
        if visible:
            cv2.line(image, clipped_start, clipped_end, (0, 220, 255), 3)


def put_status(image: NDArray[np.uint8], text: str, row: int = 0) -> None:
    cv2.putText(
        image,
        text,
        (10, 30 + 30 * row),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )


def _to_map(point_m: np.ndarray) -> tuple[int, int]:
    """Top-down map pixel: +X (forward) is up, +Y (robot's left) is left."""
    x_mm, y_mm = point_m[0] * 1000, point_m[1] * 1000
    return (
        int(MAP_BASE_PX[0] - y_mm / MAP_MM_PER_PX),
        int(MAP_BASE_PX[1] - x_mm / MAP_MM_PER_PX),
    )


def _map_text(
    canvas: NDArray[np.uint8],
    text: str,
    at: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.5,
) -> None:
    cv2.putText(
        canvas,
        text,
        at,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1 if scale < 0.6 else 2,
    )


def table_map(
    tool: np.ndarray | None,
    world_from_camera: np.ndarray | None,
    ray: Ray | None,
    target: np.ndarray | None,
    locked: np.ndarray | None,
) -> NDArray[np.uint8]:
    canvas = np.full((MAP_SIZE_PX, MAP_SIZE_PX, 3), 30, dtype=np.uint8)
    for metres in np.arange(-1.0, 1.01, 0.1):
        for a, b in (
            ((metres, -1.0, 0), (metres, 1.0, 0)),
            ((-1.0, metres, 0), (1.0, metres, 0)),
        ):
            cv2.line(
                canvas, _to_map(np.array(a)), _to_map(np.array(b)), (55, 55, 55), 1
            )
    _map_text(canvas, "+X forward", (MAP_BASE_PX[0] + 5, 20), (150, 150, 150))
    _map_text(canvas, "10 cm grid", (10, MAP_SIZE_PX - 10), (150, 150, 150))
    cv2.circle(canvas, MAP_BASE_PX, 12, (200, 200, 200), -1)  # robot base
    if tool is not None:
        cv2.line(canvas, MAP_BASE_PX, _to_map(tool), (200, 200, 200), 3)
    if world_from_camera is not None:
        cv2.circle(canvas, _to_map(world_from_camera[:3, 3]), 6, (255, 150, 0), -1)
    if ray is not None:
        cv2.circle(canvas, _to_map(ray.origin), 6, (0, 255, 0), -1)  # fingertip
        if target is not None:
            cv2.line(canvas, _to_map(ray.origin), _to_map(target), (0, 220, 255), 2)
            cv2.circle(canvas, _to_map(target), 8, (0, 220, 255), 2)
    if locked is not None:
        cv2.circle(canvas, _to_map(locked), 14, (0, 255, 0), 3)
        x, y = locked[0] * 1000, locked[1] * 1000
        _map_text(
            canvas, f"locked X {x:+.0f} Y {y:+.0f} mm", (10, 25), (0, 255, 0), 0.6
        )
    return canvas
