"""Watch for hand gestures that start a hand-over, from two cameras.

User design: the arm idles at the observe pose (also the hand-tracking pose).
  - The wrist camera watches for a hand held out: OPEN (flat palm, to receive)
    or CURLED (cupped, holding something to give), held still HOLD_S.
  - The scene camera watches for POINTING only (it sees the arm and the person
    together, so its pointing line is the more reliable one), held still
    POINT_HOLD_S, and gives where the line meets the table.

MediaPipe runs on a worker thread so the camera loop isn't blocked. A trigger
fires once, then nothing more until `rearm` (the GUI rearms after the
resulting job ends, and after COOLDOWN_S).

Hand positions come from one image: `hand_pose_in_camera` fits MediaPipe's
metric hand model to the image points (solvePnP), so the palm's 3D position
in the camera frame is known, and the camera's pose turns it into the robot
frame. Pair a wrist frame with the arm's pose only while the arm is still.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from point_and_pick.hand_detector import PALM_LANDMARKS, Hand, HandDetector
from point_and_pick.hand_state import HandPose, HandSteadiness, classify_pose
from point_and_pick.object_finder import encode_jpeg
from point_and_pick.pointing import (
    PointingClassifier,
    draw_index_ray,
    hand_pose_in_camera,
    pointing_ray,
    pointing_ray_2d,
    table_point,
)
from point_and_pick.pointing_lock import SteadyLineLock, SteadyPixelRayLock
from point_and_pick.scene_camera import FIXED_POSE, SceneCamera
from point_and_pick.station_frames import PosedFrame
from point_and_pick.wrist_camera import WristCameraCalibration

HOLD_S = 2.0
"""An open or cupped hand must be held still this long to trigger."""
POINT_HOLD_S = 1.5
COOLDOWN_S = 8.0
"""After a hand-over job, wait this long before watching again."""
WATCH_EVERY_S = 0.15
"""Run the detectors at most this often (about 6-7 Hz)."""
SCENE_RAY_FRESH_S = 0.6
"""Keep drawing the latest index-finger ray between detector ticks."""

GestureKind = Literal["open_hand", "cupped_hand", "pointing"]


@dataclass(frozen=True)
class GestureEvent:
    kind: GestureKind
    camera: str
    seen_unix_s: float
    palm_m: NDArray[np.float64] | None = None
    """The palm's centre in the robot frame (from the wrist camera), if known."""
    pointed_table_m: NDArray[np.float64] | None = None
    """Where the pointing line meets the table (from the scene camera)."""
    annotated_jpeg: bytes | None = None
    """Triggered frame with the index-finger pointing ray drawn on it."""

    def summary(self) -> dict[str, object]:
        out: dict[str, object] = {"gesture": self.kind, "camera": self.camera}
        if self.palm_m is not None:
            out["palm_mm"] = [round(v * 1000) for v in self.palm_m]
        if self.pointed_table_m is not None:
            out["pointed_table_mm"] = [
                round(v * 1000) for v in self.pointed_table_m[:2]
            ]
        return out


def palm_in_world(
    hand: Hand, calibration: WristCameraCalibration, world_from_camera: NDArray
) -> NDArray[np.float64] | None:
    """The palm's centre in the robot frame from one image of the hand."""
    camera_from_hand = hand_pose_in_camera(hand, calibration.intrinsics)
    if camera_from_hand is None:
        return None
    palm_hand = hand.world_landmarks_m[list(PALM_LANDMARKS)].mean(axis=0)
    palm_camera = camera_from_hand[:3, :3] @ palm_hand + camera_from_hand[:3, 3]
    return (world_from_camera[:3, :3] @ palm_camera + world_from_camera[:3, 3]).astype(
        np.float64
    )


def find_palm(
    detector: HandDetector, frame: PosedFrame, calibration: WristCameraCalibration
) -> tuple[Hand, NDArray[np.float64]] | None:
    """The hand in a posed wrist frame and its palm in the robot frame."""
    hand = detector.find(frame.image_bgr, time.time())
    if hand is None:
        return None
    palm = palm_in_world(hand, calibration, calibration.world_from_camera(frame.tool))
    return None if palm is None else (hand, palm)


@dataclass
class GestureWatcher:
    """Feed it frames; `poll` returns a GestureEvent once, until `rearm`."""

    wrist_camera: str
    scene: SceneCamera | None = None
    scene_camera_name: str | None = None
    armed: bool = True
    _wrist_detector: HandDetector | None = None
    _scene_detector: HandDetector | None = None
    _steady: HandSteadiness = field(default_factory=lambda: HandSteadiness(HOLD_S))
    _pointing: PointingClassifier = field(default_factory=PointingClassifier)
    _line: SteadyLineLock = field(default_factory=lambda: SteadyLineLock(POINT_HOLD_S))
    _pixel_line: SteadyPixelRayLock = field(
        default_factory=lambda: SteadyPixelRayLock(POINT_HOLD_S)
    )
    _last_run: dict[str, float] = field(default_factory=dict)
    _pending: GestureEvent | None = None
    _quiet_until: float = 0.0
    last_wrist_pose: HandPose | None = None
    """For the GUI overlay: what the wrist camera last classified."""
    last_scene_hand: Hand | None = None
    last_scene_pointing: bool = False
    last_scene_progress: float = 0.0
    last_scene_locked: bool = False
    last_scene_seen_s: float = 0.0

    def __post_init__(self) -> None:
        if self.scene_camera_name is None and self.scene is not None:
            self.scene_camera_name = self.scene.name
        self._wrist_detector = HandDetector()
        if self.scene is not None or self.scene_camera_name is not None:
            self._scene_detector = HandDetector()

    def rearm(self, quiet_s: float = COOLDOWN_S) -> None:
        self._steady.reset()
        self._line.reset()
        self._pixel_line.reset()
        self._pending = None
        self.last_scene_locked = False
        self.last_scene_progress = 0.0
        self._quiet_until = time.time() + quiet_s
        self.armed = True

    def poll(self) -> GestureEvent | None:
        event, self._pending = self._pending, None
        if event is not None:
            self.armed = False
        return event

    def _due(self, camera: str) -> bool:
        now = time.time()
        if not self.armed or now < self._quiet_until or self._pending is not None:
            return False
        if now - self._last_run.get(camera, 0.0) < WATCH_EVERY_S:
            return False
        self._last_run[camera] = now
        return True

    def _scene_due(self, now: float) -> bool:
        if now - self._last_run.get("scene", 0.0) < WATCH_EVERY_S:
            return False
        self._last_run["scene"] = now
        return True

    async def feed_wrist(self, image_bgr: NDArray[np.uint8]) -> None:
        """A wrist frame (only while the arm is idle at the observe pose)."""
        if not self._due("wrist") or self._wrist_detector is None:
            return
        detector = self._wrist_detector
        hand = await asyncio.to_thread(detector.find, image_bgr, time.time())
        pose = None if hand is None else classify_pose(hand)
        self.last_wrist_pose = pose
        hand_out = pose in (HandPose.OPEN, HandPose.CURLED)
        if not self._steady.update(
            hand if hand_out else None, pose if hand_out else None, time.time()
        ):
            return
        kind: GestureKind = "open_hand" if pose == HandPose.OPEN else "cupped_hand"
        # The palm's 3D position is measured afresh from a posed frame when
        # the hand-over starts (this frame isn't paired with the arm's pose).
        self._pending = GestureEvent(kind, self.wrist_camera, time.time())

    async def feed_scene(
        self, image_bgr: NDArray[np.uint8], *, allow_trigger: bool = True
    ) -> None:
        """A scene frame: updates live pointing-ray overlay and locks steady points."""
        if self._scene_detector is None:
            return
        now = time.time()
        if not self._scene_due(now):
            return
        detector = self._scene_detector
        hand = await asyncio.to_thread(detector.find, image_bgr, now)
        pointing, _ = self._pointing.update(hand)
        self.last_scene_pointing = pointing
        self.last_scene_hand = hand if pointing else None
        self.last_scene_seen_s = now

        can_lock = (
            allow_trigger
            and self.armed
            and now >= self._quiet_until
            and self._pending is None
        )
        if not can_lock or not pointing or hand is None:
            self._line.reset()
            self._pixel_line.reset()
            self.last_scene_progress = 0.0
            if not pointing:
                self.last_scene_locked = False
            return

        cam_name = (
            self.scene.name
            if self.scene is not None
            else (self.scene_camera_name or "scene")
        )
        if self.scene is not None:
            calibration = self.scene.calibration
            ray = pointing_ray(
                hand, calibration.intrinsics, calibration.world_from_camera(FIXED_POSE)
            )
            steady = self._line.update(ray, now)
            self.last_scene_progress = self._line.progress(now)
            if steady is None:
                return
            self.last_scene_locked = True
            ray_img = draw_index_ray(image_bgr, hand, locked=True, progress=1.0)
            self._pending = GestureEvent(
                "pointing",
                cam_name,
                now,
                pointed_table_m=table_point(steady),
                annotated_jpeg=encode_jpeg(ray_img),
            )
            return

        ray_2d = pointing_ray_2d(hand)
        diag = float(np.hypot(*image_bgr.shape[:2]))
        steady_2d = self._pixel_line.update(ray_2d, diag, now)
        self.last_scene_progress = self._pixel_line.progress(now)
        if steady_2d is None:
            return
        self.last_scene_locked = True
        ray_img = draw_index_ray(image_bgr, hand, locked=True, progress=1.0)
        self._pending = GestureEvent(
            "pointing",
            cam_name,
            now,
            pointed_table_m=None,
            annotated_jpeg=encode_jpeg(ray_img),
        )

    def annotate_scene(
        self, image_bgr: NDArray[np.uint8], now: float | None = None
    ) -> NDArray[np.uint8] | None:
        """Return `image_bgr` with the index-finger ray drawn when actively pointing."""
        t = time.time() if now is None else now
        if (
            not self.last_scene_pointing
            or self.last_scene_hand is None
            or (t - self.last_scene_seen_s) > SCENE_RAY_FRESH_S
        ):
            return None
        return draw_index_ray(
            image_bgr,
            self.last_scene_hand,
            locked=self.last_scene_locked,
            progress=self.last_scene_progress,
        )

    def close(self) -> None:
        for detector in (self._wrist_detector, self._scene_detector):
            if detector is not None:
                detector.close()
