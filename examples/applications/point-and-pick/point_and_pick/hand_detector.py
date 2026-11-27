"""Find a hand in a camera frame with MediaPipe's hand landmarker.

Landmark indices follow MediaPipe: 0 wrist, 5/9/13/17 the finger knuckles
(MCP joints), 8 index fingertip. See the MediaPipe hand landmark model card.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from numpy.typing import NDArray

from point_and_pick.landmark_filter import HandSmoother

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
# Strict about finding a hand at all, lenient about keeping one it is tracking:
# a high tracking threshold makes MediaPipe drop its frame-to-frame tracking and
# re-detect from scratch, and every re-detection makes the landmarks jump.
DETECTION_CONFIDENCE = 0.7
PRESENCE_CONFIDENCE = 0.5
TRACKING_CONFIDENCE = 0.5
PALM_LANDMARKS = (0, 5, 9, 13, 17)
SKELETON = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)  # fmt: skip


@dataclass(frozen=True)
class Hand:
    landmarks_px: NDArray[np.float64]
    """21 x 2 image positions in pixels."""
    world_landmarks_m: NDArray[np.float64]
    """21 x 3 positions in metres around the hand's centre, camera-aligned axes."""
    handedness: str
    score: float

    @property
    def palm_center_px(self) -> tuple[float, float]:
        x, y = self.landmarks_px[list(PALM_LANDMARKS)].mean(axis=0)
        return float(x), float(y)


class HandDetector:
    def __init__(
        self,
        model: Path = DEFAULT_MODEL,
        detection_confidence: float = DETECTION_CONFIDENCE,
        presence_confidence: float = PRESENCE_CONFIDENCE,
        tracking_confidence: float = TRACKING_CONFIDENCE,
        smooth: bool = True,
    ) -> None:
        """`smooth` runs the landmarks through One Euro filters (landmark_filter)."""
        if not model.is_file():
            raise FileNotFoundError(
                f"Hand model not found at {model}. Download it with:\n"
                f"  curl -L -o {model} {MODEL_URL}"
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        self._smoother = HandSmoother() if smooth else None

    def find(self, image_bgr: NDArray[np.uint8], timestamp_s: float) -> Hand | None:
        # VIDEO mode needs strictly increasing timestamps.
        timestamp_ms = max(int(timestamp_s * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
        )
        if not result.hand_landmarks:
            if self._smoother is not None:
                self._smoother.reset()
            return None
        height, width = image_bgr.shape[:2]
        landmarks = result.hand_landmarks[0]
        category = result.handedness[0][0]
        pixels = np.array([[p.x * width, p.y * height] for p in landmarks])
        metric = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]])
        if self._smoother is not None:
            pixels, metric = self._smoother.smooth(pixels, metric, timestamp_s)
        return Hand(
            landmarks_px=pixels,
            world_landmarks_m=metric,
            handedness=category.category_name,
            score=float(category.score),
        )

    def close(self) -> None:
        self._landmarker.close()


def draw_hand(image_bgr: NDArray[np.uint8], hand: Hand) -> None:
    points = [tuple(int(v) for v in p) for p in hand.landmarks_px]
    for start, end in SKELETON:
        cv2.line(image_bgr, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(image_bgr, point, 4, (0, 0, 255), -1)
    center = tuple(int(v) for v in hand.palm_center_px)
    cv2.drawMarker(image_bgr, center, (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
