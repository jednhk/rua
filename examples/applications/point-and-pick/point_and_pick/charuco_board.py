"""The printed ChArUco calibration board: define it, print it, find it in an image.

A ChArUco board is a chessboard with ArUco markers in the white squares. Each
corner has an ID, so the board is still usable when it is partly out of view,
which happens a lot with a wrist camera close to the table.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

MINIMUM_CORNERS = 8
"""Fewer corners than this gives a poorly constrained board pose."""


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 7
    squares_y: int = 5
    square_length_m: float = 0.025
    marker_length_m: float = 0.018
    dictionary: str = "DICT_5X5_100"

    def build(self) -> cv2.aruco.CharucoBoard:
        dictionary = cv2.aruco.getPredefinedDictionary(
            getattr(cv2.aruco, self.dictionary)
        )
        return cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_length_m,
            self.marker_length_m,
            dictionary,
        )

    def with_measured_square(self, square_length_m: float) -> "BoardSpec":
        """Rescale to the square size measured on the printout.

        Printers often scale pages slightly, and every distance the calibration
        reports is proportional to this number, so measure it with a ruler.
        """
        scale = square_length_m / self.square_length_m
        return BoardSpec(
            squares_x=self.squares_x,
            squares_y=self.squares_y,
            square_length_m=square_length_m,
            marker_length_m=self.marker_length_m * scale,
            dictionary=self.dictionary,
        )

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "BoardSpec":
        return cls(**data)


@dataclass(frozen=True)
class BoardDetection:
    corner_ids: NDArray[np.int32]
    object_points: NDArray[np.float32]
    """Corner positions on the board, in metres, board frame (Nx3)."""
    image_points: NDArray[np.float32]
    """The same corners in the image, in pixels (Nx2)."""

    @property
    def corner_count(self) -> int:
        return len(self.corner_ids)


class BoardFinder:
    def __init__(self, spec: BoardSpec) -> None:
        self.spec = spec
        self._board = spec.build()
        self._detector = cv2.aruco.CharucoDetector(self._board)

    def find(self, image_bgr: NDArray[np.uint8]) -> BoardDetection | None:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = self._detector.detectBoard(gray)
        if ids is None or len(ids) < MINIMUM_CORNERS:
            return None
        # OpenCV's stubs expect a sequence of corner arrays; a ChArUco detector gives one array.
        object_points, image_points = self._board.matchImagePoints(corners, ids)  # ty: ignore[no-matching-overload]
        return BoardDetection(
            corner_ids=np.asarray(ids, dtype=np.int32).reshape(-1),
            object_points=object_points.reshape(-1, 3).astype(np.float32),
            image_points=image_points.reshape(-1, 2).astype(np.float32),
        )


def draw_detection(
    image_bgr: NDArray[np.uint8], detection: BoardDetection
) -> NDArray[np.uint8]:
    annotated = image_bgr.copy()
    cv2.aruco.drawDetectedCornersCharuco(
        annotated,
        detection.image_points.reshape(-1, 1, 2),
        detection.corner_ids.reshape(-1, 1),
        (0, 255, 0),
    )
    return annotated


def write_printable_board(
    spec: BoardSpec, path: Path, dots_per_inch: int = 300
) -> None:
    """Write a PNG that prints at true scale when printed at 100% / "actual size"."""
    pixels_per_metre = dots_per_inch / 0.0254
    margin_px = round(0.01 * pixels_per_metre)
    width_px = round(spec.squares_x * spec.square_length_m * pixels_per_metre)
    height_px = round(spec.squares_y * spec.square_length_m * pixels_per_metre)
    image = spec.build().generateImage(
        (width_px + 2 * margin_px, height_px + 2 * margin_px), marginSize=margin_px
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
