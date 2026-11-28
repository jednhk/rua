"""Where an object's edges are on one image row, from its outline inside a box.

The vision model's box is tight around everything the object covers in the
image, and close up that is not the width the jaws meet. From the pre-grasp
pose of a side grasp the camera is a few centimetres from a bottle and looks
slightly down: its top is nearer and looks wider than the part the fingers
close on, and it leans to one side, so the box was 80-85 mm wide around a 50 mm
bottle and its centre 10-20 mm off the bottle's axis at grip height. So local
code cuts the object out of the box (OpenCV GrabCut, seeded with the box) and
reads its left and right edges on the row where the grip point appears.
"""

import cv2
import numpy as np
from numpy.typing import NDArray

GRABCUT_ROUNDS = 3
ROW_BAND_PX = 4
"""Rows either side of the requested one that are measured too (median)."""
MIN_FILL = 0.15
"""Below this share of the box marked as object, the cut failed."""
BOX_PAD_PX = 6


def object_mask(
    image_bgr: NDArray[np.uint8], box_px: tuple[int, int, int, int]
) -> NDArray[np.bool_] | None:
    """The object's pixels (full image size) inside a slightly padded box, or None."""
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = box_px
    x1, y1 = max(0, x1 - BOX_PAD_PX), max(0, y1 - BOX_PAD_PX)
    x2, y2 = min(width - 1, x2 + BOX_PAD_PX), min(height - 1, y2 + BOX_PAD_PX)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    mask = np.zeros((height, width), np.uint8)
    background = np.zeros((1, 65), np.float64)
    foreground = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            image_bgr,
            mask,
            (x1, y1, x2 - x1, y2 - y1),
            background,
            foreground,
            GRABCUT_ROUNDS,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        return None
    selected = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    if selected[y1:y2, x1:x2].mean() < MIN_FILL:
        return None
    return selected


def span_on_row(
    mask: NDArray[np.bool_],
    row: float,
    box_px: tuple[int, int, int, int],
    near_column: float,
) -> tuple[float, float] | None:
    """Left and right edge (pixels) of the object on `row` (kept inside the box),
    the run of object pixels nearest `near_column`; median over a few rows."""
    x1, y1, x2, y2 = box_px
    centre = round(float(np.clip(row, y1 + ROW_BAND_PX, y2 - 1 - ROW_BAND_PX)))
    spans = []
    for r in range(centre - ROW_BAND_PX, centre + ROW_BAND_PX + 1):
        if not 0 <= r < mask.shape[0]:
            continue
        columns = np.flatnonzero(mask[r, max(0, x1 - BOX_PAD_PX) : x2 + BOX_PAD_PX])
        if columns.size == 0:
            continue
        columns = columns + max(0, x1 - BOX_PAD_PX)
        # Split into runs; keep the one closest to near_column.
        breaks = np.flatnonzero(np.diff(columns) > 1)
        runs = np.split(columns, breaks + 1)
        best = min(
            runs,
            key=lambda run: (
                0.0
                if run[0] <= near_column <= run[-1]
                else min(abs(run[0] - near_column), abs(run[-1] - near_column))
            ),
        )
        spans.append((float(best[0]), float(best[-1] + 1)))
    if not spans:
        return None
    lefts, rights = zip(*spans, strict=True)
    return float(np.median(lefts)), float(np.median(rights))
