"""Keep scene-memory boxes on their objects between vision-model listings.

Listings are slow (one every 15 s, each 10-15 s old when it arrives), so boxes
would otherwise sit still while objects move. After each listing, the follower
takes a crop of every item from the frame the model saw. Every
`FOLLOW_EVERY_S`, it looks for each crop near the item's last box (template
matching, as `object_tracker.refind` does, a few milliseconds per item) and
moves the box there if it also still looks like the object (colour). An item
that can't be found for `HIDE_AFTER_MISSES` checks in a row (taken away, or
covered) is hidden until a listing sees it again.

The model still names things and adds or confirms objects; this only moves
boxes. It assumes a fixed camera, such as the laptop camera.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from point_and_pick.object_tracker import APPEARANCE_MIN, Pivot, refind, similarity
from point_and_pick.scene_memory import Item
from point_and_pick.wrist_camera import WristCameraCalibration

FOLLOW_EVERY_S = 0.5
CATCH_UP_SEARCH_SCALE = 4.0
"""Search window (times the box size) for the first check after a listing: the
listing's frame is 10-15 s old, so objects may have moved further."""
FOLLOW_SEARCH_SCALE = 2.5
HIDE_AFTER_MISSES = 4
"""About 2 s of failed checks."""


@dataclass
class _Followed:
    item: Item
    pivot: Pivot
    misses: int = 0
    caught_up: bool = False


class BoxFollower:
    def __init__(self, calibration: WristCameraCalibration) -> None:
        self._calibration = calibration
        self._followed: list[_Followed] = []
        self._last_check = -float("inf")

    def reset(self, listing_frame: NDArray[np.uint8], items: list[Item]) -> None:
        """Start following `items` from the frame their boxes were found in."""
        self._followed = []
        for item in items:
            pivot = Pivot.of(listing_frame, item.box_px)
            if pivot is not None:
                self._followed.append(_Followed(item, pivot))
        self._last_check = -float("inf")

    def update(self, image: NDArray[np.uint8], now: float) -> None:
        """Move each followed box to where its object is now; hide lost ones."""
        if now - self._last_check < FOLLOW_EVERY_S:
            return
        self._last_check = now
        for followed in self._followed:
            item = followed.item
            if item.hidden:
                continue
            x1, y1, x2, y2 = item.box_px
            found = refind(
                followed.pivot.crop,
                image,
                ((x1 + x2) / 2, (y1 + y2) / 2),
                FOLLOW_SEARCH_SCALE if followed.caught_up else CATCH_UP_SEARCH_SCALE,
            )
            if found is not None and _looks_like(followed.pivot, image, found.box):
                followed.misses = 0
                followed.caught_up = True
                item.box_px = found.box
                fx1, fy1, fx2, fy2 = found.box
                item.direction = self._calibration.direction_in_camera(
                    ((fx1 + fx2) / 2, (fy1 + fy2) / 2)
                )
                continue
            followed.misses += 1
            if followed.misses >= HIDE_AFTER_MISSES:
                item.hidden = True


def _looks_like(
    pivot: Pivot, image: NDArray[np.uint8], box: tuple[int, int, int, int]
) -> bool:
    candidate = Pivot.of(image, box)
    if candidate is None:
        return False
    return similarity(candidate.signature, pivot.signature) >= APPEARANCE_MIN
