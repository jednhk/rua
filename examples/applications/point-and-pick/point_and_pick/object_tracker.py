"""Find an object again after a delay, then track its box frame by frame.

Re-finding: the vision model boxed the object in an earlier photo. By the time
we're ready (the model took a few seconds, or the arm moved back to that
photo's pose), the object may sit a little elsewhere in the image. Matching the
object's appearance inside a search window around its old box re-finds it in
milliseconds, with no model call.

Tracking: OpenCV's ViT tracker (`cv2.TrackerVit`, model from the OpenCV zoo)
follows the box; CSRT is available for comparison. Every box it reports is
checked against reference views of the object, the pivots:

- the origin: the object as the vision model boxed it, kept for the whole run;
- recent views: up to four snapshots from confident frames that look
  noticeably different from the views already kept (tilted, closer, further).

A box must look like one of the pivots (colour histogram similarity, which
ignores rotation and size). That catches a tracker that has latched onto a
passing hand or slid onto the table, even while it reports high confidence.
When the tracker loses the object, every pivot is used to search for it again.
"""

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/vittrack.onnx"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx"
)

MATCH_ACCEPT = 0.6
"""Template correlation needed to accept a re-found box (1.0 is a perfect match)."""
SEARCH_SCALE = 2.5
"""The search window is this many times the box's size, around its centre."""

APPEARANCE_MIN = 0.6
"""Colour similarity a box needs to at least one pivot. On a real frame the
object itself scored 0.90-0.95 (tilted or closer), a box half slid off it 0.63,
the table 0.51, the wall 0.34, the pointing hand 0.30 and a dark shirt 0.0."""
NEW_VIEW_BELOW = 0.9
"""A confident view joins the pivots only if it is less similar than this to
all of them: it shows the object in a way not yet remembered."""
RECENT_PIVOTS = 4
PIVOT_SPACING_FRAMES = 10
"""Confident frames between pivot additions, so they span some time."""

LOST_SCORE = 0.3
CONFIDENT_SCORE = 0.6
MAX_AREA_FRACTION = 0.6
"""A box covering more of the image than this has latched onto the scene."""
MAX_GROWTH_PER_FRAME = 2.0
"""Real objects don't change size this fast between frames. (No limit on total
growth: an object grows a lot as the gripper approaches it.)"""
RECOVER_AFTER_FRAMES = 3
RECOVERY_SEARCH_SCALE = 4.0
RECOVERY_SIZES = (0.75, 1.0, 1.33)
LOST_AFTER_FRAMES = 45
"""Bad frames in a row (about 1.5 s at 30 fps), with failed recoveries."""

type Box = tuple[int, int, int, int]
"""(x1, y1, x2, y2) in pixels."""
type TrackerKind = Literal["vit", "csrt"]


def colour_signature(crop: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Hue-saturation histogram: unaffected by rotation and size, mildly by light."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(histogram, histogram)
    return np.asarray(histogram, dtype=np.float32)


def similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """-1 to 1; 1 means identical colour make-up."""
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


@dataclass(frozen=True)
class Pivot:
    crop: NDArray[np.uint8]
    signature: NDArray[np.float32]

    @classmethod
    def of(cls, image: NDArray[np.uint8], box: Box) -> "Pivot | None":
        x1, y1, x2, y2 = _clip(box, image.shape)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = image[y1:y2, x1:x2].copy()
        return cls(crop=crop, signature=colour_signature(crop))


@dataclass
class PivotBank:
    """The origin view, kept for the whole run, plus a few recent distinct views."""

    origin: Pivot
    recent: deque = field(default_factory=lambda: deque(maxlen=RECENT_PIVOTS))

    @property
    def all(self) -> list[Pivot]:
        return [self.origin, *self.recent]

    def likeness(self, crop: NDArray[np.uint8]) -> float:
        """How much `crop` looks like the object: its best similarity to a pivot."""
        signature = colour_signature(crop)
        return max(similarity(signature, pivot.signature) for pivot in self.all)

    def consider(self, pivot: Pivot) -> bool:
        """Keep `pivot` if it shows a view not yet remembered; True if kept."""
        if (
            max(similarity(pivot.signature, p.signature) for p in self.all)
            >= NEW_VIEW_BELOW
        ):
            return False
        self.recent.append(pivot)
        return True


@dataclass(frozen=True)
class Refound:
    box: Box
    match: float
    """Template correlation of the best match, -1 to 1."""


def refind(
    template: NDArray[np.uint8],
    new_image: NDArray[np.uint8],
    search_center: tuple[float, float],
    search_scale: float = SEARCH_SCALE,
    sizes: tuple[float, ...] = (1.0,),
) -> Refound | None:
    """Where `template` (an object crop) appears near `search_center`, or None.

    `sizes` also tries the template scaled, for an object that came closer or
    went further.
    """
    cx, cy = search_center
    gray = cv2.cvtColor(new_image, cv2.COLOR_BGR2GRAY)
    best: Refound | None = None
    for size in sizes:
        scaled = cv2.resize(template, None, fx=size, fy=size)
        height, width = scaled.shape[:2]
        if height < 8 or width < 8:
            continue
        sx1, sy1, sx2, sy2 = _clip(
            (
                round(cx - search_scale * width / 2),
                round(cy - search_scale * height / 2),
                round(cx + search_scale * width / 2),
                round(cy + search_scale * height / 2),
            ),
            new_image.shape,
        )
        window = gray[sy1:sy2, sx1:sx2]
        if window.shape[0] < height or window.shape[1] < width:
            continue
        scores = cv2.matchTemplate(
            window, cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY), cv2.TM_CCOEFF_NORMED
        )
        _, match, _, (mx, my) = cv2.minMaxLoc(scores)
        if match >= MATCH_ACCEPT and (best is None or match > best.match):
            box = (sx1 + mx, sy1 + my, sx1 + mx + width, sy1 + my + height)
            best = Refound(box=box, match=float(match))
    return best


def refind_box(
    reference_image: NDArray[np.uint8],
    reference_box: Box,
    new_image: NDArray[np.uint8],
    search_scale: float = SEARCH_SCALE,
) -> Refound | None:
    """The object boxed in `reference_image`, located in `new_image`, or None."""
    pivot = Pivot.of(reference_image, reference_box)
    if pivot is None:
        return None
    return refind(pivot.crop, new_image, _center(reference_box), search_scale)


@dataclass(frozen=True)
class TrackState:
    box: Box
    score: float
    """The tracker's own confidence (CSRT: 1 if found, else 0)."""
    likeness: float
    """How much the box looks like the object's pivots, -1 to 1."""
    lost: bool
    """True once the object stayed unseen and couldn't be re-found."""
    recovered: bool = False
    """True on the frame the tracker was restarted from a re-found box."""
    rejected: str = ""
    """Why this frame's box was rejected, if it was."""


class BoxTracker:
    """Box tracking (ViT by default, or CSRT) checked against the object's pivots.

    A box is rejected if the tracker's score is low, if it is implausibly large
    or changed size too fast, or if it doesn't look like any pivot. A rejected
    frame keeps the last good box. After a few bad frames, every pivot is used
    to search near the last good box, at a few sizes, and the tracker restarts
    on the best match that also looks like the object. Only if that keeps
    failing is the object reported lost.
    """

    def __init__(self, model: Path = DEFAULT_MODEL, kind: TrackerKind = "vit") -> None:
        self.kind = kind
        if kind == "vit" and not model.is_file():
            raise FileNotFoundError(
                f"Tracker model not found at {model}. Download it with:\n"
                f"  curl -L -o {model} {MODEL_URL}"
            )
        self._model = model
        self._tracker: cv2.Tracker | None = None
        self._pivots: PivotBank | None = None
        self._bad_frames = 0
        self._confident_frames = 0
        self._reasons: Counter[str] = Counter()
        self.box: Box | None = None

    @property
    def tracking(self) -> bool:
        return self._tracker is not None

    @property
    def pivot_count(self) -> int:
        return 0 if self._pivots is None else len(self._pivots.all)

    def start(self, image: NDArray[np.uint8], box: Box) -> None:
        """Start on `box`, which becomes the origin pivot: the trusted view."""
        origin = Pivot.of(image, box)
        if origin is None:
            raise ValueError(f"The box {box} is too small to track")
        self._pivots = PivotBank(origin=origin)
        self._confident_frames = 0
        self._restart(image, box)

    def update(self, image: NDArray[np.uint8]) -> TrackState:
        if self._tracker is None or self.box is None or self._pivots is None:
            raise RuntimeError("Call start() before update()")
        found, (x, y, w, h) = self._tracker.update(image)
        score = (
            float(self._tracker.getTrackingScore())
            if self.kind == "vit"
            else (1.0 if found else 0.0)
        )
        candidate = (int(x), int(y), int(x + w), int(y + h))
        likeness = -1.0
        if not found or score < LOST_SCORE:
            rejected = "low score"
        else:
            rejected = self._implausible(candidate, image.shape)
            if not rejected:
                crop = _crop(image, candidate)
                likeness = self._pivots.likeness(crop) if crop is not None else -1.0
                if likeness < APPEARANCE_MIN:
                    rejected = "doesn't look like the object"
        if not rejected:
            self._accept(image, candidate, score)
            return TrackState(box=self.box, score=score, likeness=likeness, lost=False)

        self._bad_frames += 1
        self._reasons[rejected] += 1
        if self._bad_frames >= RECOVER_AFTER_FRAMES:
            recovered = self._recover(image)
            if recovered is not None:
                return recovered
        return TrackState(
            box=self.box,
            score=score,
            likeness=likeness,
            lost=self._bad_frames >= LOST_AFTER_FRAMES,
            rejected=rejected,
        )

    def lost_reasons(self) -> str:
        """Why the recent frames were rejected, e.g. "low score x40, ..."."""
        return ", ".join(
            f"{reason} x{count}" for reason, count in self._reasons.most_common()
        )

    def stop(self) -> None:
        self._tracker = None
        self._pivots = None
        self.box = None

    def _accept(self, image: NDArray[np.uint8], box: Box, score: float) -> None:
        self._bad_frames = 0
        self._reasons.clear()
        self.box = box
        if score < CONFIDENT_SCORE or self._pivots is None:
            return
        self._confident_frames += 1
        if self._confident_frames % PIVOT_SPACING_FRAMES == 0:
            pivot = Pivot.of(image, box)
            if pivot is not None:
                self._pivots.consider(pivot)

    def _recover(self, image: NDArray[np.uint8]) -> TrackState | None:
        if self._pivots is None or self.box is None:
            return None
        best: Refound | None = None
        for pivot in self._pivots.all:
            refound = refind(
                pivot.crop,
                image,
                _center(self.box),
                search_scale=RECOVERY_SEARCH_SCALE,
                sizes=RECOVERY_SIZES,
            )
            if refound is not None and (best is None or refound.match > best.match):
                best = refound
        if best is None:
            return None
        crop = _crop(image, best.box)
        likeness = self._pivots.likeness(crop) if crop is not None else -1.0
        if likeness < APPEARANCE_MIN:
            return None  # the shape matched but the colours don't: not our object
        self._restart(image, best.box)
        return TrackState(
            box=self.box,
            score=best.match,
            likeness=likeness,
            lost=False,
            recovered=True,
        )

    def _restart(self, image: NDArray[np.uint8], box: Box) -> None:
        # The ViT and CSRT trackers exist at runtime (opencv-contrib) but not in
        # OpenCV's type stubs.
        if self.kind == "vit":
            params = getattr(cv2, "TrackerVit_Params")()  # noqa: B009
            params.net = str(self._model)
            self._tracker = getattr(cv2, "TrackerVit_create")(params)  # noqa: B009
        else:
            self._tracker = getattr(cv2, "TrackerCSRT_create")()  # noqa: B009
        x1, y1, x2, y2 = box
        self._tracker.init(image, (x1, y1, x2 - x1, y2 - y1))
        self._bad_frames = 0
        self.box = box

    def _implausible(self, box: Box, shape: tuple[int, ...]) -> str:
        area = _area(box)
        if area <= 0:
            return "empty box"
        if area > MAX_AREA_FRACTION * shape[0] * shape[1]:
            return "box covers too much of the image"
        if self.box is not None:
            growth = area / max(_area(self.box), 1)
            if not 1 / MAX_GROWTH_PER_FRAME <= growth <= MAX_GROWTH_PER_FRAME:
                return "box changed size too fast"
        return ""


def draw_track(image: NDArray[np.uint8], state: TrackState, label: str) -> None:
    x1, y1, x2, y2 = state.box
    color = (
        (0, 0, 255)
        if state.lost
        else (0, 255, 0)
        if not state.rejected
        else (0, 200, 255)
    )
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
    text = f"{label}  score {state.score:.2f}  looks {state.likeness:.2f}"
    if state.lost:
        text += "  LOST"
    elif state.recovered:
        text += "  re-acquired"
    elif state.rejected:
        text += f"  ({state.rejected})"
    cv2.putText(
        image, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
    )


def _crop(image: NDArray[np.uint8], box: Box) -> NDArray[np.uint8] | None:
    x1, y1, x2, y2 = _clip(box, image.shape)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image[y1:y2, x1:x2]


def _area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _clip(box: Box, shape: tuple[int, ...]) -> Box:
    height, width = shape[:2]
    x1, y1, x2, y2 = box
    return (
        max(0, min(width, x1)),
        max(0, min(height, y1)),
        max(0, min(width, x2)),
        max(0, min(height, y2)),
    )
