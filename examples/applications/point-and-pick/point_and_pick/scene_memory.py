"""Remember what is on the table and where, from repeated vision-model listings.

Each observation is a label plus a direction from the camera. Directions are
the reliable part of image geometry (they need only the lens and which way the
camera faces); distances are not, so they are not used here. An observation
joins the remembered item with a similar label whose direction is within
`MATCH_ANGLE_DEG`, else it becomes a new item. Relations are worked out from
the directions: left-to-right order, which item lies between two others, and
whether each is left of, ahead of or right of the camera.

Directions are vectors in the camera's world frame. `bearing_deg` and
`elevation_deg` describe them from the observer's point of view: bearing is
positive to the right, elevation positive upwards.
"""

import difflib
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

MATCH_ANGLE_DEG = 6.0
"""Observations within this angle of a remembered item, with a similar label, are
the same item."""
LABEL_MATCH = 0.6
"""How similar two labels must be (0-1) to name the same item."""
AHEAD_DEG = 5.0
"""Bearings within this of straight ahead count as "ahead"."""
BETWEEN_MARGIN_DEG = 2.0
STALE_AFTER_S = 30.0
"""Items unseen this long are kept but marked as possibly gone."""


@dataclass
class Item:
    number: int
    label: str
    direction: NDArray[np.float64]
    """Unit vector from the camera, world frame (x right, y down, z forward for a
    camera that is the world)."""
    box_px: tuple[int, int, int, int]
    """Where it was last seen, in that frame's pixels."""
    times_seen: int = 1
    last_seen: float = 0.0

    @property
    def bearing_deg(self) -> float:
        """Horizontal angle from straight ahead; positive is to the right."""
        x, _, z = self.direction
        return math.degrees(math.atan2(x, z))

    @property
    def elevation_deg(self) -> float:
        x, y, z = self.direction
        return math.degrees(math.atan2(-y, math.hypot(x, z)))

    def side(self) -> str:
        if self.bearing_deg > AHEAD_DEG:
            return "right"
        if self.bearing_deg < -AHEAD_DEG:
            return "left"
        return "ahead"


@dataclass(frozen=True)
class Observation:
    label: str
    direction: NDArray[np.float64]
    box_px: tuple[int, int, int, int]


RECENT_EVENTS = 8
EVENT_MEMORY_S = 300.0
RECENT_ACTIVITIES = 5
SAME_ACTIVITY = 0.8
"""Activity notes at least this similar (0-1) count as the same activity."""


@dataclass
class SceneMemory:
    items: list[Item] = field(default_factory=list)
    events: list[tuple[float, str]] = field(default_factory=list)
    """Recent things the person did (pointed at, asked about), newest last."""
    activities: list[tuple[float, float, str, str]] = field(default_factory=list)
    """(first seen, last seen, activity, likely next), newest last."""
    _next_number: int = 1

    def note_activity(self, activity: str, likely_next: str, time_s: float) -> bool:
        """Record what the person seems to be doing; True if it changed."""
        if not activity:
            return False
        if self.activities and _similar(
            self.activities[-1][2], activity, SAME_ACTIVITY
        ):
            first, _, _, _ = self.activities[-1]
            self.activities[-1] = (first, time_s, activity, likely_next)
            return False
        self.activities.append((time_s, time_s, activity, likely_next))
        del self.activities[:-RECENT_ACTIVITIES]
        return True

    @property
    def activity(self) -> tuple[str, str] | None:
        """(activity, likely next) from the latest listing."""
        if not self.activities:
            return None
        _, _, activity, likely_next = self.activities[-1]
        return activity, likely_next

    def context(self, now: float) -> str:
        """Earlier activity notes and recent events, for the next scene listing."""
        lines = [
            f"- {_span(now, first, last)}: {activity}"
            for first, last, activity, _ in self.activities
        ]
        lines += [
            f"- {now - t:.0f} s ago: {e}"
            for t, e in self.events
            if now - t <= EVENT_MEMORY_S
        ]
        return "\n".join(lines)

    def note(self, event: str, time_s: float) -> None:
        """Remember something the person did, as context for later decisions."""
        self.events.append((time_s, event))
        del self.events[:-RECENT_EVENTS]

    def item(self, number: int) -> Item | None:
        return next((i for i in self.items if i.number == number), None)

    def update(self, observations: list[Observation], time_s: float) -> list[Item]:
        """Fold one listing into memory; returns the items that are new."""
        new_items: list[Item] = []
        claimed: set[int] = set()
        # Match the most confident pairs first, so two similar objects in one
        # listing don't both claim the same remembered item.
        pairs = sorted(
            (
                (_angle_deg(obs.direction, item.direction), index, item.number)
                for index, obs in enumerate(observations)
                for item in self.items
                if _same_label(obs.label, item.label)
            ),
        )
        assignment: dict[int, Item] = {}
        for angle, index, number in pairs:
            if angle > MATCH_ANGLE_DEG or index in assignment or number in claimed:
                continue
            assignment[index] = next(i for i in self.items if i.number == number)
            claimed.add(number)
        for index, obs in enumerate(observations):
            item = assignment.get(index)
            if item is None:
                item = Item(
                    number=self._next_number,
                    label=obs.label,
                    direction=_unit(obs.direction),
                    box_px=obs.box_px,
                    last_seen=time_s,
                )
                self._next_number += 1
                self.items.append(item)
                new_items.append(item)
                continue
            # Running average of the direction steadies it over sightings.
            weight = 1.0 / min(item.times_seen + 1, 10)
            item.direction = _unit(
                (1 - weight) * item.direction + weight * _unit(obs.direction)
            )
            item.box_px = obs.box_px
            item.times_seen += 1
            item.last_seen = time_s
        return new_items

    def current(self, now: float) -> list[Item]:
        """Items seen recently, ordered left to right."""
        return sorted(
            (i for i in self.items if now - i.last_seen <= STALE_AFTER_S),
            key=lambda i: i.bearing_deg,
        )

    def relations(self, now: float) -> list[str]:
        items = self.current(now)
        if not items:
            return []
        lines = ["Left to right: " + ", ".join(f"{i.number} {i.label}" for i in items)]
        for item in items:
            lines.append(
                f"{item.number} {item.label} is {item.side()} of the camera "
                f"({item.bearing_deg:+.0f} deg)"
            )
        # Only each item's immediate neighbours: the left-to-right line above
        # already implies every wider "between".
        for left, middle, right in zip(items, items[1:], items[2:], strict=False):
            if (
                left.bearing_deg + BETWEEN_MARGIN_DEG
                < middle.bearing_deg
                < right.bearing_deg - BETWEEN_MARGIN_DEG
            ):
                lines.append(
                    f"{middle.number} {middle.label} is between {left.number} "
                    f"{left.label} and {right.number} {right.label}"
                )
        return lines

    def facts(self, now: float) -> str:
        """Everything known, as text for the vision model to answer questions from."""
        lines = self.relations(now)
        stale = [i for i in self.items if now - i.last_seen > STALE_AFTER_S]
        for item in stale:
            lines.append(
                f"{item.number} {item.label}: not seen for {now - item.last_seen:.0f} s, "
                "may have moved"
            )
        if self.activities:
            _, _, activity, likely_next = self.activities[-1]
            lines.append(f"The person seems to be: {activity}")
            if likely_next:
                lines.append(f"They may want or do next: {likely_next}")
            earlier = [a for _, _, a, _ in self.activities[:-1]]
            if earlier:
                lines.append("Before that: " + "; then ".join(earlier))
        recent = [(t, e) for t, e in self.events if now - t <= EVENT_MEMORY_S]
        if recent:
            lines.append("Recent events, oldest first:")
            lines.extend(f"- {now - t:.0f} s ago: {e}" for t, e in recent)
        return "\n".join(lines) if lines else "No objects seen yet."


def _span(now: float, first: float, last: float) -> str:
    if round(now - first) == round(now - last):
        return f"{now - first:.0f} s ago"
    return f"{now - first:.0f} s ago to {now - last:.0f} s ago"


def _same_label(a: str, b: str) -> bool:
    return _similar(a, b, LABEL_MATCH)


def _similar(a: str, b: str, threshold: float) -> bool:
    a, b = a.lower().strip(), b.lower().strip()
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= threshold


def _angle_deg(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    cosine = float(np.clip(_unit(a) @ _unit(b), -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _unit(v: NDArray[np.float64]) -> NDArray[np.float64]:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


SNAP_MIN_OFFSET_PX = 40.0
"""Items whose box centre is within this of the line (or half the box's
diagonal, if larger) are on it."""


def first_item_on_line(items: list[Item], line_px: NDArray[np.float64]) -> Item | None:
    """The remembered item the drawn line reaches first, judged in the image.

    `line_px` is the pointing line in image points, from the fingertip outwards
    (see `pointing_view.ray_pixels`). Each item's last box must be from the same
    camera view, as it is for a fixed laptop camera.
    """
    finite = line_px[np.isfinite(line_px).all(axis=1)]
    finite = finite[(np.abs(finite) < 1e6).all(axis=1)]
    if len(finite) < 2:
        return None
    segment_lengths = np.linalg.norm(np.diff(finite, axis=0), axis=1)
    starts = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    best: tuple[float, Item] | None = None
    for item in items:
        x1, y1, x2, y2 = item.box_px
        centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        tolerance = max(SNAP_MIN_OFFSET_PX, 0.5 * math.hypot(x2 - x1, y2 - y1))
        offset, along = _distance_to_polyline(centre, finite, starts)
        if offset <= tolerance and (best is None or along < best[0]):
            best = (along, item)
    return None if best is None else best[1]


def _distance_to_polyline(
    point: NDArray[np.float64], line: NDArray[np.float64], starts: NDArray[np.float64]
) -> tuple[float, float]:
    """(distance from the polyline, distance along it to the closest point)."""
    best = (math.inf, 0.0)
    for index in range(len(line) - 1):
        a, b = line[index], line[index + 1]
        segment = b - a
        length_sq = float(segment @ segment)
        t = (
            0.0
            if length_sq == 0
            else float(np.clip((point - a) @ segment / length_sq, 0, 1))
        )
        closest = a + t * segment
        offset = float(np.linalg.norm(point - closest))
        if offset < best[0]:
            best = (offset, float(starts[index] + t * math.sqrt(length_sq)))
    return best
