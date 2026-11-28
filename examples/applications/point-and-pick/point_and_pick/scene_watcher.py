"""Keep the scene memory up to date in the background, and answer questions.

Vision-model calls take seconds, so they run on worker threads: the camera
loop hands over its newest frame with `offer`, which keeps a snapshot every
SNAPSHOT_EVERY_S. A listing sends two photos, a kept snapshot and the newest
frame, and lists only objects in both; at most one runs at a time and they
start at least `interval_s` apart, and `poll` folds finished
listings into the memory. Questions typed in the terminal are read on their own
thread and answered from the memory's facts, also without blocking the camera.
"""

import asyncio
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from point_and_pick.object_finder import HandIntent, ObjectFinder, SceneAnswer
from point_and_pick.scene_memory import Item, Observation, SceneMemory
from point_and_pick.wrist_camera import WristCameraCalibration

DEFAULT_INTERVAL_S = 15.0
"""How often a scene listing starts (if the previous one has finished)."""
SNAPSHOT_EVERY_S = 7.0
"""How often a frame is kept, to send as the earlier of a listing's two photos."""
MIN_PHOTO_GAP_S = 5.0
"""The earlier photo must be at least this much older than the current one."""
KEPT_SNAPSHOTS = 4


@dataclass(frozen=True)
class WatcherUpdate:
    new_items: list[Item]
    answers: list[tuple[str, str]]
    """(question, answer) pairs that finished."""
    intents: list[HandIntent]
    activity: tuple[str, str] | None = None
    """(activity, likely next) when what the person is doing has changed."""
    listing_frame: NDArray[np.uint8] | None = None
    """The frame a listing that just finished analysed: its boxes are in it."""


@dataclass(frozen=True)
class _Listing:
    future: Future
    world_from_camera: NDArray[np.float64]
    captured: float
    frame: NDArray[np.uint8]


class SceneWatcher:
    def __init__(
        self,
        finder: ObjectFinder,
        calibration: WristCameraCalibration,
        interval_s: float = DEFAULT_INTERVAL_S,
    ) -> None:
        self.memory = SceneMemory()
        self._finder = finder
        self._calibration = calibration
        self._interval_s = interval_s
        self._listings = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene")
        self._answers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="answer")
        self._listing: _Listing | None = None
        self._last_started = -float("inf")
        self._wanted = False
        self._snapshots: deque[tuple[float, NDArray[np.uint8]]] = deque(
            maxlen=KEPT_SNAPSHOTS
        )
        self._pending_answers: list[tuple[str, Future]] = []
        self._intent: Future | None = None
        self.listings_done = 0

    def offer(
        self,
        image: NDArray[np.uint8],
        captured: float,
        world_from_camera: NDArray[np.float64] | None = None,
    ) -> None:
        """Keep a snapshot every SNAPSHOT_EVERY_S, and start a listing of this
        frame plus an earlier snapshot if none is running and it's time."""
        if not self._snapshots or captured - self._snapshots[-1][0] >= SNAPSHOT_EVERY_S:
            self._snapshots.append((captured, image.copy()))
        due = self._wanted or time.time() - self._last_started >= self._interval_s
        if self._listing is not None or not due:
            return
        earlier = next(
            (
                snapshot
                for taken, snapshot in reversed(self._snapshots)
                if captured - taken >= MIN_PHOTO_GAP_S
            ),
            None,
        )
        if earlier is None:  # just started: wait for a photo old enough to compare
            return
        self._last_started = time.time()
        self._wanted = False
        frame = image.copy()
        context = self.memory.context(time.time())
        pose = np.eye(4) if world_from_camera is None else world_from_camera
        future = self._listings.submit(
            lambda: asyncio.run(self._finder.list_objects(earlier, frame, context))
        )
        self._listing = _Listing(future, pose, captured, frame)

    def poll(self) -> WatcherUpdate:
        """Fold in a finished listing; collect finished answers and hand intents."""
        new_items: list[Item] = []
        changed_activity: tuple[str, str] | None = None
        listing_frame: NDArray[np.uint8] | None = None
        if self._listing is not None and self._listing.future.done():
            listing, self._listing = self._listing, None
            try:
                answer: SceneAnswer = listing.future.result()
            except Exception as error:  # a failed call must not stop the camera loop
                print(f"Scene listing failed: {type(error).__name__}: {error}")
            else:
                observations = [
                    Observation(
                        label=found.label,
                        direction=self._direction(
                            found.box_px, listing.world_from_camera
                        ),
                        box_px=found.box_px,
                    )
                    for found in answer.objects
                ]
                new_items = self.memory.update(
                    observations, listing.captured, listing.world_from_camera[:3, :3]
                )
                if self.memory.note_activity(
                    answer.activity, answer.likely_next, listing.captured
                ):
                    changed_activity = (answer.activity, answer.likely_next)
                self.listings_done += 1
                listing_frame = listing.frame
        answered = []
        for question, future in list(self._pending_answers):
            if future.done():
                self._pending_answers.remove((question, future))
                try:
                    answered.append((question, future.result()))
                except Exception as error:
                    answered.append((question, f"(couldn't answer: {error})"))
        intents = []
        if self._intent is not None and self._intent.done():
            future, self._intent = self._intent, None
            try:
                intents.append(future.result())
            except Exception as error:
                print(f"Hand decision failed: {type(error).__name__}: {error}")
        return WatcherUpdate(
            new_items=new_items,
            answers=answered,
            intents=intents,
            activity=changed_activity,
            listing_frame=listing_frame,
        )

    def request_listing(self) -> None:
        """Start a listing at the next frame, without waiting for the interval."""
        self._wanted = True

    def decide_intent(
        self, hand_crop: NDArray[np.uint8], full_view: NDArray[np.uint8]
    ) -> bool:
        """Ask in the background what a held-out hand wants; False if one is running."""
        if self._intent is not None:
            return False
        facts = self.memory.facts(time.time())
        crop, view = hand_crop.copy(), full_view.copy()
        self._intent = self._answers.submit(
            lambda: asyncio.run(self._finder.decide_hand_intent(crop, view, facts))
        )
        return True

    def ask(self, question: str) -> None:
        facts = self.memory.facts(time.time())
        future = self._answers.submit(
            lambda: asyncio.run(self._finder.answer_about_scene(question, facts))
        )
        self._pending_answers.append((question, future))

    @property
    def busy(self) -> bool:
        return self._listing is not None

    def close(self) -> None:
        self._listings.shutdown(wait=False, cancel_futures=True)
        self._answers.shutdown(wait=False, cancel_futures=True)

    def _direction(
        self, box: tuple[int, int, int, int], world_from_camera: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        # The box centre gives the direction. (For distance, the bottom centre,
        # where the object meets the table, would be the better point.)
        x1, y1, x2, y2 = box
        in_camera = self._calibration.direction_in_camera(
            ((x1 + x2) / 2, (y1 + y2) / 2)
        )
        return world_from_camera[:3, :3] @ in_camera


class QuestionReader:
    """Reads questions typed in the terminal on a background thread."""

    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True, name="questions").start()

    def questions(self) -> list[str]:
        found = []
        while not self._queue.empty():
            found.append(self._queue.get_nowait())
        return found

    def _read(self) -> None:
        while True:
            try:
                line = input()
            except EOFError:
                return
            if line.strip():
                self._queue.put(line.strip())


ITEM_COLOURS = (
    (230, 120, 30),   # blue
    (60, 60, 230),    # red
    (40, 170, 40),    # green
    (200, 60, 200),   # magenta
    (0, 140, 255),    # orange
    (200, 200, 0),    # teal
    (120, 40, 140),   # purple
    (40, 100, 160),   # brown
    (160, 160, 160),  # grey
    (90, 200, 200),   # olive
)  # fmt: skip
"""BGR colours, one per item number (repeating after ten)."""
PANEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_SCALE = 0.5
PANEL_LINE_PX = 22
PANEL_PAD_PX = 8
PANEL_MAX_LINES = 9


def item_colour(number: int) -> tuple[int, int, int]:
    return ITEM_COLOURS[(number - 1) % len(ITEM_COLOURS)]


def draw_memory(image: NDArray[np.uint8], memory: SceneMemory, now: float) -> None:
    """A coloured box per visible item, and a white list box in the bottom-left."""
    visible = memory.visible()
    for item in visible:
        colour = item_colour(item.number)
        x1, y1, x2, y2 = item.box_px
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        tag = f"{item.number} {item.label}"
        (tag_w, tag_h), _ = cv2.getTextSize(tag, PANEL_FONT, PANEL_SCALE, 1)
        top = max(0, y1 - tag_h - 8)
        # Keep the label inside the frame when the box touches the right edge.
        tag_x = max(0, min(x1, image.shape[1] - tag_w - 6))
        cv2.rectangle(
            image, (tag_x, top), (tag_x + tag_w + 6, top + tag_h + 8), colour, -1
        )
        cv2.putText(
            image,
            tag,
            (tag_x + 3, top + tag_h + 3),
            PANEL_FONT,
            PANEL_SCALE,
            (255, 255, 255),
            1,
        )
    numbers = {item.number for item in visible}
    lines: list[tuple[str, tuple[int, int, int] | None]] = [
        (f"{item.number} {item.label}: {item.side()}", item_colour(item.number))
        for item in visible
    ]
    lines += [
        (text, None)
        for text in memory.relations(now)
        if " is between " in text and int(text.split()[0]) in numbers
    ]
    _draw_list_box(image, lines[:PANEL_MAX_LINES])


def _draw_list_box(
    image: NDArray[np.uint8], lines: list[tuple[str, tuple[int, int, int] | None]]
) -> None:
    """Black text on a white box in the bottom-left; a colour square marks each item."""
    if not lines:
        return
    swatch = PANEL_LINE_PX - 8
    width = max(
        cv2.getTextSize(text, PANEL_FONT, PANEL_SCALE, 1)[0][0] for text, _ in lines
    )
    box_w = width + swatch + 3 * PANEL_PAD_PX
    box_h = len(lines) * PANEL_LINE_PX + 2 * PANEL_PAD_PX
    height = image.shape[0]
    left, top = 10, height - 10 - box_h
    cv2.rectangle(image, (left, top), (left + box_w, top + box_h), (255, 255, 255), -1)
    cv2.rectangle(image, (left, top), (left + box_w, top + box_h), (180, 180, 180), 1)
    for row, (text, colour) in enumerate(lines):
        baseline = top + PANEL_PAD_PX + (row + 1) * PANEL_LINE_PX - 6
        text_x = left + PANEL_PAD_PX
        if colour is not None:
            cv2.rectangle(
                image,
                (text_x, baseline - swatch + 2),
                (text_x + swatch, baseline + 2),
                colour,
                -1,
            )
        cv2.putText(
            image,
            text,
            (text_x + swatch + PANEL_PAD_PX, baseline),
            PANEL_FONT,
            PANEL_SCALE,
            (30, 30, 30) if colour is not None else (90, 90, 90),
            1,
            cv2.LINE_AA,
        )
