"""Keep the scene memory up to date in the background, and answer questions.

Vision-model calls take seconds, so they run on worker threads: the camera
loop hands over its newest frame with `offer`, at most one listing runs at a
time and listings are at least `interval_s` apart, and `poll` folds finished
listings into the memory. Questions typed in the terminal are read on their own
thread and answered from the memory's facts, also without blocking the camera.
"""

import asyncio
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from point_and_pick.object_finder import HandIntent, ObjectFinder, SceneAnswer
from point_and_pick.scene_memory import Item, Observation, SceneMemory
from point_and_pick.wrist_camera import WristCameraCalibration

DEFAULT_INTERVAL_S = 5.0


@dataclass(frozen=True)
class WatcherUpdate:
    new_items: list[Item]
    answers: list[tuple[str, str]]
    """(question, answer) pairs that finished."""
    intents: list[HandIntent]
    activity: tuple[str, str] | None = None
    """(activity, likely next) when what the person is doing has changed."""


@dataclass(frozen=True)
class _Listing:
    future: Future
    world_from_camera: NDArray[np.float64]
    captured: float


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
        self._pending_answers: list[tuple[str, Future]] = []
        self._intent: Future | None = None
        self.listings_done = 0

    def offer(
        self,
        image: NDArray[np.uint8],
        captured: float,
        world_from_camera: NDArray[np.float64] | None = None,
    ) -> None:
        """Start a listing of this frame if none is running and it's time."""
        if (
            self._listing is not None
            or time.time() - self._last_started < self._interval_s
        ):
            return
        self._last_started = time.time()
        frame = image.copy()
        context = self.memory.context(time.time())
        future = self._listings.submit(
            lambda: asyncio.run(self._finder.list_objects(frame, context))
        )
        pose = np.eye(4) if world_from_camera is None else world_from_camera
        self._listing = _Listing(future, pose, captured)

    def poll(self) -> WatcherUpdate:
        """Fold in a finished listing; collect finished answers and hand intents."""
        new_items: list[Item] = []
        changed_activity: tuple[str, str] | None = None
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
                new_items = self.memory.update(observations, listing.captured)
                if self.memory.note_activity(
                    answer.activity, answer.likely_next, listing.captured
                ):
                    changed_activity = (answer.activity, answer.likely_next)
                self.listings_done += 1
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
        )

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


def draw_memory(image: NDArray[np.uint8], memory: SceneMemory, now: float) -> None:
    """Thin boxes with item numbers, and the relations in the bottom-left corner."""
    for item in memory.current(now):
        x1, y1, x2, y2 = item.box_px
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 200, 0), 1)
        cv2.putText(
            image,
            f"{item.number} {item.label}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            1,
        )
    lines = memory.relations(now)
    height = image.shape[0]
    for row, text in enumerate(reversed(lines[:7])):
        cv2.putText(
            image,
            text,
            (10, height - 15 - 22 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 200, 0),
            2,
        )
