"""Test pointing, the scene memory and object finding on the laptop camera.

No robot needed. Uses the same pieces as find_target.py: the MediaPipe hand
detector, the pointing gesture classifier, the 3D pointing line, the 1.5 s
steady-line lock and the vision model.

Scene memory: every few seconds, in the background, the vision model lists the
objects in view. The memory remembers each one by its direction from the
camera and shows them, numbered, with their left-to-right order and which lies
between which. Each listing also judges what the person is likely doing and may want
next, given what they were doing before and recent events; that context feeds
the hand decisions and the answers. Type a question in the terminal ("what is
between the mouse and the bottle?", "what am I doing?") and it is answered from
those facts.

Pointing: point at an object until the line locks. If the line runs into a
remembered item, that item is chosen at once, with no model call. Otherwise the
frame, with the line drawn on it, goes to the vision model. Lower your hand
before the next point. Results are saved under runs/laptop-*.

Handing over: hold your hand still in one pose for 2 seconds, not pointing and
not palm-down (a palm-down hand is resting, not presenting). The
vision model looks at a close-up of the hand and the scene memory and decides:
an empty open palm means "give me something" (it picks the item you most
likely want, such as one you just pointed at or asked about, and highlights
it); a hand holding an object, or an object resting on the palm, means "take
this" (it says where to put it: back where it came from if it was taken from
the table, else a spot beside a remembered item). One decision per held-out
hand. Nothing moves; the decision is shown and printed.

What it can't test: anything the arm does (following, sweeping, picking).
The laptop camera's lens is estimated, so the drawn line is approximate, and
directions are as seen from the laptop camera.
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from cyclopts import App, Parameter
from numpy.typing import NDArray
from point_and_pick.box_follower import BoxFollower
from point_and_pick.hand_detector import (
    DETECTION_CONFIDENCE,
    TRACKING_CONFIDENCE,
    Hand,
    HandDetector,
)
from point_and_pick.hand_state import (
    HandPose,
    HandSteadiness,
    classify_pose,
    hand_box,
    palm_facing,
)
from point_and_pick.laptop_camera import (
    TYPICAL_HORIZONTAL_FOV_DEG,
    LaptopCamera,
    StationCamera,
    default_device,
    estimated_calibration,
    horizontal_fov_from_file,
)
from point_and_pick.object_finder import (
    FoundObject,
    HandIntent,
    LineAnswer,
    ObjectFinder,
    Provider,
)
from point_and_pick.object_tracker import (
    BoxTracker,
    TrackerKind,
    draw_track,
    refind_box,
)
from point_and_pick.pointing import Ray
from point_and_pick.pointing_lock import SteadyLineLock
from point_and_pick.pointing_view import (
    PointingTracker,
    draw_ray,
    put_status,
    ray_pixels,
)
from point_and_pick.scene_memory import first_item_on_line
from point_and_pick.scene_watcher import (
    DEFAULT_INTERVAL_S,
    QuestionReader,
    SceneWatcher,
    draw_memory,
)
from point_and_pick.skills.context_get import scene_context
from point_and_pick.skills.events import AgentEvent, EventQueue
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua.client.environment import load_environment

WINDOW = "laptop pointing"
CALIBRATION_DIRECTORY = Path(__file__).resolve().parent / "calibration"
RUNS_DIRECTORY = Path(__file__).resolve().parent / "runs"
LINE_LENGTH_M = 1.5
"""How far the line is drawn past the fingertip, for the model and the preview."""
RESULT_SECONDS = 4.0
INTENT_SECONDS = 8.0
"""How long a hand decision stays on screen."""

command_line = App(help=__doc__, version_flags=())


@command_line.default
def main(
    *,
    device: Annotated[
        str | None, Parameter(help="Camera device. Defaults to the built-in camera.")
    ] = None,
    hfov_deg: Annotated[
        float, Parameter(help="The camera's horizontal field of view, in degrees.")
    ] = TYPICAL_HORIZONTAL_FOV_DEG,
    station_camera: Annotated[
        str | None,
        Parameter(
            help="Read this station camera instead (e.g. sim_wrist, sim_scene). "
            "Its lens comes from calibration/<name>_camera.json when that exists."
        ),
    ] = None,
    detection_confidence: Annotated[
        float, Parameter(help="MediaPipe confidence to find a new hand, 0 to 1.")
    ] = DETECTION_CONFIDENCE,
    tracking_confidence: Annotated[
        float,
        Parameter(help="MediaPipe confidence to keep tracking a found hand, 0 to 1."),
    ] = TRACKING_CONFIDENCE,
    smooth: Annotated[
        bool,
        Parameter(
            negative="--no-smooth",
            help="Smooth landmarks over time (One Euro filter). --no-smooth to compare.",
        ),
    ] = True,
    scene: Annotated[
        bool,
        Parameter(
            negative="--no-scene",
            help="Keep a scene memory from background vision-model listings.",
        ),
    ] = True,
    scene_interval_s: Annotated[
        float, Parameter(help="Seconds between background scene listings.")
    ] = DEFAULT_INTERVAL_S,
    ask: Annotated[
        bool,
        Parameter(
            negative="--no-ask",
            help="Ask the vision model about a locked line no remembered item explains.",
        ),
    ] = True,
    track: Annotated[
        bool,
        Parameter(
            help="Track the chosen object's box afterwards (on hold; off by default)."
        ),
    ] = False,
    tracker_kind: Annotated[
        TrackerKind,
        Parameter(name="--tracker", help="Box tracker for --track: vit or csrt."),
    ] = "vit",
    provider: Annotated[Provider, Parameter(help="Vision model provider.")] = "gemini",
    model: Annotated[
        str | None, Parameter(help="Model ID. Defaults to the provider's default.")
    ] = None,
) -> None:
    load_environment()
    camera: LaptopCamera | StationCamera
    if station_camera is not None:
        camera = StationCamera(station_camera)
        lens_file = CALIBRATION_DIRECTORY / f"{station_camera}_camera.json"
        if lens_file.exists():
            hfov_deg = horizontal_fov_from_file(lens_file)
            print(f"Lens from {lens_file.name}: {hfov_deg:.1f} deg across")
    else:
        camera = LaptopCamera(device or default_device())
    detector = HandDetector(
        detection_confidence=detection_confidence,
        tracking_confidence=tracking_confidence,
        smooth=smooth,
    )
    finder = ObjectFinder(provider, model)
    session: LaptopSession | None = None
    print("Point at something the camera can see. Q in the window to quit.")
    if scene:
        print("Type a question about the objects here and press Enter at any time.")
    try:
        for image, captured in camera.frames():
            if session is None:
                height, width = image.shape[:2]
                session = LaptopSession(
                    calibration=estimated_calibration(width, height, hfov_deg),
                    detector=detector,
                    finder=finder,
                    scene=scene,
                    scene_interval_s=scene_interval_s,
                    ask=ask,
                    box_tracker=BoxTracker(kind=tracker_kind) if track else None,
                )
            cv2.imshow(WINDOW, session.step(image, captured))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        if session is not None:
            session.close()
        camera.close()
        detector.close()
        cv2.destroyAllWindows()


class LaptopSession:
    """Per-frame work: scene memory, pointing, optional tracking, drawing."""

    def __init__(
        self,
        calibration: WristCameraCalibration,
        detector: HandDetector,
        finder: ObjectFinder,
        scene: bool,
        scene_interval_s: float,
        ask: bool,
        box_tracker: BoxTracker | None,
        events: EventQueue | None = None,
        read_questions: bool = True,
    ) -> None:
        """With `events`, gestures are published for an agent to decide on
        (see agent_laptop.py) instead of being decided here. With several
        sessions in one process, only one should read typed questions."""
        self.calibration = calibration
        self.events = events
        self.agent_note: tuple[str, float] | None = None
        self.finder = finder
        self.ask = ask
        self.box_tracker = box_tracker
        self.tracker = PointingTracker(
            calibration, None, None, detector, fixed_world_from_camera=np.eye(4)
        )
        self.watcher = (
            SceneWatcher(finder, calibration, scene_interval_s) if scene else None
        )
        self.questions = QuestionReader() if scene and read_questions else None
        self.follower = BoxFollower(calibration) if scene else None
        self.steady = SteadyLineLock()
        self.waiting_for_release = False
        self.result: tuple[NDArray[np.uint8], float] | None = None
        self.tracked_label = ""
        self.hand_steady = HandSteadiness()
        # One decision per presented hand: cleared when the hand leaves or changes pose.
        self.decided_pose: HandPose | None = None
        self.intent: tuple[HandIntent, float] | None = None
        self.hand_note = ""

    def step(self, image: NDArray[np.uint8], captured: float) -> NDArray[np.uint8]:
        """Process one frame; returns the image to show."""
        now = time.time()
        self._update_scene(image, captured)
        frame = self.tracker.process(image, captured)
        if self.waiting_for_release:
            # One search per point: wait until the hand stops pointing.
            self.waiting_for_release = frame.ray is not None
            line = None
        else:
            line = self.steady.update(frame.locked_ray, captured)

        self._watch_hand(image, frame.hand, now)

        shown = image.copy()
        if self.watcher is not None:
            draw_memory(shown, self.watcher.memory, now)
            current = self.watcher.memory.activity
            if current is not None:
                put_status(shown, f"doing: {current[0]}"[:110], row=3)
        self.tracker.annotate(shown, frame)
        self._track(image, shown)
        self._draw_intent(shown, now)
        if self.agent_note is not None and now - self.agent_note[1] < INTENT_SECONDS:
            put_status(shown, f"agent: {self.agent_note[0]}"[:110], row=4)
        held = self.steady.held_seconds(captured)
        scene_note = (
            ""
            if self.watcher is None
            else f"   scene: {len(self.watcher.memory.visible())} items"
        )
        put_status(
            shown,
            f"{frame.status}   steady: {held:.1f}/{self.steady.steady_seconds:.1f} s"
            f"{scene_note}   Q: quit",
        )
        if line is not None:
            self._on_line(image, line, now)
        if self.result is not None and time.time() - self.result[1] < RESULT_SECONDS:
            return self.result[0]
        return shown

    def show_agent_note(self, text: str) -> None:
        """Show the agent's latest reply on screen (call from any thread)."""
        self.agent_note = (text, time.time())

    def close(self) -> None:
        if self.watcher is not None:
            self.watcher.close()

    def _update_scene(self, image: NDArray[np.uint8], captured: float) -> None:
        if self.watcher is None:
            return
        self.watcher.offer(image, captured)
        update = self.watcher.poll()
        if self.follower is not None:
            if update.listing_frame is not None:
                self.follower.reset(update.listing_frame, self.watcher.memory.visible())
            self.follower.update(image, time.time())
        for item in update.new_items:
            print(f"Remembered: {item.number} {item.label} ({item.side()})")
        if update.activity is not None:
            activity, likely_next = update.activity
            print(
                f"Person seems to be: {activity}"
                + (f" -> next: {likely_next}" if likely_next else "")
            )
        for question, answer in update.answers:
            print(f"Q: {question}\nA: {answer}")
        for intent in update.intents:
            print(f"Hand ({intent.seconds:.1f} s): {intent.summary()}")
            self.intent = (intent, time.time())
            if intent.action != "none":
                self.watcher.memory.note(
                    f"robot decided: {intent.summary()}", time.time()
                )
        for question in self.questions.questions() if self.questions else []:
            print(f"Thinking about: {question}")
            self.watcher.memory.note(f"person asked: {question}", time.time())
            self.watcher.ask(question)

    def _watch_hand(
        self, image: NDArray[np.uint8], hand: Hand | None, now: float
    ) -> None:
        """Ask what a steadily held-out hand wants, once per presentation."""
        if self.watcher is None:
            return
        pose = classify_pose(hand) if hand is not None else None
        facing = (
            palm_facing(hand, self.calibration.intrinsics) if hand is not None else ""
        )
        self.hand_note = "" if hand is None else f"hand: {pose}, palm {facing}"
        if pose != self.decided_pose:
            self.decided_pose = None  # the hand left or changed: allow a new decision
        # Any pose held still triggers a decision, except pointing (handled by
        # the pointing line) and a hand facing down (resting, not presenting).
        presenting = pose is not None and pose != HandPose.POINTING and facing != "down"
        steady = self.hand_steady.update(hand, pose if presenting else None, now)
        if presenting:
            held = self.hand_steady.held_seconds(now)
            self.hand_note += (
                f"   still {held:.1f}/{self.hand_steady.steady_seconds:.0f} s"
            )
        if not steady or self.decided_pose is not None or hand is None:
            return
        x1, y1, x2, y2 = hand_box(hand)
        height, width = image.shape[:2]
        crop = image[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)]
        if crop.size and self.events is not None:
            self.events.publish(
                AgentEvent(
                    "gesture_detected",
                    {
                        "gesture": "hand_held_out",
                        "hand_pose": str(pose),
                        "palm": facing,
                        "scene": scene_context(self.watcher.memory, now),
                    },
                    images={
                        "hand_closeup": _jpeg(_at_least(crop, 640)),
                        "scene_camera": _jpeg(image),
                    },
                )
            )
            print(f"Hand held still ({pose}, palm {facing}); sent to the agent.")
            self.decided_pose = pose
            return
        if crop.size and self.watcher.decide_intent(crop, image):
            print(f"Hand held still ({pose}, palm {facing}); asking what it wants...")
            self.decided_pose = pose

    def _draw_intent(self, shown: NDArray[np.uint8], now: float) -> None:
        if self.intent is None:
            if self.hand_note:
                put_status(shown, self.hand_note, row=2)
            return
        intent, at = self.intent
        if now - at > INTENT_SECONDS:
            self.intent = None
            return
        put_status(shown, intent.summary()[:110], row=2)
        if intent.action == "give" and self.watcher is not None:
            item = self.watcher.memory.item(intent.item_number)
            if item is not None:
                x1, y1, x2, y2 = item.box_px
                cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 4)

    def _track(self, image: NDArray[np.uint8], shown: NDArray[np.uint8]) -> None:
        if self.box_tracker is None or not self.box_tracker.tracking:
            return
        state = self.box_tracker.update(image)
        draw_track(shown, state, self.tracked_label)
        if state.lost:
            print(f"Lost the {self.tracked_label} ({self.box_tracker.lost_reasons()}).")
            self.box_tracker.stop()

    def _on_line(self, image: NDArray[np.uint8], line: Ray, now: float) -> None:
        print(
            f"Line locked: from {np.round(line.origin * 1000).astype(int)} mm "
            f"(camera frame), direction {np.round(line.direction, 2)}"
        )
        self.steady.reset()
        self.waiting_for_release = True
        shown, found = _choose(
            image,
            line,
            self.calibration,
            self.watcher,
            self.finder if self.ask else None,
            now,
        )
        self.result = (shown, time.time())
        if found is not None and self.watcher is not None:
            self.watcher.memory.note(f"person pointed at {found.label}", time.time())
        if found is not None and self.events is not None and self.watcher is not None:
            item = next(
                (i for i in self.watcher.memory.visible() if i.box_px == found.box_px),
                None,
            )
            self.events.publish(
                AgentEvent(
                    "gesture_detected",
                    {
                        "gesture": "pointing",
                        "pointed_at": {
                            "item": item.number if item is not None else None,
                            "label": found.label,
                        },
                        "scene": scene_context(self.watcher.memory, now),
                    },
                    images={"scene_camera": _jpeg(shown)},
                )
            )
        if found is not None and self.box_tracker is not None:
            self.tracked_label = _start_tracking(
                self.box_tracker, (image, found), image
            )
            self.result = None


def _choose(
    image: NDArray[np.uint8],
    line: Ray,
    calibration: WristCameraCalibration,
    watcher: SceneWatcher | None,
    finder: ObjectFinder | None,
    now: float,
) -> tuple[NDArray[np.uint8], FoundObject | None]:
    """The object the locked line points at: a remembered one, else the model's pick."""
    end = line.origin + LINE_LENGTH_M * line.direction
    with_line = image.copy()
    draw_ray(with_line, calibration, np.eye(4), line, end)
    shown = with_line.copy()

    if watcher is not None:
        item = first_item_on_line(
            watcher.memory.visible(), ray_pixels(calibration, np.eye(4), line, end)
        )
        if item is not None:
            x1, y1, x2, y2 = item.box_px
            cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 3)
            put_status(
                shown, f"{item.number} {item.label}   (known item, no model call)"
            )
            print(f"Pointing at remembered item {item.number}: {item.label}")
            return shown, FoundObject(label=item.label, box_px=item.box_px)

    if finder is None:
        put_status(shown, "line locked (no remembered item on it; model off)")
        return shown, None
    asking = shown.copy()
    put_status(asking, f"asking {finder.model}...")
    cv2.imshow(WINDOW, asking)
    cv2.waitKey(1)
    answer = asyncio.run(finder.find_along_line([with_line]))
    if answer.found is not None:
        x1, y1, x2, y2 = answer.found.box_px
        cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 3)
        put_status(shown, f"{answer.found.label}   ({answer.seconds:.1f} s)")
        print(
            f"Found: {answer.found.label}, box {answer.found.box_px} ({answer.seconds:.1f} s)"
        )
    else:
        put_status(shown, f"nothing found: {answer.reason}")
        print(f"Nothing found: {answer.reason} ({answer.seconds:.1f} s)")
    _save(with_line, shown, answer)
    return shown, answer.found


def _start_tracking(
    box_tracker: BoxTracker,
    pending: tuple[NDArray[np.uint8], FoundObject],
    image: NDArray[np.uint8],
) -> str:
    """Re-find the chosen object in the newest frame and start tracking it."""
    seen_image, found = pending
    refound = refind_box(seen_image, found.box_px, image)
    box_tracker.start(image, refound.box if refound is not None else found.box_px)
    return found.label


def _save(
    with_line: NDArray[np.uint8], shown: NDArray[np.uint8], answer: LineAnswer
) -> None:
    RUNS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stem = RUNS_DIRECTORY / f"laptop-{time.strftime('%Y%m%d-%H%M%S')}"
    cv2.imwrite(f"{stem}-line.jpg", with_line)
    cv2.imwrite(f"{stem}-result.jpg", shown)
    Path(f"{stem}.json").write_text(
        json.dumps(
            {
                "found": None if answer.found is None else answer.found.__dict__,
                "reason": answer.reason,
                "seconds": answer.seconds,
                "model_answer": answer.raw,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    command_line()


def _jpeg(image: NDArray[np.uint8]) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("could not encode the image")
    return encoded.tobytes()


def _at_least(image: NDArray[np.uint8], size_px: int) -> NDArray[np.uint8]:
    """Enlarge a small crop so the model sees the hand's shape clearly."""
    scale = size_px / max(image.shape[:2])
    if scale <= 1:
        return image
    return np.asarray(
        cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
        dtype=np.uint8,
    )
