"""Ask a vision model for the box around the object at a marked spot.

The wrist image is sent with the expected target circled. The model answers in
strict JSON: whether an object is there, a short label, and its box as
[ymin, xmin, ymax, xmax] normalized to 0-1000 (the convention Gemini models are
trained on; GPT models follow it from the instructions). The box is converted to
pixels and sanity-checked before use.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from google import genai
    from google.genai import types as genai_types
    from google.genai.client import AsyncClient as GeminiAsyncClient

type Provider = Literal["openai", "gemini"]
# gpt-6-luna: on a real laptop-camera frame its boxes overlapped the object by
# 0.90-0.98 (intersection over union) in about 3-4 s, at about $0.0007 per scene
# listing. gpt-6.1-terra scored 0.92-0.97 at about $0.0044 (six times the cost)
# for no clear gain. gpt-5.4-mini named the right object but its box overlapped
# only 0.16, which is too loose to grasp from.
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-4-hydrogen",
    "openai": "gpt-6-luna",
}

INSTRUCTIONS = """\
You see an image from a camera on a robot arm's wrist, looking down at a table.
A yellow circle marks where a person pointed. Find the single physical object at
or nearest the circle that a robot gripper could pick up. Ignore the robot's own
grey gripper fingers, the table surface, shadows and anything far from the circle.

Answer in JSON with:
- found: true if such an object is at or near the circle, else false
- label: a few words naming the object (empty if not found)
- box_2d: [ymin, xmin, ymax, xmax] of a tight box around that object, each
  normalized to 0-1000 of the image height or width ([0, 0, 0, 0] if not found)
"""

NAMED_INSTRUCTIONS = """\
You see an image from a camera on a robot arm's wrist. Find the single physical
object that best matches the description given. Ignore the robot's own grey
gripper fingers, the table surface, shadows and people. Only say found if the
object is really in view: a similar object of another kind or colour is not it.

Answer in JSON with:
- found: true if the described object is in view, else false
- label: a few words naming the object you found (empty if not found)
- box_2d: [ymin, xmin, ymax, xmax] of a tight box around that object, each
  normalized to 0-1000 of the image height or width ([0, 0, 0, 0] if not found)
- lying_flat: true if the object lies flat on the table, its long side along
  the table (a pen, phone, book, spoon, a box on its side); false if it stands
  upright (a bottle, cup, can, a roll standing on its end)
"""

REBOX_INSTRUCTIONS = """\
You see a close-up crop from a camera on a robot arm's wrist, enlarged. It
shows the object described, roughly in the middle. Draw a tight box around
that one object only: its own visible surfaces, top and sides. Leave out its
shadow on the table, the robot's grey or black gripper fingers (even where
they overlap it), and any other object.

Answer in JSON with:
- found: true if the described object is in the crop, else false
- label: a few words naming it (empty if not found)
- box_2d: [ymin, xmin, ymax, xmax] of the tight box, each normalized to 0-1000
  of the crop height or width ([0, 0, 0, 0] if not found)
"""
REBOX_MARGIN = 0.5
"""Context kept around the first box, as a fraction of its size on each side."""
REBOX_MIN_SIDE_PX = 640
"""The crop is enlarged so its longer side is at least this."""

BOX_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "label": {"type": "string"},
        "box_2d": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["found", "label", "box_2d"],
    "additionalProperties": False,
}


NAMED_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "label": {"type": "string"},
        "box_2d": {"type": "array", "items": {"type": "integer"}},
        "lying_flat": {"type": "boolean"},
    },
    "required": ["found", "label", "box_2d", "lying_flat"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class FoundObject:
    label: str
    box_px: tuple[int, int, int, int]
    """(x1, y1, x2, y2) in image pixels."""
    lying_flat: bool | None = None
    """From a named search: lies flat on the table (a pen) rather than
    standing (a bottle). None when the model wasn't asked."""


@dataclass(frozen=True)
class FinderAnswer:
    found: FoundObject | None
    reason: str
    seconds: float
    raw: str


def mark_target(image_bgr: NDArray[np.uint8], pixel: tuple[float, float]) -> bytes:
    marked = image_bgr.copy()
    center = (round(pixel[0]), round(pixel[1]))
    cv2.circle(marked, center, 40, (0, 220, 255), 4)
    ok, jpeg = cv2.imencode(".jpg", marked, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode the marked image")
    return jpeg.tobytes()


LINE_INSTRUCTIONS = """\
A person pointed along a line, and a camera on a robot arm's wrist took one photo
at each of several stops along that line, nearest to the person first. In every
photo the yellow line is the pointing line and it starts from the person's side.
Find the first physical object the line runs into: one a robot gripper could pick
up, resting on or near the line. Ignore the robot's own grey gripper fingers, the
table surface, cables, shadows, and anything far from the line.

Answer in JSON with:
- found: true if the line runs into such an object in any photo, else false
- image_index: the 0-based index of the photo that shows that object most clearly
  (-1 if not found)
- label: a few words naming the object (empty if not found)
- box_2d: [ymin, xmin, ymax, xmax] of a tight box around the object in that photo,
  each normalized to 0-1000 of the photo's height or width ([0, 0, 0, 0] if not
  found)
"""

LINE_SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "image_index": {"type": "integer"},
        "label": {"type": "string"},
        "box_2d": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["found", "image_index", "label", "box_2d"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class LineAnswer:
    found: FoundObject | None
    image_index: int
    reason: str
    seconds: float
    raw: str


def encode_jpeg(image_bgr: NDArray[np.uint8], *, quality: int = 90) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the image")
    return jpeg.tobytes()


def _encode_vision_jpeg(
    image_bgr: NDArray[np.uint8], *, max_side_px: int = 960, quality: int = 84
) -> bytes:
    """Downscale large frames before sending to the vision model; normalized
    0-1000 bounding boxes map back to the original image dimensions unchanged."""
    height, width = image_bgr.shape[:2]
    longest = max(height, width)
    if longest > max_side_px:
        scale = max_side_px / longest
        image_bgr = np.asarray(
            cv2.resize(
                image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            ),
            dtype=np.uint8,
        )
    return encode_jpeg(image_bgr, quality=quality)


SCENE_INSTRUCTIONS = """\
You get two photos of the same scene from the same camera, a few seconds apart:
Photo 1 is earlier, Photo 2 is now. List every distinct physical object that a
small robot gripper could pick up from a table or desk (things like a phone,
mouse, cup, bottle, pen, stapler, box or toy) in either photo, and say honestly
which photos it is in: look at the same spot in the other photo before saying
it is in both. An object that moved a little between the photos is in both.
Ignore people and hands, furniture, walls, screens, cables, and anything too big
or fixed in place. Give each object a short specific label that tells it apart
from the others (for example "white computer mouse", "black water bottle"). If
two objects are the same kind, add a distinguishing word.

Also judge, from both photos (what changed between them) and the context given
(earlier notes on what the person was doing, and recent events), what the person
is most likely doing now and what they may want or do next. Be specific and
grounded in what you see; say "no person in view" or "unclear" rather than invent.

Answer in JSON with:
- "objects": a list of {label, in_photo_1, in_photo_2, box_2d}: in_photo_1 and
  in_photo_2 say whether the object is visible in each photo, and box_2d is
  [ymin, xmin, ymax, xmax] of a tight box around it in Photo 2 (in Photo 1 if it
  is only there), each normalized to 0-1000 of the image height or width. An
  empty list if there are none.
- "activity": one short sentence on what the person is most likely doing.
- "likely_next": one short sentence on what they may want or do next, naming
  objects from the list where it fits ("" if there is no clear guess).
"""

SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "in_photo_1": {"type": "boolean"},
                    "in_photo_2": {"type": "boolean"},
                    "box_2d": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["label", "in_photo_1", "in_photo_2", "box_2d"],
                "additionalProperties": False,
            },
        },
        "activity": {"type": "string"},
        "likely_next": {"type": "string"},
    },
    "required": ["objects", "activity", "likely_next"],
    "additionalProperties": False,
}

VIEWS_INSTRUCTIONS = """\
You get several photos from one camera on a robot arm, taken one after another
while the robot's base turned: each photo is labelled with its view number and
the turn, in degrees (positive = the robot's left). Neighbouring views overlap
by about a third, so the same object can appear in two of them.

List every distinct physical object a small robot gripper could pick up from
the table (things like a cup, bottle, tape roll, block, pen, box or toy), and
every place on the table something could be put down on or in (a sheet of
paper, the checkerboard calibration sheet, a mat, a tray, a plate, an open
box); name places as such ("checkerboard paper", "blue mat").
Ignore people and hands, furniture, walls, screens, cables, the robot itself
(its gripper, or something it holds, may show at the bottom edge) and anything
else too big or fixed in place. Give each object a short specific label that tells it
apart from the others, with its colour ("red tape roll", "white tape roll").

Each object appears once in your list, in the view where it is most fully and
centrally visible; name the other views it also appears in. Answer in JSON with
"objects": a list of {label, view, box_2d, also_in_views}: view is the view
number, box_2d is [ymin, xmin, ymax, xmax] of a tight box around it in that
view, each normalized to 0-1000 of the image height or width, and
also_in_views lists the other view numbers it appears in. An empty list if
there are none.
"""

VIEWS_SCHEMA = {
    "type": "object",
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "view": {"type": "integer"},
                    "box_2d": {"type": "array", "items": {"type": "integer"}},
                    "also_in_views": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["label", "view", "box_2d", "also_in_views"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["objects"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class ViewObject:
    label: str
    view: int
    """Index into the views passed to `list_views`."""
    box_px: tuple[int, int, int, int]
    also_in_views: tuple[int, ...]


QUESTION_INSTRUCTIONS = """\
You answer questions about objects on a table near a robot, using only the facts
given. Facts list each item's number, label and direction from the camera,
relations between items, what the person seems to be doing, and recent events. Directions are reliable; distances are not given, so
never claim one item is nearer or further unless the facts say so. Answer in one
or two short sentences and name items by number and label. If the facts don't
answer the question, say so.
"""


@dataclass(frozen=True)
class SceneAnswer:
    objects: list[FoundObject]
    activity: str
    """What the person is most likely doing."""
    likely_next: str
    """What they may want or do next."""
    seconds: float
    raw: str


HAND_INTENT_INSTRUCTIONS = """\
A person is holding a hand out, steady, towards a robot arm that can pick up
and place objects on the table. You get a close-up of the hand, the full camera
view, and facts about the table: each remembered item's number, label and
direction, items that may have moved, what the person seems to be doing and
may want next, and recent events (what they pointed at or asked about).

Pay close attention to the hand's shape: it tells you what kind of object the
person expects. An open palm facing up can only take something small or flat
that rests on it, never something big. A cylinder grip (fingers curved round a
gap, thumb opposite) is shaped for a cylindrical object about that wide: a
bottle, cup, can or marker. A pinch is shaped for something small and thin: a
pen, key or coin. A closed fist usually isn't asking for anything. Judge the
shape and size yourself from the close-up; these are only examples.

Decide what the hand is doing and what the robot should do:
- hand_state: "empty_open_palm" (open hand, nothing in it), "holding_object"
  (fingers round an object), "object_on_palm" (an object resting on an open
  hand), or "unclear".
- held_object: a short label for the object in or on the hand ("" if none).
- action: "give" if the person wants something handed to them (an empty open
  palm held out), "take" if they are offering an object to the robot, "none"
  if it isn't clear the person wants anything.
- expected_object: the kind and size of object the hand is shaped for, in a few
  words ("small flat item", "cylinder about 6 cm across", "thin item like a
  pen"); "" if the hand isn't shaped for anything.
- item_number: for "give", the remembered item they most likely want. It must
  fit the hand's shape and size. Among those, prefer one they just pointed at
  or asked about, then one that fits what they are doing or may want next.
  -1 if no remembered item fits the hand.
- place: for "take", where to put the object. If it matches a remembered item
  that may have moved, say "back where item N was". Otherwise describe a spot
  relative to remembered items, such as "right of item 2". "" otherwise.
- reason: one short sentence.
Be conservative: prefer "none" and "unclear" over guessing.
"""

HAND_INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "hand_state": {
            "type": "string",
            "enum": ["empty_open_palm", "holding_object", "object_on_palm", "unclear"],
        },
        "held_object": {"type": "string"},
        "expected_object": {"type": "string"},
        "action": {"type": "string", "enum": ["give", "take", "none"]},
        "item_number": {"type": "integer"},
        "place": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": [
        "hand_state",
        "held_object",
        "expected_object",
        "action",
        "item_number",
        "place",
        "reason",
    ],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class HandIntent:
    hand_state: str
    held_object: str
    expected_object: str
    """What kind and size of object the hand is shaped for."""
    action: str
    """"give", "take" or "none"."""
    item_number: int
    place: str
    reason: str
    seconds: float

    def summary(self) -> str:
        if self.action == "give":
            shaped = (
                f" (hand shaped for: {self.expected_object})"
                if self.expected_object
                else ""
            )
            return f"GIVE item {self.item_number}{shaped}: {self.reason}"
        if self.action == "take":
            return f"TAKE {self.held_object} -> {self.place}: {self.reason}"
        return f"no action ({self.hand_state}): {self.reason}"


class ObjectFinder:
    def __init__(self, provider: Provider = "gemini", model: str | None = None) -> None:
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]
        self._gemini_cache: tuple[str, int, genai.Client] | None = None

    def _gemini_aio(self) -> GeminiAsyncClient:
        from google import genai as genai_mod

        key = os.environ.get("GEMINI_API_KEY", "")
        loop_id = id(asyncio.get_running_loop())
        if (
            self._gemini_cache is None
            or self._gemini_cache[0] != key
            or self._gemini_cache[1] != loop_id
        ):
            self._gemini_cache = (key, loop_id, genai_mod.Client())
        return self._gemini_cache[2].aio

    async def find(
        self, image_bgr: NDArray[np.uint8], target_pixel: tuple[float, float]
    ) -> FinderAnswer:
        """Box the object at a circled spot in one image."""
        jpeg = mark_target(image_bgr, target_pixel)
        started = time.perf_counter()
        raw = await self._ask(
            INSTRUCTIONS,
            [("Find the pointed-at object.", jpeg)],
            BOX_SCHEMA,
            "pointed_object",
        )
        seconds = time.perf_counter() - started
        height, width = image_bgr.shape[:2]
        found, reason = _parse(raw, width, height, target_pixel)
        return FinderAnswer(found=found, reason=reason, seconds=seconds, raw=raw)

    async def find_named(
        self, image_bgr: NDArray[np.uint8], description: str
    ) -> FinderAnswer:
        """Box the object matching `description` ("black water bottle"), if in view."""
        started = time.perf_counter()
        raw = await self._ask(
            NAMED_INSTRUCTIONS,
            [(f"Find: {description}", _encode_vision_jpeg(image_bgr))],
            NAMED_SCHEMA,
            "named_object",
        )
        seconds = time.perf_counter() - started
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return FinderAnswer(None, "the model's answer was not JSON", seconds, raw)
        if not data.get("found"):
            return FinderAnswer(None, "the model did not see it", seconds, raw)
        height, width = image_bgr.shape[:2]
        found, reason = _parse_box(data, width, height, reject_finger=True)
        if found is not None and isinstance(data.get("lying_flat"), bool):
            found = replace(found, lying_flat=data["lying_flat"])
        return FinderAnswer(found, reason, seconds, raw)

    async def rebox(
        self,
        image_bgr: NDArray[np.uint8],
        box_px: tuple[int, int, int, int],
        description: str,
    ) -> FinderAnswer:
        """Box the object again from an enlarged crop around `box_px`.

        A box drawn on the whole frame at close range often takes in part of
        the gripper or the shadow; on a crop the model sees the object large
        and only has to tighten. The answer is in full-image pixels."""
        height, width = image_bgr.shape[:2]
        x1, y1, x2, y2 = box_px
        pad_x = max(round((x2 - x1) * REBOX_MARGIN), 16)
        pad_y = max(round((y2 - y1) * REBOX_MARGIN), 16)
        cx1, cy1 = max(x1 - pad_x, 0), max(y1 - pad_y, 0)
        cx2, cy2 = min(x2 + pad_x, width), min(y2 + pad_y, height)
        crop = image_bgr[cy1:cy2, cx1:cx2]
        scale = max(1.0, REBOX_MIN_SIDE_PX / max(crop.shape[:2]))
        enlarged = cast(
            NDArray[np.uint8],
            cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
        )
        started = time.perf_counter()
        raw = await self._ask(
            REBOX_INSTRUCTIONS,
            [(f"Box: {description}", encode_jpeg(enlarged))],
            BOX_SCHEMA,
            "rebox",
        )
        seconds = time.perf_counter() - started
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return FinderAnswer(None, "the model's answer was not JSON", seconds, raw)
        box = data.get("box_2d", [])
        if not data.get("found") or len(box) != 4:
            return FinderAnswer(
                None, "the model did not see it in the crop", seconds, raw
            )
        ymin, xmin, ymax, xmax = (min(max(int(v), 0), 1000) for v in box)
        crop_w, crop_h = cx2 - cx1, cy2 - cy1
        tight = (
            cx1 + round(xmin / 1000 * crop_w),
            cy1 + round(ymin / 1000 * crop_h),
            cx1 + round(xmax / 1000 * crop_w),
            cy1 + round(ymax / 1000 * crop_h),
        )
        if tight[2] - tight[0] < 4 or tight[3] - tight[1] < 4:
            return FinderAnswer(
                None, f"the box is too small or inverted: {box}", seconds, raw
            )
        found = FoundObject(label=str(data.get("label", "")), box_px=tight)
        return FinderAnswer(found, "ok", seconds, raw)

    async def find_along_line(self, images_bgr: list[NDArray[np.uint8]]) -> LineAnswer:
        """Pick the first object along a drawn pointing line across sweep photos."""
        parts = [
            (
                f"Photo {index} ({'nearest' if index == 0 else 'further'} along the line)",
                encode_jpeg(image),
            )
            for index, image in enumerate(images_bgr)
        ]
        started = time.perf_counter()
        raw = await self._ask(LINE_INSTRUCTIONS, parts, LINE_SCHEMA, "object_on_line")
        seconds = time.perf_counter() - started
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return LineAnswer(None, -1, "the model's answer was not JSON", seconds, raw)
        index = int(data.get("image_index", -1))
        if not data.get("found") or not 0 <= index < len(images_bgr):
            return LineAnswer(
                None, -1, "the model saw no object along the line", seconds, raw
            )
        height, width = images_bgr[index].shape[:2]
        found, reason = _parse_box(data, width, height)
        return LineAnswer(found, index, reason, seconds, raw)

    async def list_objects(
        self,
        earlier_bgr: NDArray[np.uint8],
        image_bgr: NDArray[np.uint8],
        context: str = "",
    ) -> SceneAnswer:
        """Every pickable object in the image, each with a label and a box, plus
        what the person is likely doing and may do next.

        `earlier_bgr` is a photo from a few seconds before: only objects in both
        photos are listed, which drops passing things and one-off misreads;
        boxes are always for `image_bgr`. `context` (earlier activity notes,
        recent events) lets the model reason about what has been happening.
        """
        started = time.perf_counter()
        height, width = image_bgr.shape[:2]
        instructions = SCENE_INSTRUCTIONS
        if context:
            instructions += f"\nContext:\n{context}"
        photos = [
            ("Photo 1 (earlier).", encode_jpeg(earlier_bgr)),
            (
                "Photo 2 (now). List the objects and judge the activity.",
                encode_jpeg(image_bgr),
            ),
        ]
        raw = await self._ask(instructions, photos, SCENE_SCHEMA, "scene_objects")
        seconds = time.perf_counter() - started
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        objects = []
        for entry in data.get("objects", []):
            # Only what both photos show: drops passing things and misreads.
            if not (entry.get("in_photo_1") and entry.get("in_photo_2")):
                continue
            found, _ = _parse_box(entry, width, height)
            if found is not None and found.label.strip():
                objects.append(found)
        return SceneAnswer(
            objects=objects,
            activity=str(data.get("activity", "")).strip(),
            likely_next=str(data.get("likely_next", "")).strip(),
            seconds=seconds,
            raw=raw,
        )

    async def list_views(
        self, views: list[tuple[str, NDArray[np.uint8]]]
    ) -> tuple[list[ViewObject], float]:
        """Pickable objects across several photos of one sweep, in one call.

        `views`: (caption, image) per view, e.g. ("View 2: turned +40 deg").
        Each object comes back once, in the view that shows it best, with the
        other views it is in; the call takes all the photos at once so
        overlapping neighbours aren't listed twice. Returns the objects and
        the call's seconds."""
        started = time.perf_counter()
        photos = [
            (
                f"View {i}. {caption}",
                _encode_vision_jpeg(image, max_side_px=800, quality=82),
            )
            for i, (caption, image) in enumerate(views)
        ]
        raw = await self._ask(VIEWS_INSTRUCTIONS, photos, VIEWS_SCHEMA, "view_objects")
        seconds = time.perf_counter() - started
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        objects = []
        for entry in data.get("objects", []):
            view = entry.get("view")
            if not isinstance(view, int) or not 0 <= view < len(views):
                continue
            height, width = views[view][1].shape[:2]
            found, _ = _parse_box(entry, width, height)
            if found is None or not found.label.strip():
                continue
            objects.append(
                ViewObject(
                    label=found.label.strip(),
                    view=view,
                    box_px=found.box_px,
                    also_in_views=tuple(
                        v for v in entry.get("also_in_views", []) if isinstance(v, int)
                    ),
                )
            )
        return objects, seconds

    async def answer_about_scene(self, question: str, facts: str) -> str:
        """A short answer to `question` from the scene memory's `facts` (no image)."""
        prompt = f"Facts:\n{facts}\n\nQuestion: {question}"
        if self.provider == "openai":
            from openai import AsyncOpenAI

            async with AsyncOpenAI() as client:
                response = await client.responses.create(
                    model=self.model, instructions=QUESTION_INSTRUCTIONS, input=prompt
                )
            return response.output_text.strip()
        from google.genai import types

        aio = self._gemini_aio()
        response = await aio.models.generate_content(
            model=self.model,
            contents=[prompt],
            config=types.GenerateContentConfig(
                system_instruction=QUESTION_INSTRUCTIONS,
                thinking_config=_gemini_thinking_fast(self.model, types),
            ),
        )
        return (response.text or "").strip()

    async def decide_hand_intent(
        self,
        hand_crop: NDArray[np.uint8],
        full_view: NDArray[np.uint8],
        facts: str,
    ) -> HandIntent:
        """Whether a held-out hand wants something given or is offering something,
        and what to give or where to put it, from the scene memory's facts."""
        started = time.perf_counter()
        raw = await self._ask(
            HAND_INTENT_INSTRUCTIONS + "\nFacts:\n" + facts,
            [
                ("Close-up of the hand (enlarged):", encode_jpeg(_enlarged(hand_crop))),
                ("Full camera view:", encode_jpeg(full_view)),
            ],
            HAND_INTENT_SCHEMA,
            "hand_intent",
        )
        seconds = time.perf_counter() - started
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {}
        return HandIntent(
            hand_state=str(data.get("hand_state", "unclear")),
            held_object=str(data.get("held_object", "")),
            expected_object=str(data.get("expected_object", "")),
            action=str(data.get("action", "none")),
            item_number=int(data.get("item_number", -1)),
            place=str(data.get("place", "")),
            reason=str(data.get("reason", "the answer was not readable")),
            seconds=seconds,
        )

    async def _ask(
        self,
        instructions: str,
        captioned_images: list[tuple[str, bytes]],
        schema: dict,
        name: str,
    ) -> str:
        if self.provider == "openai":
            return await self._ask_openai(instructions, captioned_images, schema, name)
        return await self._ask_gemini(instructions, captioned_images, schema)

    async def _ask_openai(
        self,
        instructions: str,
        captioned_images: list[tuple[str, bytes]],
        schema: dict,
        name: str,
    ) -> str:
        from openai import AsyncOpenAI

        content = []
        for caption, jpeg in captioned_images:
            image = f"data:image/jpeg;base64,{base64.standard_b64encode(jpeg).decode()}"
            content.append({"type": "input_text", "text": caption})
            content.append(
                {"type": "input_image", "image_url": image, "detail": "high"}
            )
        async with AsyncOpenAI() as client:
            response = await client.responses.create(
                model=self.model,
                instructions=instructions,
                input=cast(list, [{"role": "user", "content": content}]),
                text={
                    "format": {
                        "type": "json_schema",
                        "name": name,
                        "schema": schema,
                        "strict": True,
                    }
                },
            )
        return response.output_text

    async def _ask_gemini(
        self,
        instructions: str,
        captioned_images: list[tuple[str, bytes]],
        schema: dict,
    ) -> str:
        from google.genai import types

        contents: list = []
        for caption, jpeg in captioned_images:
            contents.append(caption)
            contents.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
        aio = self._gemini_aio()
        response = await aio.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                response_mime_type="application/json",
                response_json_schema=schema,
                thinking_config=_gemini_thinking_fast(self.model, types),
            ),
        )
        return response.text or ""


def _gemini_thinking_fast(
    model: str, types_mod: object
) -> genai_types.ThinkingConfig | None:
    thinking_cls = getattr(types_mod, "ThinkingConfig", None)
    level_cls = getattr(types_mod, "ThinkingLevel", None)
    if thinking_cls is None or level_cls is None:
        return None
    if model.startswith("gemini-4"):
        # Gemini 4 models (including gemini-4-hydrogen) support LOW/MEDIUM/HIGH/XHIGH;
        # MINIMAL is unsupported on Gemini 4 and raises HTTP 400 INVALID_ARGUMENT.
        return cast(
            "genai_types.ThinkingConfig", thinking_cls(thinking_level=level_cls.LOW)
        )
    return None


HAND_CLOSE_UP_MIN_PX = 640


def _enlarged(crop: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Upscale a small hand crop so the fingers' shape is easier to judge."""
    longest = max(crop.shape[:2])
    if longest >= HAND_CLOSE_UP_MIN_PX:
        return crop
    scale = HAND_CLOSE_UP_MIN_PX / longest
    return cast(
        NDArray[np.uint8],
        cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
    )


def _parse(
    raw: str, width: int, height: int, target_pixel: tuple[float, float]
) -> tuple[FoundObject | None, str]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None, "the model's answer was not JSON"
    if not data.get("found"):
        return None, "the model saw no object at the marked spot"
    found, reason = _parse_box(data, width, height)
    if found is None:
        return None, reason
    # The pointing estimate is a few cm off at most; a box far from it is suspect.
    x1, y1, x2, y2 = found.box_px
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if np.hypot(cx - target_pixel[0], cy - target_pixel[1]) > 0.35 * np.hypot(
        width, height
    ):
        return None, "the box is far from where you pointed"
    return found, "ok"


FINGER_REGION_1280 = (630, 460, 990, 720)
"""Soft jaw region in a 1280x720 wrist frame (from mintie/fast_pick hardware measurements)."""
MAX_FINGER_OVERLAP = 0.65


def finger_overlap(
    box_px: tuple[int, int, int, int], width: int = 1280, height: int = 720
) -> float:
    """Fraction of `box_px` area overlapping the wrist camera's fixed gripper jaw."""
    sx, sy = width / 1280.0, height / 720.0
    fx1, fy1, fx2, fy2 = (
        FINGER_REGION_1280[0] * sx,
        FINGER_REGION_1280[1] * sy,
        FINGER_REGION_1280[2] * sx,
        FINGER_REGION_1280[3] * sy,
    )
    x1, y1, x2, y2 = box_px
    ix = max(0.0, min(float(x2), fx2) - max(float(x1), fx1))
    iy = max(0.0, min(float(y2), fy2) - max(float(y1), fy1))
    area = max(1.0, float((x2 - x1) * (y2 - y1)))
    return (ix * iy) / area


def _parse_box(
    data: dict, width: int, height: int, *, reject_finger: bool = False
) -> tuple[FoundObject | None, str]:
    box = data.get("box_2d", [])
    if len(box) != 4:
        return None, f"the model returned a malformed box: {box}"
    ymin, xmin, ymax, xmax = (min(max(int(v), 0), 1000) for v in box)
    x1, x2 = round(xmin / 1000 * width), round(xmax / 1000 * width)
    y1, y2 = round(ymin / 1000 * height), round(ymax / 1000 * height)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None, f"the box is too small or inverted: {box}"
    if (x2 - x1) * (y2 - y1) > 0.6 * width * height:
        return None, "the box covers most of the image; not a single object"
    if (
        reject_finger
        and finger_overlap((x1, y1, x2, y2), width, height) > MAX_FINGER_OVERLAP
    ):
        return None, "the box covers the robot's own gripper finger"
    return FoundObject(label=str(data.get("label", "")), box_px=(x1, y1, x2, y2)), "ok"
