"""Ask a vision model for the box around the object at a marked spot.

The wrist image is sent with the expected target circled. The model answers in
strict JSON: whether an object is there, a short label, and its box as
[ymin, xmin, ymax, xmax] normalized to 0-1000 (the convention Gemini models are
trained on; GPT models follow it from the instructions). The box is converted to
pixels and sanity-checked before use.
"""

import base64
import json
import time
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

type Provider = Literal["openai", "gemini"]
DEFAULT_MODELS: dict[str, str] = {"openai": "gpt-5.4-mini", "gemini": "gemini-4-argon"}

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


@dataclass(frozen=True)
class FoundObject:
    label: str
    box_px: tuple[int, int, int, int]
    """(x1, y1, x2, y2) in image pixels."""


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


def encode_jpeg(image_bgr: NDArray[np.uint8]) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("Could not encode the image")
    return jpeg.tobytes()


class ObjectFinder:
    def __init__(self, provider: Provider, model: str | None = None) -> None:
        self.provider = provider
        self.model = model or DEFAULT_MODELS[provider]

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
                input=[{"role": "user", "content": content}],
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
        from google import genai
        from google.genai import types

        contents: list = []
        for caption, jpeg in captioned_images:
            contents.append(caption)
            contents.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))
        async with genai.Client().aio as client:
            response = await client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=instructions,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                ),
            )
        return response.text or ""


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


def _parse_box(data: dict, width: int, height: int) -> tuple[FoundObject | None, str]:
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
    return FoundObject(label=str(data.get("label", "")), box_px=(x1, y1, x2, y2)), "ok"
