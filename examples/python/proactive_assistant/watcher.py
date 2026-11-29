import hashlib
import io
import logging
import os
from base64 import b64encode
from collections.abc import Mapping, Sequence
from typing import Literal, assert_never

from pydantic import ValidationError

from hebbian_rua import StationClient
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.station_types import CameraUnavailable

from .steps import WatcherDecision

log = logging.getLogger(__name__)

Provider = Literal["openai", "anthropic", "gemini"]

DEFAULT_MODELS: dict[Provider, str] = {
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4.1-mini",
}

_THUMBNAIL_SIZE = (64, 64)
_JPEG_SOI = b"\xff\xd8"
_BYTE_SAMPLE_COUNT = 512


def default_model_for(provider: Provider) -> str:
    return DEFAULT_MODELS[provider]


def configured_api_key(
    provider: Provider, environment: Mapping[str, str] | None = None
) -> str | None:
    env = os.environ if environment is None else environment
    primary_key = env.get(f"{provider.upper()}_API_KEY")
    if primary_key and primary_key.strip():
        return primary_key.strip()
    if provider == "gemini":
        google_key = env.get("GOOGLE_API_KEY")
        if google_key and google_key.strip():
            return google_key.strip()
    return None


async def capture_frames(
    station: StationClient, requested_cameras: Sequence[str] | None = None
) -> dict[str, bytes]:
    if requested_cameras:
        names = [name.strip() for name in requested_cameras if name.strip()]
    else:
        names = await station.camera_names()

    frames: dict[str, bytes] = {}
    for name in names:
        try:
            snapshot = await station.camera_jpeg(name)
        except CameraUnavailable as error:
            log.warning("Camera '%s' unavailable: %s", name, error)
            continue
        frames[name] = snapshot.jpeg
    return frames


def _pillow_pixel_delta(prev_bytes: bytes, curr_bytes: bytes) -> float | None:
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return None
    try:
        with (
            Image.open(io.BytesIO(prev_bytes)) as prev_image,
            Image.open(io.BytesIO(curr_bytes)) as curr_image,
        ):
            prev_gray = prev_image.convert("L").resize(_THUMBNAIL_SIZE)
            curr_gray = curr_image.convert("L").resize(_THUMBNAIL_SIZE)
            diff = ImageChops.difference(prev_gray, curr_gray)
            histogram = diff.histogram()
    except (OSError, ValueError):
        return None
    total_pixels = _THUMBNAIL_SIZE[0] * _THUMBNAIL_SIZE[1]
    weighted_sum = sum(level * count for level, count in enumerate(histogram))
    return weighted_sum / (total_pixels * 255.0)


def _byte_fallback_delta(prev_bytes: bytes, curr_bytes: bytes) -> float:
    if prev_bytes == curr_bytes:
        return 0.0
    max_len = max(len(prev_bytes), len(curr_bytes))
    if max_len == 0:
        return 0.0
    size_delta = abs(len(curr_bytes) - len(prev_bytes)) / max_len
    if prev_bytes.startswith(_JPEG_SOI) and curr_bytes.startswith(_JPEG_SOI):
        if size_delta > 0.0:
            return size_delta
        prev_hash = hashlib.blake2b(prev_bytes, digest_size=16).digest()
        curr_hash = hashlib.blake2b(curr_bytes, digest_size=16).digest()
        return 0.0 if prev_hash == curr_hash else 1e-6

    min_len = min(len(prev_bytes), len(curr_bytes))
    if min_len == 0:
        return 1.0
    step = max(1, min_len // _BYTE_SAMPLE_COUNT)
    sampled = range(0, min_len, step)
    mismatches = sum(prev_bytes[idx] != curr_bytes[idx] for idx in sampled)
    byte_delta = mismatches / len(sampled)
    return max(size_delta, byte_delta)


def frames_changed(
    prev: Mapping[str, bytes] | None,
    curr: Mapping[str, bytes],
    min_delta: float = 0.03,
) -> bool:
    if not curr:
        return False
    if prev is None:
        return True
    if set(prev.keys()) != set(curr.keys()):
        return True
    if all(prev[name] == curr[name] for name in curr):
        return False
    if min_delta <= 0.0:
        return True

    for name, curr_bytes in curr.items():
        prev_bytes = prev[name]
        if prev_bytes == curr_bytes:
            continue
        delta = _pillow_pixel_delta(prev_bytes, curr_bytes)
        if delta is None:
            delta = _byte_fallback_delta(prev_bytes, curr_bytes)
        if delta >= min_delta:
            return True
    return False


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_watcher_decision(raw_text: str) -> WatcherDecision:
    cleaned = _strip_json_fences(raw_text)
    if not cleaned:
        raise ValueError("VLM returned an empty response instead of JSON")
    try:
        return WatcherDecision.model_validate_json(cleaned)
    except ValidationError as first_error:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1]
            try:
                return WatcherDecision.model_validate_json(candidate)
            except ValidationError:
                pass
        raise ValueError(
            f"VLM response did not match WatcherDecision schema: {first_error}"
        ) from first_error


async def _decide_gemini(
    model: str,
    system_prompt: str,
    user_prompt: str,
    frames: Mapping[str, bytes],
) -> str:
    from google import genai
    from google.genai import types

    parts = [types.Part.from_text(text=user_prompt)]
    for name, jpeg in frames.items():
        parts.append(types.Part.from_text(text=f"Camera: {name}"))
        parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))

    async with genai.Client().aio as client:
        response = await client.models.generate_content(
            model=model,
            contents=types.Content(role="user", parts=parts),
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
    return response.text or ""


async def _decide_anthropic(
    model: str,
    system_prompt: str,
    user_prompt: str,
    frames: Mapping[str, bytes],
) -> str:
    from anthropic import AsyncAnthropic
    from anthropic.types import ImageBlockParam, TextBlockParam

    content: list[TextBlockParam | ImageBlockParam] = [
        {"type": "text", "text": user_prompt}
    ]
    for name, jpeg in frames.items():
        content.append({"type": "text", "text": f"Camera: {name}"})
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64encode(jpeg).decode("ascii"),
                },
            }
        )

    async with AsyncAnthropic() as client:
        response = await client.messages.create(
            model=model,
            max_tokens=512,
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
    return "\n".join(block.text for block in response.content if block.type == "text")


async def _decide_openai(
    model: str,
    system_prompt: str,
    user_prompt: str,
    frames: Mapping[str, bytes],
) -> str:
    from openai import AsyncOpenAI
    from openai.types.responses import ResponseInputItemParam
    from openai.types.responses.response_input_content_param import (
        ResponseInputContentParam,
    )

    content: list[ResponseInputContentParam] = [
        {"type": "input_text", "text": user_prompt}
    ]
    for name, jpeg in frames.items():
        content.append({"type": "input_text", "text": f"Camera: {name}"})
        content.append(
            {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{b64encode(jpeg).decode('ascii')}",
                "detail": "auto",
            }
        )
    message: ResponseInputItemParam = {"role": "user", "content": content}

    async with AsyncOpenAI() as client:
        response = await client.responses.create(
            model=model,
            instructions=system_prompt,
            input=[message],
            text={"format": {"type": "json_object"}},
        )
    return response.output_text


async def decide_with_vlm(
    provider: Provider,
    model: str | None,
    system_prompt: str,
    user_prompt: str,
    frames: Mapping[str, bytes],
) -> WatcherDecision:
    load_environment()
    resolved_model = (model or "").strip() or default_model_for(provider)
    if configured_api_key(provider, os.environ) is None:
        env_var = f"{provider.upper()}_API_KEY"
        hint = "GEMINI_API_KEY (or GOOGLE_API_KEY)" if provider == "gemini" else env_var
        raise RuntimeError(f"Set {hint} in the environment or .env before calling VLM")

    match provider:
        case "gemini":
            raw_text = await _decide_gemini(
                resolved_model, system_prompt, user_prompt, frames
            )
        case "anthropic":
            raw_text = await _decide_anthropic(
                resolved_model, system_prompt, user_prompt, frames
            )
        case "openai":
            raw_text = await _decide_openai(
                resolved_model, system_prompt, user_prompt, frames
            )
        case _ as unreachable:
            assert_never(unreachable)

    return parse_watcher_decision(raw_text)
