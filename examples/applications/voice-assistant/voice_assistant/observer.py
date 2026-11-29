"""Read-only multi-camera visual observer using Gemini Vision (no lease, no motion)."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from google import genai
from google.genai import types

from .arms import ArmRegistry
from .config import AssistantConfig


def _gemini_api_key() -> str | None:
    return (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or None
    )


class CameraObserver:
    """Captures JPEG snapshots across 1+ arms/cameras and answers visual questions."""

    def __init__(self, registry: ArmRegistry, config: AssistantConfig) -> None:
        self._registry = registry
        self._config = config

    async def observe(
        self,
        question: str,
        *,
        arm_id: str | None = None,
        cameras: list[str] | None = None,
    ) -> dict[str, Any]:
        api_key = _gemini_api_key()
        if not api_key:
            return {
                "ok": False,
                "error": "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set.",
                "cameras_observed": [],
            }

        snapshots = await self._registry.snapshot_all()
        targets: list[tuple[str, str, str, str]] = []
        # (arm_id, arm_label, arm_mode, camera_name)
        requested_cams = {c.strip().lower() for c in (cameras or []) if c.strip()}
        for snap in snapshots:
            if not snap["online"]:
                continue
            if arm_id and snap["id"].lower() != arm_id.strip().lower() and (
                (snap.get("arm_name") or "").lower() != arm_id.strip().lower()
            ):
                continue
            for cam in snap.get("cameras") or []:
                if requested_cams and cam.lower() not in requested_cams:
                    continue
                targets.append(
                    (snap["id"], snap["label"], snap["mode"], cam)
                )

        if not targets:
            return {
                "ok": False,
                "error": "No online cameras matched the request.",
                "cameras_observed": [],
            }

        async def _grab(
            target: tuple[str, str, str, str],
        ) -> tuple[tuple[str, str, str, str], bytes | None, str | None]:
            t_arm_id, _, _, cam_name = target
            try:
                jpeg = await self._registry.capture_camera_jpeg(t_arm_id, cam_name)
                return target, jpeg, None
            except Exception as exc:
                return target, None, str(exc)

        grabbed = await asyncio.gather(*(_grab(t) for t in targets))

        parts: list[Any] = [
            (
                "You are the vision observer for a real-time robotics voice assistant. "
                "Inspect the attached live camera frame(s) and answer the user's question "
                "concisely (2-4 spoken sentences max) and accurately. Only describe what "
                "you clearly see; mention uncertainty if an object is occluded or out of frame.\n\n"
                f"User question: {question}"
            )
        ]
        observed_labels: list[str] = []
        errors: list[str] = []

        for (t_arm_id, t_label, t_mode, cam_name), jpeg, err in grabbed:
            if err or jpeg is None:
                errors.append(f"{t_arm_id}/{cam_name}: {err}")
                continue
            observed_labels.append(f"{t_arm_id}/{cam_name}")
            parts.append(f"Camera '{cam_name}' on {t_label} (id={t_arm_id}, mode={t_mode}):")
            parts.append(types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"))

        if not observed_labels:
            return {
                "ok": False,
                "error": f"Failed to capture camera frames: {'; '.join(errors)}",
                "cameras_observed": [],
            }

        model_name = self._config.gemini_vision_model
        try:
            async with genai.Client(api_key=api_key).aio as client:
                response = await client.models.generate_content(
                    model=model_name,
                    contents=parts,
                )
            answer = (response.text or "").strip()
            if not answer:
                answer = "I captured the camera image, but the vision model returned an empty response."
            return {
                "ok": True,
                "answer": answer,
                "cameras_observed": observed_labels,
                "model": model_name,
                "warnings": errors,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Gemini vision call failed ({model_name}): {exc}",
                "cameras_observed": observed_labels,
            }
