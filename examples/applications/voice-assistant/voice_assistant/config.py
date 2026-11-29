"""Configuration for multi-arm RUA voice assistant with pluggable per-arm harnesses."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

HarnessKind = Literal["raw_rua", "point_and_pick"]


class ArmEndpointConfig(BaseModel):
    """One logical arm managed by a RUA station or remote Point & Pick GUI."""

    id: str
    label: str
    station_url: str = "http://127.0.0.1:8792"
    media_url: str | None = None
    arm_name: str | None = None
    cameras: list[str] = Field(default_factory=list)
    harness: HarnessKind = "raw_rua"
    point_and_pick_url: str | None = None
    calibration_path: str | None = None
    wrist_camera: str | None = None
    point_and_pick_model: str | None = None


class AssistantConfig(BaseModel):
    """Top-level configuration for the voice assistant and web dashboard."""

    web_host: str = "127.0.0.1"
    web_port: int = 8796
    livekit_room: str = "rua-voice-assistant"
    livekit_agent_name: str = "rua-voice-assistant"
    gemini_live_model: str = "gemini-3.8-live"
    gemini_vision_model: str = "gemini-4-argon"
    gemini_voice: str = "Puck"
    astra_model: str = "gpt-6.2-astra"
    astra_max_turns: int = 20
    point_and_pick_model: str = "gemini-4-carbon"
    arms: list[ArmEndpointConfig] = Field(default_factory=list)

    @property
    def backend_url(self) -> str:
        return f"http://{self.web_host}:{self.web_port}"


def load_assistant_config(config_path: str | Path | None = None) -> AssistantConfig:
    """Build config from optional JSON file plus environment overrides."""
    data: dict[str, object] = {}
    if config_path is not None:
        raw = Path(config_path).read_text(encoding="utf-8")
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            data.update(parsed)

    if arms_json := os.environ.get("VOICE_ASSISTANT_ARMS_JSON"):
        data["arms"] = json.loads(arms_json)

    env_overrides: dict[str, tuple[str, type]] = {
        "VOICE_ASSISTANT_HOST": ("web_host", str),
        "VOICE_ASSISTANT_PORT": ("web_port", int),
        "VOICE_ASSISTANT_ROOM": ("livekit_room", str),
        "VOICE_ASSISTANT_AGENT_NAME": ("livekit_agent_name", str),
        "VOICE_ASSISTANT_GEMINI_LIVE_MODEL": ("gemini_live_model", str),
        "VOICE_ASSISTANT_GEMINI_VISION_MODEL": ("gemini_vision_model", str),
        "VOICE_ASSISTANT_GEMINI_VOICE": ("gemini_voice", str),
        "VOICE_ASSISTANT_ASTRA_MODEL": ("astra_model", str),
        "VOICE_ASSISTANT_ASTRA_MAX_TURNS": ("astra_max_turns", int),
        "VOICE_ASSISTANT_POINT_AND_PICK_MODEL": ("point_and_pick_model", str),
    }
    for env_name, (field_name, caster) in env_overrides.items():
        if value := os.environ.get(env_name):
            data[field_name] = caster(value.strip())

    config = AssistantConfig.model_validate(data)
    if not config.arms:
        primary_station = os.environ.get("HEBBIAN_STATION_URL", "http://127.0.0.1:8792")
        media_url = os.environ.get("HEBBIAN_MEDIA_SERVER")
        default_harness_raw = os.environ.get("VOICE_ASSISTANT_DEFAULT_HARNESS", "raw_rua").strip()
        default_harness: HarnessKind = (
            "point_and_pick" if default_harness_raw == "point_and_pick" else "raw_rua"
        )
        config.arms = [
            ArmEndpointConfig(
                id="arm1",
                label="Arm 1 (Primary)",
                station_url=primary_station,
                media_url=media_url,
                harness=default_harness,
                point_and_pick_url=os.environ.get("VOICE_ASSISTANT_POINT_AND_PICK_URL") or None,
                calibration_path=os.environ.get("POINT_AND_PICK_CALIBRATION") or None,
            )
        ]
    return config
