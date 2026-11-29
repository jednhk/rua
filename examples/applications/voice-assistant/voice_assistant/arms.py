"""Multi-arm RUA station registry (supports 1+ arms across 1+ stations)."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qs, urlsplit, urlunsplit

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode

from .config import ArmEndpointConfig, HarnessKind
from .point_and_pick_runner import has_point_and_pick_calibration


@dataclass
class ManagedArm:
    config: ArmEndpointConfig
    station: StationClient
    resolved_arm_name: str | None = None
    robot_name: str | None = None


class ArmRegistry:
    """Owns StationClient connections for one or more configured RUA arms."""

    def __init__(self, arm_configs: list[ArmEndpointConfig]) -> None:
        self._configs = arm_configs
        self._stations: dict[tuple[str, str | None], StationClient] = {}
        self._arms: dict[str, ManagedArm] = {}

    async def open(self) -> None:
        for cfg in self._configs:
            station_key = (cfg.station_url, cfg.media_url)
            station = self._stations.get(station_key)
            if station is None:
                station = StationClient(cfg.station_url, media_server=cfg.media_url)
                await station.__aenter__()
                self._stations[station_key] = station

            # If only one default config entry was provided and the station itself
            # exposes multiple arms (e.g. bimanual "left" and "right"), register all.
            if (
                len(self._configs) == 1
                and cfg.arm_name is None
                and cfg.id == "arm1"
            ):
                try:
                    state = await station.state()
                    if len(state.arms) > 1:
                        for idx, arm_state in enumerate(state.arms, start=1):
                            arm_id = arm_state.arm
                            sub_cfg = ArmEndpointConfig(
                                id=arm_id,
                                label=f"Arm {idx} ({arm_state.arm})",
                                station_url=cfg.station_url,
                                media_url=cfg.media_url,
                                arm_name=arm_state.arm,
                                cameras=list(cfg.cameras),
                            )
                            self._arms[arm_id] = ManagedArm(
                                config=sub_cfg,
                                station=station,
                                resolved_arm_name=arm_state.arm,
                                robot_name=state.robot,
                            )
                        continue
                except Exception:
                    pass

            self._arms[cfg.id] = ManagedArm(config=cfg, station=station)

    async def close(self) -> None:
        for station in self._stations.values():
            with contextlib.suppress(Exception):
                await station.__aexit__(None, None, None)
        self._stations.clear()
        self._arms.clear()

    def arm_ids(self) -> list[str]:
        return list(self._arms.keys())

    def get(self, arm_id: str | None = None) -> ManagedArm:
        if not self._arms:
            raise ValueError("No arms are configured.")
        if not arm_id:
            return next(iter(self._arms.values()))
        if arm_id in self._arms:
            return self._arms[arm_id]
        lowered = arm_id.strip().lower()
        for managed in self._arms.values():
            if managed.config.id.lower() == lowered:
                return managed
            if managed.resolved_arm_name and managed.resolved_arm_name.lower() == lowered:
                return managed
            if managed.config.label.lower() == lowered:
                return managed
        available = ", ".join(self._arms.keys())
        raise ValueError(f"Unknown arm '{arm_id}'. Available arms: {available}")

    async def resolve_arm_name(self, managed: ManagedArm) -> str:
        if managed.resolved_arm_name:
            return managed.resolved_arm_name
        resolved = await managed.station.resolve_arm_name(managed.config.arm_name)
        managed.resolved_arm_name = resolved
        return resolved

    async def list_cameras(self, managed: ManagedArm) -> list[str]:
        discovered: list[str] = []
        with contextlib.suppress(Exception):
            discovered = list(await managed.station.camera_names())
        if not managed.config.cameras:
            return discovered
        merged: list[str] = list(managed.config.cameras)
        for cam in discovered:
            if cam not in merged:
                merged.append(cam)
        return merged

    async def create_phone_invite(
        self, arm_id: str, label: str = "scene"
    ) -> dict[str, Any]:
        managed = self.get(arm_id)
        clean = re.sub(r"[^a-z0-9_]+", "_", label.strip().lower()).strip("_") or "scene"
        clean = clean[:34]
        invite = await managed.station.phone_invite(clean)
        split = urlsplit(invite.url)
        fragment_params = parse_qs(split.fragment)
        page_url = urlunsplit((split.scheme, split.netloc, split.path, split.query, ""))
        server_vals = fragment_params.get("url")
        token_vals = fragment_params.get("token")
        return {
            "arm_id": managed.config.id,
            "arm_label": managed.config.label,
            "label": clean,
            "camera_name": invite.camera_name,
            "url": invite.url,
            "qr_code_image": invite.qr_code_image,
            "camera_page_url": page_url,
            "server_url": server_vals[0] if server_vals else None,
            "publishing_token": token_vals[0] if token_vals else None,
            "created_unix_s": round(time.time()),
        }

    def set_harness(self, arm_id: str, harness: HarnessKind) -> ManagedArm:
        managed = self.get(arm_id)
        managed.config.harness = harness
        return managed

    async def snapshot_arm(
        self, managed: ManagedArm, active_run: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        cal_ok, cal_path = has_point_and_pick_calibration(
            managed.config.calibration_path
        )
        pnp_ready = bool(managed.config.point_and_pick_url) or cal_ok
        base: dict[str, Any] = {
            "id": managed.config.id,
            "label": managed.config.label,
            "station_url": managed.config.station_url,
            "harness": managed.config.harness,
            "point_and_pick_url": managed.config.point_and_pick_url,
            "point_and_pick_ready": pnp_ready,
            "point_and_pick_calibration_path": cal_path,
            "online": False,
            "robot": managed.robot_name,
            "arm_name": managed.resolved_arm_name or managed.config.arm_name,
            "mode": "offline",
            "measured_joints": None,
            "tool_position_mm": None,
            "gripper_opening": None,
            "fault": None,
            "interlocks": [],
            "lease": None,
            "cameras": list(managed.config.cameras),
            "active_run": active_run,
            "error": None,
        }
        try:
            state = await managed.station.state()
            managed.robot_name = state.robot
            arm_name = managed.resolved_arm_name or managed.config.arm_name
            arm_state = None
            if arm_name is not None:
                for candidate in state.arms:
                    if candidate.arm == arm_name:
                        arm_state = candidate
                        break
            if arm_state is None and state.arms:
                arm_state = state.arms[0]
                managed.resolved_arm_name = arm_state.arm

            cameras = await self.list_cameras(managed)
            base["online"] = True
            base["robot"] = state.robot
            base["cameras"] = cameras
            base["lease"] = (
                {
                    "holder": state.lease.holder,
                    "purpose": getattr(state.lease, "label", None)
                    or getattr(state.lease, "purpose", ""),
                }
                if state.lease is not None
                else None
            )
            if arm_state is not None:
                base["arm_name"] = arm_state.arm
                base["mode"] = str(arm_state.mode.value if hasattr(arm_state.mode, "value") else arm_state.mode)
                base["measured_joints"] = (
                    [round(x, 3) for x in arm_state.measured_joints]
                    if arm_state.measured_joints is not None
                    else None
                )
                if arm_state.tool is not None and arm_state.tool.position is not None:
                    base["tool_position_mm"] = [
                        round(coord * 1000.0, 1) for coord in arm_state.tool.position
                    ]
                base["gripper_opening"] = (
                    round(arm_state.gripper_opening, 3)
                    if arm_state.gripper_opening is not None
                    else None
                )
                base["fault"] = arm_state.fault
                base["interlocks"] = [
                    getattr(item, "kind", str(item)) for item in (arm_state.interlocks or [])
                ]
        except Exception as exc:
            base["error"] = str(exc)
        return base

    async def snapshot_all(
        self, active_runs: dict[str, dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        runs = active_runs or {}
        tasks = [
            self.snapshot_arm(managed, active_run=runs.get(arm_id))
            for arm_id, managed in self._arms.items()
        ]
        return list(await asyncio.gather(*tasks))

    async def capture_camera_jpeg(
        self, arm_id: str | None, camera_name: str
    ) -> bytes:
        managed = self.get(arm_id)
        frame = await managed.station.camera_jpeg(camera_name)
        return bytes(frame.jpeg)

    async def enable_arm(self, arm_id: str | None = None) -> dict[str, Any]:
        managed = self.get(arm_id)
        arm_name = await self.resolve_arm_name(managed)
        arm = managed.station.arm(arm_name)
        current = await arm.state()
        if current.mode == ArmMode.holding:
            return {"ok": True, "arm_id": managed.config.id, "mode": "holding"}
        result = await arm.enable()
        return {
            "ok": bool(result.completed),
            "arm_id": managed.config.id,
            "outcome": str(result.outcome),
            "detail": result.detail,
        }

    async def disable_arm(self, arm_id: str | None = None) -> dict[str, Any]:
        managed = self.get(arm_id)
        arm_name = await self.resolve_arm_name(managed)
        result = await managed.station.arm(arm_name).disable()
        return {
            "ok": bool(result.completed),
            "arm_id": managed.config.id,
            "outcome": str(result.outcome),
            "detail": result.detail,
        }

    async def stop_arm(self, arm_id: str | None = None) -> list[dict[str, Any]]:
        targets = [self.get(arm_id)] if arm_id else list(self._arms.values())
        results: list[dict[str, Any]] = []
        for managed in targets:
            try:
                arm_name = await self.resolve_arm_name(managed)
                outcome = await managed.station.arm(arm_name).stop()
                results.append(
                    {
                        "arm_id": managed.config.id,
                        "ok": True,
                        "outcome": str(outcome.outcome),
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "arm_id": managed.config.id,
                        "ok": False,
                        "error": str(exc),
                    }
                )
        return results
