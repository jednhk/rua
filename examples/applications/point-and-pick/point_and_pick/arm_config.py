"""Unified single-file configuration per environment (`real_config.json` / `sim_config.json`).

Each environment keeps its own self-contained JSON config under `calibration/`:
  - `calibration/real_config.json`: real SO-101 wrist & phone scene calibrations,
    real gripper geometry (`jaws_flipped`, `range_rad`), and real survey pose.
  - `calibration/sim_config.json`: MuJoCo exact wrist & scene calibrations,
    simulator gripper geometry, and MuJoCo URDF-valid survey pose.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from point_and_pick.scene_camera import SceneCamera
from point_and_pick.wrist_camera import WristCameraCalibration

ModeKind = Literal["sim", "real"]

APP_DIR = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = APP_DIR / "calibration"
REAL_GRIPPER_RANGE_RAD = 1.905
SIM_GRIPPER_RANGE_RAD = 1.5
DEFAULT_REAL_ARM_SERIAL = "5B7B008348"


def config_path_for(mode: ModeKind, calibration_dir: Path = CALIBRATION_DIR) -> Path:
    """Return the unified config file path for `sim` or `real`."""
    filename = "sim_config.json" if mode == "sim" else "real_config.json"
    return calibration_dir / filename


def mode_for_camera(camera: str) -> ModeKind:
    """Infer config mode from the wrist camera name."""
    return "sim" if camera.startswith("sim_") else "real"


@dataclass
class ArmProfileConfig:
    """Single-file calibration and hardware profile for either sim or real."""

    mode: ModeKind
    wrist_camera: str
    scene_camera: str | None
    extra_cameras: list[str] = field(default_factory=list)
    jaws_flipped: bool = False
    gripper_range_rad: float = SIM_GRIPPER_RANGE_RAD
    phone_search_locked: bool = False
    arm_serial: str | None = None
    survey_pose: list[float] | None = None
    wrist_calibration: dict[str, Any] = field(default_factory=dict)
    scene_calibration: dict[str, Any] | None = None
    path: Path | None = None

    def wrist_camera_calibration(self) -> WristCameraCalibration:
        if not self.wrist_calibration:
            raise FileNotFoundError(
                f"No wrist_calibration embedded in {self.path or self.mode + ' config'}"
            )
        return WristCameraCalibration.from_dict(self.wrist_calibration)

    def scene_camera_calibration(
        self, active_camera: str | None = None
    ) -> SceneCamera | None:
        name = active_camera or self.scene_camera
        if name is None or not self.scene_calibration:
            return None
        return SceneCamera.from_dict(name, self.scene_calibration)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "arm_serial": self.arm_serial,
            "cameras": {
                "wrist": self.wrist_camera,
                "scene": self.scene_camera,
                "extra": list(self.extra_cameras),
            },
            "gripper": {
                "jaws_flipped": self.jaws_flipped,
                "range_rad": self.gripper_range_rad,
            },
            "phone_search_locked": self.phone_search_locked,
            "survey_pose": (
                None
                if self.survey_pose is None
                else [float(v) for v in self.survey_pose]
            ),
            "wrist_calibration": self.wrist_calibration,
            "scene_calibration": self.scene_calibration,
        }

    def save(self, path: Path | None = None) -> Path:
        target = path or self.path or config_path_for(self.mode)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        self.path = target
        return target

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, path: Path | None = None
    ) -> ArmProfileConfig:
        mode: ModeKind = "sim" if data.get("mode") == "sim" else "real"
        cameras = data.get("cameras", {})
        gripper = data.get("gripper", {})
        raw_survey = data.get("survey_pose")
        survey = (
            [float(v) for v in raw_survey]
            if isinstance(raw_survey, list) and raw_survey
            else None
        )
        return cls(
            mode=mode,
            wrist_camera=str(
                cameras.get("wrist", "sim_wrist" if mode == "sim" else "wrist")
            ),
            scene_camera=(
                None if cameras.get("scene") is None else str(cameras["scene"])
            ),
            extra_cameras=[str(c) for c in cameras.get("extra", [])],
            jaws_flipped=bool(gripper.get("jaws_flipped", mode == "real")),
            gripper_range_rad=float(
                gripper.get(
                    "range_rad",
                    SIM_GRIPPER_RANGE_RAD if mode == "sim" else REAL_GRIPPER_RANGE_RAD,
                )
            ),
            phone_search_locked=bool(data.get("phone_search_locked", mode == "real")),
            arm_serial=(
                None if data.get("arm_serial") is None else str(data["arm_serial"])
            ),
            survey_pose=survey,
            wrist_calibration=dict(data.get("wrist_calibration", {})),
            scene_calibration=(
                dict(data["scene_calibration"])
                if isinstance(data.get("scene_calibration"), dict)
                else None
            ),
            path=path,
        )

    @classmethod
    def load(cls, path: Path) -> ArmProfileConfig:
        return cls.from_dict(json.loads(path.read_text()), path=path)

    @classmethod
    def load_or_build(
        cls,
        mode: ModeKind,
        *,
        calibration_dir: Path = CALIBRATION_DIR,
        env: Mapping[str, str] | None = None,
        persist: bool = True,
    ) -> ArmProfileConfig:
        """Load `real_config.json`/`sim_config.json`, or assemble it from legacy files."""
        path = config_path_for(mode, calibration_dir)
        if path.exists():
            return cls.load(path)
        config = build_from_legacy_files(mode, calibration_dir=calibration_dir, env=env)
        config.path = path
        if persist and config.wrist_calibration:
            config.save(path)
        return config


def build_from_legacy_files(
    mode: ModeKind,
    *,
    calibration_dir: Path = CALIBRATION_DIR,
    env: Mapping[str, str] | None = None,
) -> ArmProfileConfig:
    """Assemble a unified config from the older separate calibration JSON files."""
    environ = os.environ if env is None else env
    if mode == "sim":
        wrist_path = calibration_dir / "sim_wrist_camera.json"
        scene_path = calibration_dir / "sim_scene_camera.json"
        survey_path = calibration_dir / "survey_pose_sim_wrist.json"
        wrist_cal = _read_json_dict(wrist_path) or {}
        scene_cal = _read_json_dict(scene_path)
        survey = _read_survey(survey_path)
        return ArmProfileConfig(
            mode="sim",
            wrist_camera="sim_wrist",
            scene_camera="sim_scene",
            extra_cameras=["sim_overview"],
            jaws_flipped=False,
            gripper_range_rad=SIM_GRIPPER_RANGE_RAD,
            phone_search_locked=False,
            arm_serial=None,
            survey_pose=survey,
            wrist_calibration=wrist_cal,
            scene_calibration=scene_cal,
            path=config_path_for("sim", calibration_dir),
        )

    wrist_path = calibration_dir / "wrist_camera.json"
    scene_path = calibration_dir / "phone_scene_camera.json"
    survey_path = calibration_dir / "survey_pose.json"
    raw_flip = environ.get("POINT_AND_PICK_JAWS_FLIPPED")
    jaws_flipped = True if raw_flip is None else raw_flip == "1"
    raw_range = environ.get("POINT_AND_PICK_GRIPPER_RANGE_RAD")
    gripper_range = REAL_GRIPPER_RANGE_RAD if raw_range is None else float(raw_range)
    return ArmProfileConfig(
        mode="real",
        wrist_camera="wrist",
        scene_camera="phone_scene",
        extra_cameras=[],
        jaws_flipped=jaws_flipped,
        gripper_range_rad=gripper_range,
        phone_search_locked=True,
        arm_serial=DEFAULT_REAL_ARM_SERIAL,
        survey_pose=_read_survey(survey_path),
        wrist_calibration=_read_json_dict(wrist_path) or {},
        scene_calibration=_read_json_dict(scene_path),
        path=config_path_for("real", calibration_dir),
    )


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if isinstance(data, dict) else None


def _read_survey(path: Path) -> list[float] | None:
    data = _read_json_dict(path)
    if data is None or not isinstance(data.get("joints"), list):
        return None
    return [float(v) for v in data["joints"]]
