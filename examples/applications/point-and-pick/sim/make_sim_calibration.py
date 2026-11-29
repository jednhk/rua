"""Write exact camera calibrations for the simulated wrist and scene cameras.

A real camera is calibrated from board views; in the simulator the answer is
known, so it is computed: the lens from the MuJoCo camera's field of view
(a pinhole, no distortion), and the mount from the camera's pose in MuJoCo and
the station's tool pose at the same joint angles.

Writes, in the format point_and_pick reads:
  calibration/sim_wrist_camera.json   WristCameraCalibration (tool_from_camera)
  calibration/sim_scene_camera.json   the scene camera's lens and world pose
                                      (ground truth for scene-camera work later)

Run with the fixture's environment while the sim station runs (start_sim.sh
does this):  uv run --project examples/mujoco_sim --no-sync python \\
    examples/applications/point-and-pick/sim/make_sim_calibration.py DIR
"""

import asyncio
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parents[2] / "mujoco_sim"
sys.path.insert(0, str(FIXTURE))
sys.path.insert(0, str(HERE))

from arm_config import load_station_arms  # noqa: E402  # ty: ignore[missing-module-member] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from mujoco_runtime import mujoco  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from run_sim import SCENE_CAMERA, settings_for  # noqa: E402
from scene import (  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    scene_name,
)

from hebbian_rua import StationClient  # noqa: E402

CALIBRATION = HERE.parent / "calibration"
# MuJoCo cameras look along -Z with +Y up; OpenCV cameras look along +Z with +Y down.
MUJOCO_FROM_OPENCV = np.diag([1.0, -1.0, -1.0])


def intrinsics(model: mujoco.MjModel, camera: str) -> list[list[float]]:
    fovy = math.radians(float(model.cam(camera).fovy[0]))
    focal = (FRAME_HEIGHT / 2) / math.tan(fovy / 2)
    return [[focal, 0.0, FRAME_WIDTH / 2], [0.0, focal, FRAME_HEIGHT / 2], [0, 0, 1]]


def world_from_camera(data: mujoco.MjData, camera: str) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = data.cam(camera).xmat.reshape(3, 3) @ MUJOCO_FROM_OPENCV
    transform[:3, 3] = data.cam(camera).xpos
    return transform


def world_from_tool(position: list[float], quaternion_xyzw: list[float]) -> np.ndarray:
    x, y, z, w = quaternion_xyzw
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.array([w, x, y, z]))
    transform = np.eye(4)
    transform[:3, :3] = rotation.reshape(3, 3)
    transform[:3, 3] = position
    return transform


async def station_pose(names: list[str]) -> tuple[list[float], np.ndarray]:
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        for _ in range(100):
            state = await station.arm(arm).state()
            if state.measured_joints and state.tool is not None:
                break
            await asyncio.sleep(0.2)
        else:
            raise SystemExit("The station reports no joints or tool pose yet")
        joints = list(state.measured_joints)[: len(names)]
        return joints, world_from_tool(
            list(state.tool.position), list(state.tool.quaternion)
        )


def main(socket_directory: Path) -> None:
    configs = load_station_arms(socket_directory)
    (arm,) = configs
    model, data = build_scene(configs, settings_for(None))
    names = configs[arm].station.joint_names
    joints, tool = asyncio.run(station_pose(names))
    for name, angle in zip(names, joints, strict=True):
        data.qpos[int(model.joint(scene_name(arm, name)).qposadr[0])] = angle
    mujoco.mj_forward(model, data)

    wrist = scene_name(arm, WRIST_CAMERA_NAME)
    tool_from_camera = np.linalg.inv(tool) @ world_from_camera(data, wrist)
    wrist_data = {
        "camera": "wrist (simulated)",
        "image_width": FRAME_WIDTH,
        "image_height": FRAME_HEIGHT,
        "camera_matrix": intrinsics(model, wrist),
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        "tool_from_camera": tool_from_camera.tolist(),
        "quality": {"source": "exact, from the MuJoCo model"},
    }
    scene_data = {
        "camera": "scene (simulated)",
        "image_width": FRAME_WIDTH,
        "image_height": FRAME_HEIGHT,
        "camera_matrix": intrinsics(model, SCENE_CAMERA),
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        "world_from_camera": world_from_camera(data, SCENE_CAMERA).tolist(),
    }
    CALIBRATION.mkdir(exist_ok=True)
    _atomic_write(
        CALIBRATION / "sim_wrist_camera.json", json.dumps(wrist_data, indent=2)
    )
    _atomic_write(
        CALIBRATION / "sim_scene_camera.json", json.dumps(scene_data, indent=2)
    )
    sim_config_path = CALIBRATION / "sim_config.json"
    existing_survey = None
    if sim_config_path.exists():
        existing_survey = json.loads(sim_config_path.read_text()).get("survey_pose")
    sim_config = {
        "mode": "sim",
        "arm_serial": None,
        "cameras": {
            "wrist": "sim_wrist",
            "scene": "sim_scene",
            "extra": ["sim_overview"],
        },
        "gripper": {"jaws_flipped": False, "range_rad": 1.5},
        "phone_search_locked": False,
        "survey_pose": existing_survey,
        "wrist_calibration": wrist_data,
        "scene_calibration": scene_data,
    }
    _atomic_write(sim_config_path, json.dumps(sim_config, indent=2) + "\n")
    offset = np.round(tool_from_camera[:3, 3] * 1000).astype(int).tolist()
    print(
        f"Wrote {sim_config_path} (camera {offset} mm from the tool) and legacy sim_*_camera.json"
    )


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
