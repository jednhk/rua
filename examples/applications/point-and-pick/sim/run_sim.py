"""MuJoCo for Point and Pick: the fixture's arm, plus a test table and a scene camera.

Same as examples/mujoco_sim/run.py, with two differences: the environment is
sim/table_scene.xml (objects on the table, the fixed "scene" camera), and the
camera server also serves "scene". Run it with the fixture's environment,
after the station logs "Simulator plant sockets are ready":

  uv run --project examples/mujoco_sim --no-sync python \\
      examples/applications/point-and-pick/sim/run_sim.py --socket-directory DIR

--viewer opens MuJoCo's window (needs a display): watch the arm, drag the view,
and double-click an object then Ctrl+right-drag to push it around.
sim/start_sim.sh does all of this for you and opens the window when it can.
"""

import io
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parents[2] / "mujoco_sim"
sys.path.insert(0, str(FIXTURE))

import cyclopts  # noqa: E402
import numpy as np  # noqa: E402
from arm_config import load_station_arms  # noqa: E402  # ty: ignore[missing-module-member] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from camera_server import CAMERA_SOCKET_NAME, CameraServer  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from mujoco_runtime import mujoco  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from PIL import Image  # noqa: E402
from scene import (  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    command_delay_seconds,
    overview_camera,
    scene_name,
)
from settings import MujocoSettings  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from sim_plant import PlantArm, serve_plants  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run

TABLE_SCENE = HERE / "table_scene.xml"
SCENE_CAMERA = "scene"
OBJECTS_FILE = "objects.json"
"""Ground truth for tests: each free object's position (mm, robot frame) and
its turn about the vertical (degrees), [x, y, z, yaw], rewritten in the socket
directory about once a second."""
OBJECTS_EVERY_S = 1.0
VIEWER_EVERY_S = 1 / 30

command_line = cyclopts.App(help=__doc__)


def settings_for(
    timestep_seconds: float | None, scene_xml: Path | None = None
) -> MujocoSettings:
    extra = {} if timestep_seconds is None else {"timestep_seconds": timestep_seconds}
    env_path = scene_xml or Path(os.environ.get("SIM_SCENE_XML") or TABLE_SCENE)
    return MujocoSettings(environment=env_path, **extra)


@command_line.default
def main(
    socket_directory: Path,
    *,
    timestep_seconds: float | None = None,
    scene_xml: Path | None = None,
    viewer: bool = False,
) -> None:
    configs = load_station_arms(socket_directory)
    if len(configs) != 1:
        raise SystemExit("Point and Pick's sim expects one arm (profiles/single.toml)")
    settings = settings_for(timestep_seconds, scene_xml)
    model, data = build_scene(configs, settings)
    (arm,) = configs
    camera_views: dict[str, mujoco.MjvCamera | str] = {
        "overview": overview_camera(configs),
        WRIST_CAMERA_NAME: scene_name(arm, WRIST_CAMERA_NAME),
        SCENE_CAMERA: SCENE_CAMERA,
    }
    renderer: mujoco.Renderer | None = None
    # WHY: The model's "gripper_frame" site (the tool point, just in front of
    # the jaws) draws as a small grey sphere in every camera image, and the
    # vision model listed it as a ball. Sites are markers, not objects: hide
    # them in the camera images (the MuJoCo window still shows them).
    no_sites = mujoco.MjvOption()
    no_sites.sitegroup[:] = 0

    def render(camera: str) -> bytes:
        nonlocal renderer
        # Created on first use, on this thread, which owns the GL context.
        if renderer is None:
            renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
        renderer.update_scene(data, camera=camera_views[camera], scene_option=no_sites)
        encoded = io.BytesIO()
        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=85)
        return encoded.getvalue()

    cameras = CameraServer(
        socket_directory / CAMERA_SOCKET_NAME, sorted(camera_views), render
    )
    config = configs[arm]
    if config.sim_plant is None:
        raise ValueError(f"{arm}: station did not configure a simulator plant")
    scene_joints = [scene_name(arm, name) for name in config.station.joint_names]
    gripper = (
        scene_name(arm, settings.gripper_joint)
        if config.simulation_model.gripper_force_fraction is not None
        else None
    )
    arms = {
        arm: PlantArm(
            joint_names=scene_joints,
            controller_joint_names=config.driven_joints,
            actuator_names=scene_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            command_delay_seconds=command_delay_seconds(model, arm),
            step_timeout_seconds=config.sim_plant.reply_timeout_seconds,
        )
    }
    free_bodies = [
        model.body(model.jnt_bodyid[j]).name
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    ]
    last_written = 0.0
    window = None
    if viewer:
        from mujoco import (  # needs a display: only when asked
            viewer as mujoco_viewer,  # ty: ignore[missing-module-member] - a submodule loaded on demand
        )

        window = mujoco_viewer.launch_passive(model, data)
        window.cam.lookat[:] = (0.15, 0.05, 0.05)
        window.cam.distance, window.cam.azimuth, window.cam.elevation = 0.9, 200, -30
    last_synced = 0.0

    def after_step() -> None:
        nonlocal last_written, last_synced
        cameras.serve_pending()
        # Same thread as the physics, so the window copies a consistent state.
        if window is not None and time.monotonic() - last_synced >= VIEWER_EVERY_S:
            last_synced = time.monotonic()
            if window.is_running():
                window.sync()
        if time.monotonic() - last_written >= OBJECTS_EVERY_S:
            last_written = time.monotonic()
            positions = {
                name: [
                    *(round(float(v) * 1000) for v in data.body(name).xpos),
                    round(_yaw_deg(data.body(name).xquat)),
                ]
                for name in free_bodies
            }
            path = socket_directory / OBJECTS_FILE
            path.with_suffix(".tmp").write_text(json.dumps(positions))
            path.with_suffix(".tmp").replace(path)

    try:
        serve_plants(model, data, arms, socket_directory, after_step=after_step)
    finally:
        if window is not None:
            window.close()
        cameras.close()
        if renderer is not None:
            renderer.close()


def _yaw_deg(quaternion_wxyz: Sequence[float] | np.ndarray) -> float:
    """Turn about world Z of a body's orientation, in degrees."""
    w, x, y, z = (float(v) for v in quaternion_wxyz)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


if __name__ == "__main__":
    command_line()
