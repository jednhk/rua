"""Watch the simulator's scene and wrist cameras side by side, with the trackers.

Each camera gets its own Point and Pick session, as on the laptop: hand and
pointing detection, a scene memory from vision-model listings (two photos every
15 s), and the box follower between listings. Questions typed in the terminal
are answered from the scene camera's memory. Q in the window quits; the
simulation keeps running.

Run with the examples environment while the sim runs (`sim/start_sim.sh --watch`
does this):  uv run --project examples/python python \\
    examples/applications/point-and-pick/sim/watch_cameras.py
"""

import sys
import time
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from cyclopts import App, Parameter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from laptop_pointing import LaptopSession  # noqa: E402
from point_and_pick.hand_detector import HandDetector  # noqa: E402
from point_and_pick.laptop_camera import (  # noqa: E402
    TYPICAL_HORIZONTAL_FOV_DEG,
    StationCamera,
    estimated_calibration,
    horizontal_fov_from_file,
)
from point_and_pick.object_finder import ObjectFinder  # noqa: E402
from point_and_pick.scene_watcher import DEFAULT_INTERVAL_S  # noqa: E402

from hebbian_rua.client.environment import load_environment  # noqa: E402

WINDOW = "sim cameras: scene | wrist  (Q quits)"
CAMERAS = ("sim_scene", "sim_wrist")
CALIBRATION = HERE.parent / "calibration"

command_line = App(help=__doc__, version_flags=())


@command_line.default
def main(
    *,
    scene: Annotated[
        bool,
        Parameter(
            negative="--no-scene",
            help="Vision-model scene listings (about $0.20/h per camera).",
        ),
    ] = True,
    scene_interval_s: Annotated[
        float, Parameter(help="Seconds between scene listings.")
    ] = DEFAULT_INTERVAL_S,
) -> None:
    load_environment()
    finder = ObjectFinder("gemini", None)
    cameras = [StationCamera(name) for name in CAMERAS]
    streams = [camera.frames() for camera in cameras]
    detectors = [HandDetector() for _ in CAMERAS]  # one each: MediaPipe wants
    # increasing timestamps per stream
    sessions: list[LaptopSession | None] = [None] * len(CAMERAS)
    shown = [None] * len(CAMERAS)
    # Plain window at the image's own size: Qt's default one zooms and pans.
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
    print("Watching", " and ".join(CAMERAS), "- Q in the window quits.", flush=True)
    if scene:
        print("Type a question about the objects (scene camera) and press Enter.")
    try:
        while True:
            for index, (name, stream) in enumerate(zip(CAMERAS, streams, strict=True)):
                image, captured = next(stream)
                session = sessions[index]
                if session is None:
                    height, width = image.shape[:2]
                    lens = CALIBRATION / f"{name}_camera.json"
                    hfov = (
                        horizontal_fov_from_file(lens)
                        if lens.exists()
                        else TYPICAL_HORIZONTAL_FOV_DEG
                    )
                    session = sessions[index] = LaptopSession(
                        calibration=estimated_calibration(width, height, hfov),
                        detector=detectors[index],
                        finder=finder,
                        scene=scene,
                        scene_interval_s=scene_interval_s,
                        ask=False,
                        box_tracker=None,
                        read_questions=index == 0,
                    )
                frame = session.step(image, captured)
                cv2.putText(
                    frame,
                    name,
                    (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                shown[index] = frame
            ready = [frame for frame in shown if frame is not None]
            if not ready:
                continue
            height = min(frame.shape[0] for frame in ready)
            cv2.imshow(
                WINDOW,
                np.hstack(
                    [
                        cv2.resize(f, (round(f.shape[1] * height / f.shape[0]), height))
                        for f in ready
                    ]
                ),
            )
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
            time.sleep(0.01)
    finally:
        for session in sessions:
            if session is not None:
                session.close()
        for camera in cameras:
            camera.close()
        for detector in detectors:
            detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    command_line()
