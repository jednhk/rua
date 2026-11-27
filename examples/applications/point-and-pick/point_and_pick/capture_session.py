"""A folder of calibration views: one JPEG per view plus `views.json` with poses.

Keeping the raw views means you can re-run the solver with different settings
(for example a re-measured square size) without capturing again.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from point_and_pick.charuco_board import BoardSpec
from point_and_pick.station_frames import PosedFrame, ToolPose, decode_jpeg

VIEWS_FILE = "views.json"


@dataclass(frozen=True)
class CapturedView:
    image_file: str
    joints_rad: tuple[float, ...]
    tool: ToolPose


@dataclass
class CaptureSession:
    directory: Path
    arm: str
    camera: str
    board: BoardSpec
    views: list[CapturedView] = field(default_factory=list)

    @classmethod
    def start(
        cls, root: Path, arm: str, camera: str, board: BoardSpec
    ) -> "CaptureSession":
        directory = root / datetime.now().strftime("%Y%m%d-%H%M%S")
        directory.mkdir(parents=True)
        session = cls(directory=directory, arm=arm, camera=camera, board=board)
        session.save()
        return session

    def add(self, frame: PosedFrame) -> CapturedView:
        image_file = f"view_{len(self.views):03d}.jpg"
        (self.directory / image_file).write_bytes(frame.jpeg)
        view = CapturedView(
            image_file=image_file, joints_rad=frame.joints_rad, tool=frame.tool
        )
        self.views.append(view)
        self.save()
        return view

    def image(self, view: CapturedView) -> NDArray[np.uint8]:
        return decode_jpeg((self.directory / view.image_file).read_bytes())

    def save(self) -> None:
        data = {
            "arm": self.arm,
            "camera": self.camera,
            "board": self.board.to_json(),
            "views": [asdict(view) for view in self.views],
        }
        (self.directory / VIEWS_FILE).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "CaptureSession":
        data = json.loads((directory / VIEWS_FILE).read_text())
        views = [
            CapturedView(
                image_file=view["image_file"],
                joints_rad=tuple(view["joints_rad"]),
                tool=ToolPose(
                    position_m=tuple(view["tool"]["position_m"]),
                    quaternion_xyzw=tuple(view["tool"]["quaternion_xyzw"]),
                ),
            )
            for view in data["views"]
        ]
        return cls(
            directory=directory,
            arm=data["arm"],
            camera=data["camera"],
            board=BoardSpec.from_json(data["board"]),
            views=views,
        )


def latest_session(root: Path) -> Path:
    sessions = sorted(path for path in root.iterdir() if (path / VIEWS_FILE).is_file())
    if not sessions:
        raise FileNotFoundError(f"No capture sessions in {root}")
    return sessions[-1]
