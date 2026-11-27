"""Decide when to save a view without a key press.

A view is saved once the arm has held still for a moment in a pose that is
different enough from every view saved so far. That keeps both hands free for
the arm and avoids shaking a laptop whose screen shows the board.
"""

from dataclasses import dataclass, field

import numpy as np

from point_and_pick.rigid_transforms import Matrix4, rotation_angle_degrees
from point_and_pick.station_frames import PosedFrame

HOLD_JOINT_TOLERANCE_RAD = 0.01
"""How far joints may drift (about 0.6 degrees) and still count as holding still."""


@dataclass
class AutoCapture:
    hold_seconds: float = 1.0
    min_rotation_deg: float = 8.0
    min_translation_mm: float = 30.0
    _anchor_joints: np.ndarray | None = None
    _still_since: float = 0.0
    _saved_poses: list[Matrix4] = field(default_factory=list)

    def ready(self, frame: PosedFrame | None, now: float) -> bool:
        """True when this frame should be saved. `now` is Unix time in seconds.

        Station frames lag the arm by over half a second, so the frame must also
        have been captured after the arm settled, not just be fetched afterwards.
        """
        if frame is None:
            self._anchor_joints = None
            return False
        joints = np.asarray(frame.joints_rad)
        if (
            self._anchor_joints is None
            or np.max(np.abs(joints - self._anchor_joints)) > HOLD_JOINT_TOLERANCE_RAD
        ):
            self._anchor_joints = joints
            self._still_since = now
            return False
        held_long_enough = now - self._still_since >= self.hold_seconds
        taken_while_still = frame.captured_unix_s >= self._still_since
        return (
            held_long_enough
            and taken_while_still
            and self.is_new_pose(frame.tool.world_from_tool)
        )

    def is_new_pose(self, world_from_tool: Matrix4) -> bool:
        for saved in self._saved_poses:
            moved_mm = np.linalg.norm(world_from_tool[:3, 3] - saved[:3, 3]) * 1000
            turned = rotation_angle_degrees(world_from_tool[:3, :3], saved[:3, :3])
            if moved_mm < self.min_translation_mm and turned < self.min_rotation_deg:
                return False
        return True

    def saved(self, frame: PosedFrame) -> None:
        self._saved_poses.append(frame.tool.world_from_tool)

    def seconds_held(self, now: float) -> float:
        return 0.0 if self._anchor_joints is None else now - self._still_since
