"""Turn the wrist camera toward a pixel by changing only shoulder_pan and wrist_flex.

Only those two joints move, so the tool stays roughly where it is and the camera
just looks around. That is the rule for following a person's hand: rotate,
never reach toward them.
"""

from dataclasses import dataclass

import numpy as np

from point_and_pick.camera_intrinsics import project_points
from point_and_pick.kinematics import ArmKinematics
from point_and_pick.rigid_transforms import invert
from point_and_pick.wrist_camera import WristCameraCalibration

PAN, WRIST_FLEX = 0, 3
AIM_JOINTS = (PAN, WRIST_FLEX)


def upward_camera_pivot(
    calibration: WristCameraCalibration,
    kinematics: ArmKinematics,
    joints: np.ndarray,
    angle_deg: float = 15.0,
) -> np.ndarray:
    """Raise the calibrated optical axis using only wrist flex."""

    def elevation(candidate: np.ndarray) -> float:
        camera = kinematics.world_from_tool(candidate) @ calibration.tool_from_camera
        return float(np.arcsin(np.clip(camera[2, 2], -1.0, 1.0)))

    candidates = []
    for sign in (-1, 1):
        candidate = np.asarray(joints, dtype=np.float64).copy()
        candidate[WRIST_FLEX] += sign * np.radians(angle_deg)
        candidates.append(candidate)
    raised = max(candidates, key=elevation)
    if elevation(raised) <= elevation(joints):
        raise ValueError("The camera cannot tilt further upward from this pose")
    return raised


@dataclass(frozen=True)
class AimLimits:
    """How far the aim joints may move from where tracking started, in radians."""

    pan: float = np.radians(60)
    wrist_flex: float = np.radians(35)
    step: float = np.radians(15)
    """Largest change one new frame may ask for."""


def aim_pixel_at_height(
    calibration: WristCameraCalibration, height_fraction: float
) -> tuple[float, float]:
    """A pixel on the image's centre column, `height_fraction` of the way down.

    The gripper fingers cover the bottom of the wrist image, so keeping a hand
    around 0.3 keeps all of it in view.
    """
    matrix = calibration.intrinsics.camera_matrix
    return float(matrix[0, 2]), height_fraction * calibration.intrinsics.image_height


class CameraAimer:
    def __init__(
        self,
        calibration: WristCameraCalibration,
        kinematics: ArmKinematics,
        start_joints: np.ndarray,
        limits: AimLimits = AimLimits(),
        gain: float = 0.6,
        target_distance_m: float = 0.6,
        aim_pixel: tuple[float, float] | None = None,
    ) -> None:
        """`aim_pixel` is where targets are brought in the image; None means the
        optical centre. Use a point above the gripper fingers to keep a hand
        clear of them."""
        self._calibration = calibration
        self._kinematics = kinematics
        self._start = np.asarray(start_joints, dtype=np.float64)
        self._limits = limits
        self._gain = gain
        self._distance = target_distance_m
        matrix = calibration.intrinsics.camera_matrix
        self.aim_pixel = aim_pixel or (float(matrix[0, 2]), float(matrix[1, 2]))
        direction = calibration.direction_in_camera(self.aim_pixel)
        self._aim = direction[:2] / direction[2]

    def joints_to_center(
        self, pixel: tuple[float, float], joints_at_capture: np.ndarray
    ) -> np.ndarray:
        """Joints that bring `pixel` (seen at `joints_at_capture`) to the aim pixel."""
        return self.joints_to_aim_at(
            self.point_seen_at(pixel, joints_at_capture), joints_at_capture
        )

    def point_seen_at(
        self, pixel: tuple[float, float], joints_at_capture: np.ndarray
    ) -> np.ndarray:
        """The world point behind `pixel`, `target_distance_m` along its line of sight.

        The exact distance matters little: the camera barely translates.
        """
        origin, direction = self._calibration.ray_through_pixel(
            self._world_from_camera(joints_at_capture), pixel
        )
        return origin + self._distance * direction

    def pixel_of(self, point: np.ndarray, joints: np.ndarray) -> tuple[float, float]:
        """Where a world point appears in the image taken at `joints`, lens included."""
        camera_from_world = invert(self._world_from_camera(joints))
        u, v = project_points(
            self._calibration.intrinsics, camera_from_world, np.array([point])
        )[0]
        return float(u), float(v)

    def joints_to_aim_at(
        self, target: np.ndarray, joints_reference: np.ndarray
    ) -> np.ndarray:
        """Joints that point the camera at a world point, starting from `joints_reference`.

        Only pan and wrist flex differ from the start pose.
        """
        joints = self._start.copy()
        joints[list(AIM_JOINTS)] = joints_reference[list(AIM_JOINTS)]
        solved = self._solve(joints, target)

        # Move only part of the way per frame: detections are noisy.
        wanted = joints_reference + self._gain * (solved - joints_reference)
        return self._clamp(wanted, joints_reference)

    def _world_from_camera(self, joints: np.ndarray) -> np.ndarray:
        return (
            self._kinematics.world_from_tool(joints)
            @ self._calibration.tool_from_camera
        )

    def _aim_error(self, joints: np.ndarray, target: np.ndarray) -> np.ndarray:
        in_camera = invert(self._world_from_camera(joints)) @ np.append(target, 1.0)
        x, y, z = in_camera[:3]
        return np.array([x / z, y / z]) - self._aim

    def _solve(self, joints: np.ndarray, target: np.ndarray) -> np.ndarray:
        # Gauss-Newton on two joints with a numeric Jacobian; converges in a few steps.
        joints = joints.copy()
        delta = 1e-4
        for _ in range(6):
            error = self._aim_error(joints, target)
            jacobian = np.zeros((2, 2))
            for column, joint in enumerate(AIM_JOINTS):
                nudged = joints.copy()
                nudged[joint] += delta
                jacobian[:, column] = (self._aim_error(nudged, target) - error) / delta
            step = np.linalg.lstsq(jacobian, -error, rcond=None)[0]
            joints[list(AIM_JOINTS)] += step
            if np.max(np.abs(step)) < 1e-5:
                break
        return joints

    def _clamp(self, wanted: np.ndarray, current: np.ndarray) -> np.ndarray:
        # ROBOT-SAFETY: limit both the per-frame step and the total excursion
        # from the start pose; every other joint stays at its start value.
        result = self._start.copy()
        for joint, excursion in (
            (PAN, self._limits.pan),
            (WRIST_FLEX, self._limits.wrist_flex),
        ):
            step = np.clip(
                wanted[joint] - current[joint], -self._limits.step, self._limits.step
            )
            result[joint] = np.clip(
                current[joint] + step,
                self._start[joint] - excursion,
                self._start[joint] + excursion,
            )
        # ROBOT-SAFETY: and inside the joint limits, or the station refuses
        # the move (seen: wrist flex 1.675 against 1.658 when aiming low).
        return self._kinematics.inside_limits(result)
