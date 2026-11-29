"""Fit joint-zero corrections and the wrist camera mount together from board views.

Reads the latest calibration session (views.json + images with measured joints),
detects the ChArUco board in each view and minimises corner reprojection error over:

    shoulder_lift, elbow_flex, wrist_flex zero corrections (shoulder pan is
        indistinguishable from turning the board, wrist roll from turning the camera
        mount, so both stay fixed),
    gripper_link_from_camera (6), world_from_board (6), board square size (1).

Lens intrinsics come from calibration/wrist_camera.json (the lens fit is good on its
own). No motion. Prints the corrections to add to setup.toml's joint_offsets_radians;
it does not edit any file.

    PYTHONPATH=. uv run ... python fit_joint_offsets.py [--urdf PATH]
"""

import argparse
import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from point_and_pick.capture_session import CaptureSession, latest_session
from point_and_pick.charuco_board import BoardFinder
from scipy.optimize import least_squares  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python
from scipy.spatial.transform import Rotation  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python

HERE = Path(__file__).resolve().parent
CHAIN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FITTED = [1, 2, 3]  # lift, elbow, flex
_LOCAL_MAC_URDF = (
    Path.home()
    / ".config/rua/station-5B7B008348/robots/so101/robot-soft-gripper-camera.urdf"
)
_REPO_URDF = HERE.parents[2] / "robots/so101/robot-soft-gripper-camera.urdf"
DEFAULT_URDF = _LOCAL_MAC_URDF if _LOCAL_MAC_URDF.exists() else _REPO_URDF


def transform(
    rotation: np.ndarray, translation: Sequence[float] | np.ndarray
) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rotation, translation
    return t


def _numbers(joint: ET.Element, child: str, attribute: str) -> list[float]:
    """A URDF joint's `<child attribute="x y z">` as floats; a clear error if missing."""
    element = joint.find(child)
    text = None if element is None else element.get(attribute)
    if text is None:
        raise ValueError(f"URDF joint {joint.get('name')!r} has no {child} {attribute}")
    return [float(v) for v in text.split()]


def load_chain(urdf: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    joints = {j.get("name"): j for j in ET.parse(urdf).getroot().findall("joint")}
    chain = []
    for name in CHAIN:
        j = joints[name]
        xyz = _numbers(j, "origin", "xyz")
        rpy = _numbers(j, "origin", "rpy")
        axis = np.array(_numbers(j, "axis", "xyz"))
        chain.append(
            (transform(Rotation.from_euler("xyz", rpy).as_matrix(), xyz), axis)
        )
    return chain


def fk(
    chain: list[tuple[np.ndarray, np.ndarray]], joints: Sequence[float] | np.ndarray
) -> np.ndarray:
    """world (base_link) from gripper_link."""
    t = np.eye(4)
    # Not strict: callers may pass all six joints; the chain uses the first five.
    for (origin, axis), q in zip(chain, joints, strict=False):
        t = (
            t
            @ origin
            @ transform(Rotation.from_rotvec(axis * q).as_matrix(), [0, 0, 0])
        )
    return t


def pose(p: np.ndarray) -> np.ndarray:
    return transform(Rotation.from_rotvec(p[:3]).as_matrix(), p[3:6])


def tool_matrix(tool: dict) -> np.ndarray:
    return transform(
        Rotation.from_quat(tool["quaternion_xyzw"]).as_matrix(), tool["position_m"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument(
        "--square-mm", type=float, required=True, help="measured board square"
    )
    parser.add_argument("--board-thickness-mm", type=float, default=1.0)
    args = parser.parse_args()

    calibration = json.loads((HERE / "calibration/wrist_camera.json").read_text())
    k = np.array(calibration["camera_matrix"], float)
    dist = np.array(calibration["distortion"], float)
    session = CaptureSession.load(latest_session(HERE / "calibration/sessions"))
    finder = BoardFinder(session.board)
    chain = load_chain(args.urdf)

    views = []
    for view in session.views:
        detection = finder.find(session.image(view))
        if detection is not None:
            views.append(
                (
                    np.array(view.joints_rad[:5]),
                    detection,
                    np.array(view.tool.world_from_tool, float),
                )
            )
    print(
        f"{len(views)} views with the board, {sum(d.corner_count for _, d, _ in views)} corners"
    )

    # Check the URDF chain against the station: tool = fk @ constant for every view.
    constants = [np.linalg.inv(fk(chain, q)) @ tool for q, _, tool in views]
    spread_mm = (
        max(np.linalg.norm(c[:3, 3] - constants[0][:3, 3]) for c in constants) * 1000
    )
    spread_deg = max(
        Rotation.from_matrix(c[:3, :3] @ constants[0][:3, :3].T).magnitude()
        for c in constants
    )
    print(
        f"URDF chain vs station tool pose: spread {spread_mm:.2f} mm, {math.degrees(spread_deg):.2f} deg (should be ~0)"
    )
    gripper_from_tool = constants[0]

    # Initial guesses: camera mount from the existing solve; board from one view's PnP.
    x0_matrix = gripper_from_tool @ np.array(calibration["tool_from_camera"], float)
    q, det, _ = views[0]
    scale = args.square_mm / 1000 / session.board.square_length_m
    _, rvec, tvec = cv2.solvePnP(det.object_points * scale, det.image_points, k, dist)
    camera_from_board = transform(cv2.Rodrigues(rvec)[0], tvec.ravel())
    w0_matrix = fk(chain, q) @ x0_matrix @ camera_from_board

    def pack(m: np.ndarray) -> np.ndarray:
        return np.r_[Rotation.from_matrix(m[:3, :3]).as_rotvec(), m[:3, 3]]

    def residuals(p: np.ndarray, fit_offsets: bool = True) -> np.ndarray:
        delta = np.zeros(5)
        if fit_offsets:
            delta[FITTED] = p[:3]
        x, w = pose(p[3:9]), pose(p[9:15])
        out = []
        for q, det, _ in views:
            camera_from_world = np.linalg.inv(fk(chain, q + delta) @ x)
            cb = camera_from_world @ w
            pts, _ = cv2.projectPoints(
                det.object_points * scale,
                cv2.Rodrigues(cb[:3, :3])[0],
                cb[:3, 3],
                k,
                dist,
            )
            out.append((pts.reshape(-1, 2) - det.image_points).ravel())
        # The board lies flat on the table: height = its thickness, normal vertical.
        out.append(
            [
                5.0 * (w[2, 3] * 1000 - args.board_thickness_mm),
                200.0 * w[0, 2],
                200.0 * w[1, 2],
            ]
        )
        return np.concatenate([np.ravel(o) for o in out])

    x0_matrix[:3, 3] *= scale  # the existing solve used the 25 mm default
    start = np.r_[np.zeros(3), pack(x0_matrix), pack(w0_matrix)]

    def report(label: str, p: np.ndarray, fit_offsets: bool) -> float:
        r = residuals(p, fit_offsets)[:-3].reshape(-1, 2)
        rms = math.sqrt(np.mean(np.sum(r**2, axis=1)))
        w = pose(p[9:15])
        print(
            f"{label}: RMS {rms:.1f} px, board height {w[2, 3] * 1000:.1f} mm, "
            f"board tilt {math.degrees(math.acos(min(1, abs(w[2, 2])))):.1f} deg, "
            f"camera {np.linalg.norm(pose(p[3:9])[:3, 3]) * 1000:.0f} mm from gripper_link"
        )
        return rms

    # Baseline: camera mount + board + scale only, joints as calibrated.
    base = least_squares(
        lambda p: residuals(np.r_[np.zeros(3), p], False),
        start[3:],
        loss="soft_l1",
        f_scale=3.0,
    )
    report("joints as calibrated", np.r_[np.zeros(3), base.x], False)
    full = least_squares(
        residuals, np.r_[np.zeros(3), base.x], loss="soft_l1", f_scale=3.0
    )
    report("with joint corrections", full.x, True)

    names = [CHAIN[i] for i in FITTED]
    print("\njoint zero corrections (add to setup.toml joint_offsets_radians):")
    for name, value in zip(names, full.x[:3], strict=True):
        print(f"  {name:14} {math.degrees(value):+6.2f} deg  ({value:+.4f} rad)")
    print("\nThis only reports; nothing was changed.")


if __name__ == "__main__":
    main()
