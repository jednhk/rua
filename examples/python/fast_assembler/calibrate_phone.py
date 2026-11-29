"""7-point 3D self-calibration for fixed overhead `phone_scene_cam` using unobstructed tilted jaw tips."""

from __future__ import annotations

import asyncio
import json
import math
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import JointSpeedRadiansPerSecond, WorldPositionMeters

OUT = Path(
    "/Users/jedng/.gemini/antigravity-cli/brain/0ea195d4-54c8-49ee-8841-d515383c66d5/scratch/phone_calib"
)
CAM = "http://127.0.0.1:8792/cameras/phone_scene_cam"
# Swing arm slightly left/back out of the central part zone so all 6 parts + paper are unobstructed
PARK_JOINTS = [1.05, -1.25, 0.95, 0.70, 1.50]


def snap(name: str) -> bytes:
    data = urllib.request.urlopen(CAM, timeout=5).read()
    (OUT / f"{name}.jpg").write_bytes(data)
    return data


async def capture_points() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    async with StationClient() as station:
        arm = station.arm("arm")
        async with station.holding_lease("phone_scene_cam 3D calib v2") as lease:
            moving = lease.arm("arm")
            st = await arm.state()
            if st.mode != ArmMode.holding:
                en = await arm.enable()
                assert en.completed, f"Enable failed: {en}"

            await moving.set_gripper(0.02, max_joint_speed=JointSpeedRadiansPerSecond(2.2))
            await moving.move_to_joints(
                PARK_JOINTS, max_joint_speed=JointSpeedRadiansPerSecond(2.0)
            )
            await asyncio.sleep(0.55)
            snap("bg")
            print("Captured clean unobstructed bg.jpg")

            # Tilt gripper forward (+0.78 along radial X/Y, -0.62 down) so the closed white+black
            # jaw tips protrude cleanly in front of the wrist and are 100% visible from overhead!
            pts = [
                ("p0_nl", [0.185,  0.140, 0.040]),  # near white paper, low
                ("p1_fl", [0.275,  0.130, 0.040]),  # far white paper, low
                ("p2_fc", [0.295,  0.000, 0.040]),  # far center (near L1), low
                ("p3_fr", [0.270, -0.115, 0.040]),  # far right (near L2/Base), low
                ("p4_nr", [0.195, -0.125, 0.055]),  # near right (above Base), mid-low
                ("p5_hl", [0.225,  0.100, 0.115]),  # high left
                ("p6_hr", [0.225, -0.095, 0.115]),  # high right
            ]
            meta: dict = {}
            for name, pos in pts:
                r = math.hypot(pos[0], pos[1])
                ux, uy = pos[0] / r, pos[1] / r
                app = [0.78 * ux, 0.78 * uy, -0.625]
                best = None
                for yaw_deg in (90.0, 270.0, 0.0):
                    p = await arm.preview_pose(
                        WorldPositionMeters(pos),
                        GraspOrientation(approach=app, jaw_yaw_radians=math.radians(yaw_deg)),
                    )
                    if not isinstance(p, PreviewRefused) and isinstance(
                        p.outcome, ProjectedPoseOutcome
                    ):
                        if p.outcome.within_tolerance:
                            best = p.outcome.pose
                            break
                        if (
                            best is None
                            or p.outcome.pose.position_error_meters
                            < best.position_error_meters
                        ):
                            best = p.outcome.pose
                if best is None:
                    print("SKIP", name)
                    continue
                res = await moving.move_to_pose(
                    WorldPositionMeters(best.position),
                    QuaternionOrientation(quaternion=best.quaternion),
                    max_joint_speed=JointSpeedRadiansPerSecond(2.3),
                )
                await asyncio.sleep(0.55)
                st = await arm.state()
                snap(name)
                pos_mm = [round(v * 1000.0, 2) for v in st.tool.position]
                meta[name] = {
                    "position_mm": pos_mm,
                    "joints": [round(v, 4) for v in st.measured_joints],
                    "outcome": str(res.outcome),
                }
                print(f"{name:8s}: {res.outcome:9s} pos_mm={pos_mm}")

            await moving.move_to_joints(
                PARK_JOINTS, max_joint_speed=JointSpeedRadiansPerSecond(2.3)
            )
            await asyncio.sleep(0.5)
            snap("parked")

    (OUT / "meta_v2.json").write_text(json.dumps(meta, indent=2))
    return meta


def make_contact_sheet(meta: dict) -> None:
    tiles = []
    for name in meta:
        img = cv2.imread(str(OUT / f"{name}.jpg"))
        h, w = img.shape[:2]
        vis = img.copy()
        for x in range(0, w, 100):
            cv2.line(vis, (x, 0), (x, h), (0, 255, 0), 1)
            cv2.putText(vis, str(x), (x + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for y in range(0, h, 100):
            cv2.line(vis, (0, y), (w, y), (0, 255, 0), 1)
            cv2.putText(vis, str(y), (4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(
            vis,
            f"{name} {meta[name]['position_mm']}",
            (10, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imwrite(str(OUT / f"{name}_grid.jpg"), vis)
        tiles.append(cv2.resize(vis, (640, 360)))
    while len(tiles) % 2 != 0:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
    cv2.imwrite(str(OUT / "contact_sheet_v2.jpg"), np.vstack(rows))
    print("Saved contact_sheet_v2.jpg")


def main() -> None:
    meta = asyncio.run(capture_points())
    make_contact_sheet(meta)


if __name__ == "__main__":
    main()
