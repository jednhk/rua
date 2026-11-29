"""Fast 1-shot VLM + 3D phone_scene_cam projection + continuous JointStream SO-101 assembler."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    PreviewRefused,
    ProjectedPoseOutcome,
)
from hebbian_rua.client.station_client import (
    JointSpeedRadiansPerSecond,
    WorldPositionMeters,
)

from assembler import FastStreamDriver, joint_dist
from vision import detect_parts_openai

CALIB_PATH = Path(__file__).resolve().parent / "phone_calib_3d.json"
STATION_URL = "http://127.0.0.1:8792"
PHONE_CAM_URL = f"{STATION_URL}/cameras/phone_scene_cam"
LOG_DIR = Path(
    "/Users/jedng/.gemini/antigravity-cli/brain/0ea195d4-54c8-49ee-8841-d515383c66d5/scratch/phone_runs"
)

PHONE_PROMPT = """You are a precision robotics vision system.
Image 1 is the SO-101 6-step Visual Reference Sheet (Steps 1-6):
  1: Base (large grey V-wings with diamond grid + tall rectangular center tower)
  2: Motor 1 (black STS3215 servo sitting next to the white/black box labeled "L1")
  3: Base Motor Holder (grey smooth elongated collar with 2 side cable clips — NO diamond holes)
  4: Shoulder Part (grey C-bracket with two round horn mounts)
  5: Shoulder Motor Holder (grey boxy sleeve WITH small diamond/square holes on its walls)
  6: Motor 2 (black STS3215 servo sitting next to the box labeled "L2")

Image 2 is a 1280x720 overhead photo of the desk. The bright white rectangular board/paper on the LEFT-CENTER is the DROP ZONE.

Locate EVERY loose SO-101 part still on the wooden desk (NOT yet placed inside the white drop zone).
Return ONLY valid JSON (no markdown fences) with this exact structure:
{
  "on_paper_steps": [list of step integers clearly resting INSIDE the white drop zone],
  "parts": [
    {
      "step": 1,
      "name": "Base",
      "grasp_yx_1000": [y, x],
      "narrow_grasp_angle_deg": 0
    }
  ]
}
Coordinates are normalized 0..1000 where [0,0] is top-left and [1000,1000] is bottom-right.
CRITICAL GRASP RULES:
- Only list a step in `on_paper_steps` if its body is clearly sitting INSIDE the white drop zone (NOT merely touching its right edge!).
- Step 1 (Base): point directly to the CENTER OF THE TOP FACE of the tall rectangular center tower (right on the center hole of the tall tower jutting up, NOT the flat diamond wings!).
- Step 2 (Motor 1) & Step 6 (Motor 2): point directly to the center of the black servo body itself (near its round silver horn, NOT the cardboard box!).
- Step 3 (Base Motor Holder) & Step 5 (Shoulder Motor Holder): point to the middle of ONE sturdy flat straight wall edge suitable for pinching cleanly.
- Step 4 (Shoulder Part): point to the center of the sturdy straight central bridge connecting the two horn mounts.
- narrow_grasp_angle_deg: angle in image degrees [0..180) of the JAW CLOSING LINE across the narrowest opposite flat walls (0 = jaws close horizontally left-right; 90 = jaws close vertically top-bottom)."""


@dataclass(frozen=True)
class PartSpec:
    step: int
    name: str
    z_visual_mm: float      # 3D height of the VLM-clicked feature for exact ray-plane intersection
    z_grasp_mm: float       # tool tip height when clamping
    z_hover_offset_mm: float
    z_drop_mm: float
    pre_open: float
    drop_xy_mm: tuple[float, float]


PART_SPECS: dict[int, PartSpec] = {
    1: PartSpec(1, "Base",                  z_visual_mm=65.0, z_grasp_mm=44.0, z_hover_offset_mm=42.0, z_drop_mm=44.0, pre_open=0.68, drop_xy_mm=(175.0, 165.0)),
    2: PartSpec(2, "Motor 1 (L1)",          z_visual_mm=38.0, z_grasp_mm=22.0, z_hover_offset_mm=40.0, z_drop_mm=26.0, pre_open=0.55, drop_xy_mm=(250.0, 130.0)),
    3: PartSpec(3, "Base Motor Holder",     z_visual_mm=25.0, z_grasp_mm=16.0, z_hover_offset_mm=38.0, z_drop_mm=20.0, pre_open=0.50, drop_xy_mm=(255.0, 185.0)),
    4: PartSpec(4, "Shoulder Part",         z_visual_mm=32.0, z_grasp_mm=22.0, z_hover_offset_mm=40.0, z_drop_mm=26.0, pre_open=0.62, drop_xy_mm=(210.0, 195.0)),
    5: PartSpec(5, "Shoulder Motor Holder", z_visual_mm=28.0, z_grasp_mm=18.0, z_hover_offset_mm=38.0, z_drop_mm=22.0, pre_open=0.50, drop_xy_mm=(280.0, 160.0)),
    6: PartSpec(6, "Motor 2 (L2)",          z_visual_mm=38.0, z_grasp_mm=22.0, z_hover_offset_mm=40.0, z_drop_mm=26.0, pre_open=0.55, drop_xy_mm=(210.0, 130.0)),
}


def load_phone_calib() -> tuple[list[float], np.ndarray]:
    d = json.loads(CALIB_PATH.read_text())
    return d["park_joints"], np.array(d["P_3x4_mm"], dtype=np.float64)


def unproject_uv_at_z(P: np.ndarray, u: float, v: float, z_mm: float) -> tuple[float, float]:
    M = np.array(
        [
            [P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
            [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]],
        ],
        dtype=np.float64,
    )
    rhs = np.array(
        [
            -(P[0, 2] - u * P[2, 2]) * z_mm - (P[0, 3] - u * P[2, 3]),
            -(P[1, 2] - v * P[2, 2]) * z_mm - (P[1, 3] - v * P[2, 3]),
        ],
        dtype=np.float64,
    )
    xy = np.linalg.solve(M, rhs)
    return float(xy[0]), float(xy[1])


def grab_phone_jpeg() -> bytes:
    return urllib.request.urlopen(PHONE_CAM_URL, timeout=5).read()


async def solve_joints_smart(
    arm,
    pos_mm: tuple[float, float, float],
    jaw_yaw_deg: float,
    ref_joints: list[float] | None = None,
) -> tuple[list[float], bool]:
    """Resolve reachable joints closest to ref_joints, smoothly tilting for far outer reach (r > 290mm)."""
    x_m, y_m, z_m = pos_mm[0] / 1000.0, pos_mm[1] / 1000.0, pos_mm[2] / 1000.0
    target = WorldPositionMeters([x_m, y_m, z_m])
    r = math.hypot(x_m, y_m)
    ux, uy = (x_m / r, y_m / r) if r > 1e-3 else (1.0, 0.0)

    y1, y2 = math.radians(jaw_yaw_deg), math.radians((jaw_yaw_deg + 180.0) % 360.0)
    tilts = [0.0, 0.25, 0.45, 0.60] if r > 0.285 else [0.0, 0.22, 0.38]

    exact: list[list[float]] = []
    approx: list[tuple[float, list[float]]] = []

    for tilt in tilts:
        app = [tilt * ux, tilt * uy, -math.sqrt(max(0.01, 1.0 - tilt * tilt))]
        p1, p2 = await asyncio.gather(
            arm.preview_pose(target, GraspOrientation(approach=app, jaw_yaw_radians=y1)),
            arm.preview_pose(target, GraspOrientation(approach=app, jaw_yaw_radians=y2)),
        )
        for prev in (p1, p2):
            if not isinstance(prev, PreviewRefused) and isinstance(prev.outcome, ProjectedPoseOutcome):
                j = list(prev.outcome.pose.joints)
                if prev.outcome.within_tolerance:
                    exact.append(j)
                else:
                    approx.append((prev.outcome.pose.position_error_meters, j))
        if exact:
            break

    if exact:
        if ref_joints is not None:
            exact.sort(key=lambda j: joint_dist(j, ref_joints))
        return exact[0], True
    if approx:
        approx.sort(
            key=lambda pair: (
                round(pair[0], 3),
                joint_dist(pair[1], ref_joints) if ref_joints else 0.0,
            )
        )
        return approx[0][1], False
    raise RuntimeError(f"No reachable IK near {pos_mm} mm")


async def pick_and_place_fast(
    driver: FastStreamDriver,
    spec: PartSpec,
    target_xy_mm: tuple[float, float],
    jaw_yaw_deg: float,
    start_joints: list[float],
    return_joints: list[float] | None = None,
) -> dict:
    t_start = time.monotonic()
    x, y = target_xy_mm
    dx, dy = spec.drop_xy_mm
    z_g = spec.z_grasp_mm
    z_h = z_g + spec.z_hover_offset_mm
    z_d = spec.z_drop_mm
    z_dh = z_d + 45.0

    # 0. Pre-solve chained nearest-branch IK (~8 ms)
    t0 = time.monotonic()
    j_hover, _ = await solve_joints_smart(driver.arm, (x, y, z_h), jaw_yaw_deg, ref_joints=start_joints)
    j_grasp, _ = await solve_joints_smart(driver.arm, (x, y, z_g), jaw_yaw_deg, ref_joints=j_hover)
    # Direct joint-space lift (zero wrist flip!)
    j_lift = [
        j_grasp[0],
        max(-1.60, j_grasp[1] - 0.36),
        j_grasp[2],
        min(1.75, j_grasp[3] + 0.26),
        j_grasp[4],
    ]
    j_drop_h, _ = await solve_joints_smart(driver.arm, (dx, dy, z_dh), jaw_yaw_deg, ref_joints=j_lift)
    j_drop, _ = await solve_joints_smart(driver.arm, (dx, dy, z_d), jaw_yaw_deg, ref_joints=j_drop_h)
    j_drop_l = [
        j_drop[0],
        max(-1.60, j_drop[1] - 0.34),
        j_drop[2],
        min(1.75, j_drop[3] + 0.24),
        j_drop[4],
    ]
    timings: dict[str, float] = {"ik": time.monotonic() - t0}

    # 1. Hover + pre-open concurrently!
    t0 = time.monotonic()
    await asyncio.gather(
        driver.goto(j_hover, tol_rad=0.14),
        driver.set_grip(spec.pre_open),
    )
    timings["hover"] = time.monotonic() - t0

    # 2. Descend onto part
    timings["descend"] = await driver.goto(j_grasp, tol_rad=0.04)

    # 3. Close gripper with hardware contact detection
    dt_close, outcome, opening = await driver.set_grip(0.02)
    timings["close"] = dt_close
    grasped = opening > 0.045 or outcome == "stopped_short"

    if not grasped:
        t_r = time.monotonic()
        j_retry, _ = await solve_joints_smart(
            driver.arm, (x, y, max(12.0, z_g - 8.0)), jaw_yaw_deg, ref_joints=j_grasp
        )
        await asyncio.gather(driver.goto(j_retry, tol_rad=0.04), driver.set_grip(spec.pre_open))
        _, outcome, opening = await driver.set_grip(0.02)
        grasped = opening > 0.045 or outcome == "stopped_short"
        timings["retry"] = time.monotonic() - t_r

    # 4. Lift clear (blends straight into transit)
    timings["lift"] = await driver.goto(j_lift, tol_rad=0.16)

    # 5. Transit directly over drop slot (blends straight into lower)
    timings["transit"] = await driver.goto(j_drop_h, tol_rad=0.16)

    # 6. Lower onto white drop zone
    timings["lower"] = await driver.goto(j_drop, tol_rad=0.06)

    # 7. Fast overlapped release (lift starts as soon as jaws clear part!)
    t0 = time.monotonic()
    rel_task = asyncio.create_task(driver.set_grip(0.58))
    while not rel_task.done():
        st_r = await driver.arm.state()
        if float(st_r.gripper_opening or 0.0) >= 0.38 or (time.monotonic() - t0) > 0.40:
            break
        await asyncio.sleep(0.02)
    timings["release"] = time.monotonic() - t0

    # 8. Lift clear (and park only if last)
    t_c = time.monotonic()
    await driver.goto(j_drop_l, tol_rad=0.16)
    await rel_task
    if return_joints is not None:
        await driver.goto(return_joints, tol_rad=0.06)
    timings["clear"] = time.monotonic() - t_c

    return {
        "ok": True,
        "grasped": grasped,
        "close_opening": round(opening, 3),
        "close_outcome": outcome,
        "motion_s": round(time.monotonic() - t_start, 2),
        "timings": {k: round(v, 2) for k, v in timings.items()},
    }


async def run_phone_assembler(
    steps_to_run: list[int],
    model: str = "gpt-6.2-sol",
    service_tier: str | None = "ultrafast",
    speed_fast: float = 2.5,
    resize_width: int = 768,
) -> None:
    import vision as vis_mod

    vis_mod.PROMPT = PHONE_PROMPT  # Use overhead phone_scene_cam prompt!
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    park_joints, P = load_phone_calib()

    async with StationClient() as station:
        arm = station.arm("arm")
        async with station.holding_lease("phone_fast_assembler") as lease:
            moving = lease.arm("arm")
            st = await arm.state()
            if st.mode != ArmMode.holding:
                en = await arm.enable()
                assert en.completed, f"Enable failed: {en}"

            # Park out of the central parts area if needed before the single overview photo
            cur_j = np.array(st.measured_joints)
            if np.max(np.abs(cur_j - np.array(park_joints))) > 0.20:
                await moving.move_to_joints(
                    park_joints, max_joint_speed=JointSpeedRadiansPerSecond(speed_fast)
                )
                await asyncio.sleep(0.45)

            t_all = time.monotonic()
            ts = int(time.time())
            ov_jpeg = grab_phone_jpeg()
            (LOG_DIR / f"before_{ts}.jpg").write_bytes(ov_jpeg)

            det, vlm_s = detect_parts_openai(
                ov_jpeg,
                model=model,
                reasoning_effort="low",
                service_tier=service_tier,
                resize_width=resize_width,
            )
            print(
                f"\n[VISION] {model} ({service_tier}) localized {len(det.get('parts', []))} parts in {vlm_s:.2f} s"
            )
            print(f"  on_paper_steps: {det.get('on_paper_steps')}")

            by_step = {int(p["step"]): p for p in det.get("parts", [])}
            img = cv2.imdecode(np.frombuffer(ov_jpeg, np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]

            st = await arm.state()
            driver = FastStreamDriver(station, lease, "arm", max_speed=speed_fast)
            await driver.start(list(st.measured_joints))
            results = []

            try:
                cur_ref = list(st.measured_joints)
                for idx, step in enumerate(steps_to_run):
                    if step not in by_step:
                        print(f"[SKIP] Step {step} not detected on desk")
                        continue
                    p = by_step[step]
                    spec = PART_SPECS[step]
                    gy, gx = p["grasp_yx_1000"]
                    u, v = gx * w / 1000.0, gy * h / 1000.0
                    wx, wy = unproject_uv_at_z(P, u, v, spec.z_visual_mm)
                    img_ang = float(p.get("narrow_grasp_angle_deg", 0.0))
                    jaw_yaw_deg = (90.0 - img_ang) % 180.0

                    print(
                        f"\n[STEP {step}: {spec.name}] uv=({u:.0f},{v:.0f}) @z={spec.z_visual_mm:.0f} "
                        f"-> world=({wx:.1f}, {wy:.1f}) mm, yaw={jaw_yaw_deg:.1f}° -> drop={spec.drop_xy_mm}"
                    )
                    cv2.circle(img, (int(u), int(v)), 10, (0, 255, 0), 3)
                    cv2.putText(
                        img, f"S{step}", (int(u) + 12, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
                    )

                    is_last = idx == len(steps_to_run) - 1
                    res = await pick_and_place_fast(
                        driver,
                        spec,
                        (wx, wy),
                        jaw_yaw_deg,
                        start_joints=cur_ref,
                        return_joints=park_joints if is_last else None,
                    )
                    cur_ref = list((await arm.state()).measured_joints)
                    results.append({"step": step, "name": spec.name, **res})
                    print(
                        f"  -> motion={res['motion_s']}s | grasped={res['grasped']} "
                        f"(open={res['close_opening']}, {res['close_outcome']}) | {res['timings']}"
                    )
            finally:
                await driver.stop()

            cv2.imwrite(str(LOG_DIR / f"annotated_{ts}.jpg"), img)
            await asyncio.sleep(0.5)
            (LOG_DIR / f"after_{ts}.jpg").write_bytes(grab_phone_jpeg())

            total_wall = time.monotonic() - t_all
            n_done = len(results)
            n_ok = sum(1 for r in results if r["grasped"])
            print("\n" + "=" * 60)
            print(
                f"SUMMARY: {n_ok}/{n_done} grasped | VLM={vlm_s:.2f}s | Total wall={total_wall:.2f}s"
                + (f" ({total_wall/n_done:.2f} s/part)" if n_done else "")
            )
            print(f"Saved: annotated_{ts}.jpg, after_{ts}.jpg")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="1")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--tier", default="ultrafast")
    ap.add_argument("--speed", type=float, default=2.5)
    ap.add_argument("--resize", type=int, default=768)
    args = ap.parse_args()
    steps = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    tier = None if args.tier.lower() == "none" else args.tier
    asyncio.run(
        run_phone_assembler(
            steps,
            model=args.model,
            service_tier=tier,
            speed_fast=args.speed,
            resize_width=args.resize,
        )
    )


if __name__ == "__main__":
    main()
