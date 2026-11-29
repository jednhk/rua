"""Fast 1-shot VLM + calibrated homography + continuous JointStream pick-and-place engine."""

from __future__ import annotations

import argparse
import asyncio
import math
import time
import urllib.request
import uuid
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
    StationStreamJointsCommand,
)
from hebbian_rua.client.station_client import (
    JointSpeedRadiansPerSecond,
    WorldPositionMeters,
)

from vision import detect_parts_openai, load_homography, uv_to_world_mm


@dataclass(frozen=True)
class PartSpec:
    step: int
    name: str
    z_grasp_mm: float
    z_hover_offset_mm: float
    z_drop_mm: float
    pre_open: float
    drop_xy_mm: tuple[float, float]
    parallax_dz_mm: float = 0.0


CAM_OV_XY_MM = (195.0, 9.0)
CAM_OV_H_MM = 230.0

PART_SPECS: dict[int, PartSpec] = {
    1: PartSpec(1, "Base",                  z_grasp_mm=34.0, z_hover_offset_mm=44.0, z_drop_mm=38.0, pre_open=0.58, drop_xy_mm=(160.0, 165.0), parallax_dz_mm=28.0),
    2: PartSpec(2, "Motor 1 (L1)",          z_grasp_mm=22.0, z_hover_offset_mm=40.0, z_drop_mm=26.0, pre_open=0.52, drop_xy_mm=(215.0, 145.0), parallax_dz_mm=8.0),
    3: PartSpec(3, "Base Motor Holder",     z_grasp_mm=18.0, z_hover_offset_mm=40.0, z_drop_mm=22.0, pre_open=0.55, drop_xy_mm=(215.0, 195.0), parallax_dz_mm=5.0),
    4: PartSpec(4, "Shoulder Part",         z_grasp_mm=22.0, z_hover_offset_mm=42.0, z_drop_mm=26.0, pre_open=0.60, drop_xy_mm=(160.0, 205.0), parallax_dz_mm=5.0),
    5: PartSpec(5, "Shoulder Motor Holder", z_grasp_mm=20.0, z_hover_offset_mm=40.0, z_drop_mm=24.0, pre_open=0.72, drop_xy_mm=(242.0, 155.0), parallax_dz_mm=5.0),
    6: PartSpec(6, "Motor 2 (L2)",          z_grasp_mm=22.0, z_hover_offset_mm=40.0, z_drop_mm=26.0, pre_open=0.52, drop_xy_mm=(242.0, 195.0), parallax_dz_mm=8.0),
}

STATION_URL = "http://127.0.0.1:8792"
CAM_URL = f"{STATION_URL}/cameras/usb"
LOG_DIR = Path(
    "/Users/jedng/.gemini/antigravity-cli/brain/0ea195d4-54c8-49ee-8841-d515383c66d5/scratch/runs"
)


def grab_usb_jpeg() -> bytes:
    return urllib.request.urlopen(CAM_URL, timeout=5).read()


def apply_parallax(wx: float, wy: float, parallax_dz_mm: float) -> tuple[float, float]:
    if parallax_dz_mm <= 0.0:
        return wx, wy
    scale = (CAM_OV_H_MM - parallax_dz_mm) / CAM_OV_H_MM
    cx, cy = CAM_OV_XY_MM
    return cx + scale * (wx - cx), cy + scale * (wy - cy)


def joint_dist(a: list[float], b: list[float]) -> float:
    return float(np.max(np.abs(np.array(a) - np.array(b))))


async def solve_joints(
    arm,
    pos_mm: tuple[float, float, float],
    jaw_yaw_deg: float,
    ref_joints: list[float] | None = None,
    allow_tilt: bool = True,
) -> tuple[list[float], bool]:
    """Resolve reachable joints closest to `ref_joints` (avoids 180° wrist flips!)."""
    x_m, y_m, z_m = pos_mm[0] / 1000.0, pos_mm[1] / 1000.0, pos_mm[2] / 1000.0
    target = WorldPositionMeters([x_m, y_m, z_m])
    r = math.hypot(x_m, y_m)
    ux, uy = (x_m / r, y_m / r) if r > 1e-3 else (1.0, 0.0)

    y1, y2 = math.radians(jaw_yaw_deg), math.radians((jaw_yaw_deg + 180.0) % 360.0)
    approaches = [[0.0, 0.0, -1.0]]
    if allow_tilt:
        approaches.extend(
            [
                [0.20 * ux, 0.20 * uy, -0.980],
                [0.36 * ux, 0.36 * uy, -0.933],
            ]
        )

    exact_candidates: list[list[float]] = []
    approx_candidates: list[tuple[float, list[float]]] = []

    # Query straight-down first; only query tilts if straight-down has no exact match
    p1, p2 = await asyncio.gather(
        arm.preview_pose(target, GraspOrientation(approach=approaches[0], jaw_yaw_radians=y1)),
        arm.preview_pose(target, GraspOrientation(approach=approaches[0], jaw_yaw_radians=y2)),
    )
    for prev in (p1, p2):
        if not isinstance(prev, PreviewRefused) and isinstance(prev.outcome, ProjectedPoseOutcome):
            j = list(prev.outcome.pose.joints)
            if prev.outcome.within_tolerance:
                exact_candidates.append(j)
            else:
                approx_candidates.append((prev.outcome.pose.position_error_meters, j))

    if not exact_candidates and allow_tilt:
        coros = [
            arm.preview_pose(target, GraspOrientation(approach=app, jaw_yaw_radians=y))
            for app in approaches[1:]
            for y in (y1, y2)
        ]
        for prev in await asyncio.gather(*coros):
            if not isinstance(prev, PreviewRefused) and isinstance(prev.outcome, ProjectedPoseOutcome):
                j = list(prev.outcome.pose.joints)
                if prev.outcome.within_tolerance:
                    exact_candidates.append(j)
                else:
                    approx_candidates.append((prev.outcome.pose.position_error_meters, j))

    if exact_candidates:
        if ref_joints is not None:
            exact_candidates.sort(key=lambda j: joint_dist(j, ref_joints))
        return exact_candidates[0], True
    if approx_candidates:
        approx_candidates.sort(key=lambda pair: (round(pair[0], 3), joint_dist(pair[1], ref_joints) if ref_joints else 0.0))
        return approx_candidates[0][1], False
    raise RuntimeError(f"No reachable IK near {pos_mm} mm")


class FastStreamDriver:
    """Streams motors 1-5 continuously while driving motor 6 via hardware contact-aware set_gripper."""

    def __init__(self, station: StationClient, lease, arm_name: str, max_speed: float = 2.5):
        self.station = station
        self.lease = lease
        self.arm_name = arm_name
        self.arm = station.arm(arm_name)
        self.moving = lease.arm(arm_name)
        self.max_speed = max_speed
        self.op_id = uuid.uuid4()
        self.seq = 0
        self.cur_goal: list[float] = []
        self._keepalive_task: asyncio.Task | None = None

    async def start(self, initial_joints: list[float]) -> None:
        self.cur_goal = list(initial_joints)
        # Leave gripper_opening=None so set_gripper owns motor 6 cleanly with contact detection!
        cmd = StationStreamJointsCommand(
            joints=self.cur_goal,
            gripper_opening=None,
            max_joint_speed=self.max_speed,
        )
        ans = await self.lease.send(self.arm_name, cmd, operation_id=self.op_id)
        if ans.status == "refused":
            raise RuntimeError(f"Stream start refused: {ans.reason}: {ans.detail}")
        self._keepalive_task = asyncio.create_task(self._keepalive())

    async def _keepalive(self) -> None:
        while True:
            await asyncio.sleep(0.08)
            self.seq += 1
            await self.lease.update_stream_goal(self.op_id, self.seq, self.cur_goal)

    async def send(self, joints: list[float]) -> None:
        self.cur_goal = list(joints)
        self.seq += 1
        ans = await self.lease.update_stream_goal(self.op_id, self.seq, self.cur_goal)
        if ans.status == "refused":
            raise RuntimeError(f"Stream goal refused: {ans.reason}: {ans.detail}")

    async def goto(
        self,
        joints: list[float],
        tol_rad: float = 0.08,
        timeout_s: float = 3.0,
    ) -> float:
        t0 = time.monotonic()
        target = np.array(joints, dtype=np.float64)
        await self.send(joints)
        while True:
            st = await self.arm.state()
            err = float(np.max(np.abs(np.array(st.measured_joints) - target)))
            dt = time.monotonic() - t0
            if err <= tol_rad or dt >= timeout_s:
                break
            await asyncio.sleep(0.02)
        return time.monotonic() - t0

    async def set_grip(self, opening: float) -> tuple[float, str, float]:
        t0 = time.monotonic()
        res = await self.moving.set_gripper(
            opening, max_joint_speed=JointSpeedRadiansPerSecond(self.max_speed)
        )
        st = await self.arm.state()
        return time.monotonic() - t0, str(res.outcome), float(st.gripper_opening or 0.0)

    async def stop(self) -> None:
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            await asyncio.gather(self._keepalive_task, return_exceptions=True)
        await self.arm.stop()


async def stream_pick_and_place(
    driver: FastStreamDriver,
    spec: PartSpec,
    target_xy_mm: tuple[float, float],
    jaw_yaw_deg: float,
    start_joints: list[float],
    return_joints: list[float] | None = None,
    debug_snap_prefix: str | None = None,
) -> dict:
    t_start = time.monotonic()
    x, y = target_xy_mm
    dx, dy = spec.drop_xy_mm
    z_g = spec.z_grasp_mm
    z_h = z_g + spec.z_hover_offset_mm
    z_d = spec.z_drop_mm
    z_dh = z_d + 45.0

    # 0. Pre-solve chained nearest-branch IK (~10 ms total, ZERO 180° wrist flips!)
    t0 = time.monotonic()
    j_hover, _ = await solve_joints(driver.arm, (x, y, z_h), jaw_yaw_deg, ref_joints=start_joints)
    j_grasp, _ = await solve_joints(driver.arm, (x, y, z_g), jaw_yaw_deg, ref_joints=j_hover)
    # Direct joint-space lift from j_grasp (zero wrist flip! raises tool ~50mm cleanly)
    j_lift = [j_grasp[0], max(-1.60, j_grasp[1] - 0.35), j_grasp[2], min(1.75, j_grasp[3] + 0.25), j_grasp[4]]
    # Solve drop zone keeping wrist_roll close to j_lift
    j_drop_h, _ = await solve_joints(driver.arm, (dx, dy, z_dh), jaw_yaw_deg, ref_joints=j_lift)
    j_drop, _ = await solve_joints(driver.arm, (dx, dy, z_d), jaw_yaw_deg, ref_joints=j_drop_h)
    j_drop_l = [j_drop[0], max(-1.60, j_drop[1] - 0.35), j_drop[2], min(1.75, j_drop[3] + 0.25), j_drop[4]]
    timings: dict[str, float] = {"ik": time.monotonic() - t0}
    deltas = {
        "h": round(joint_dist(j_hover, start_joints), 2),
        "g": round(joint_dist(j_grasp, j_hover), 2),
        "l": round(joint_dist(j_lift, j_grasp), 2),
        "t": round(joint_dist(j_drop_h, j_lift), 2),
        "d": round(joint_dist(j_drop, j_drop_h), 2),
    }

    # 1. Hover + pre-open gripper CONCURRENTLY!
    t0 = time.monotonic()
    _, _ = await asyncio.gather(
        driver.goto(j_hover, tol_rad=0.14),
        driver.set_grip(spec.pre_open),
    )
    timings["hover"] = time.monotonic() - t0

    # 2. Descend straight onto part
    timings["descend"] = await driver.goto(j_grasp, tol_rad=0.04)

    if debug_snap_prefix:
        await asyncio.sleep(0.15)
        (LOG_DIR / f"{debug_snap_prefix}_at_grasp.jpg").write_bytes(grab_usb_jpeg())

    # 3. Close gripper with hardware contact detection (`force_fraction = 0.5`)
    dt_close, outcome, opening = await driver.set_grip(0.02)
    timings["close"] = dt_close
    grasped = opening > 0.045 or outcome == "stopped_short"

    if not grasped:
        t_r = time.monotonic()
        j_retry, _ = await solve_joints(
            driver.arm, (x, y, max(12.0, z_g - 8.0)), jaw_yaw_deg, ref_joints=j_grasp
        )
        await asyncio.gather(driver.goto(j_retry, tol_rad=0.04), driver.set_grip(spec.pre_open))
        _, outcome, opening = await driver.set_grip(0.02)
        grasped = opening > 0.045 or outcome == "stopped_short"
        timings["retry"] = time.monotonic() - t_r

    # 4. Lift clear (blends right into transit!)
    timings["lift"] = await driver.goto(j_lift, tol_rad=0.15)

    # 5. Transit directly over drop slot (blends right into lower!)
    timings["transit"] = await driver.goto(j_drop_h, tol_rad=0.16)

    # 6. Lower onto white paper
    timings["lower"] = await driver.goto(j_drop, tol_rad=0.06)

    # 7. Fast release: command open to 0.55 & start lifting as soon as jaws pass 0.35!
    t0 = time.monotonic()
    rel_task = asyncio.create_task(driver.set_grip(0.58))
    while not rel_task.done():
        st_r = await driver.arm.state()
        if float(st_r.gripper_opening or 0.0) >= 0.38 or (time.monotonic() - t0) > 0.45:
            break
        await asyncio.sleep(0.02)
    timings["release"] = time.monotonic() - t0

    # 8. Lift clear concurrently while gripper finishes opening (and return to overview if last)
    t_c = time.monotonic()
    await driver.goto(j_drop_l, tol_rad=0.16)
    await rel_task
    if return_joints is not None:
        await driver.goto(return_joints, tol_rad=0.05)
    timings["clear"] = time.monotonic() - t_c

    return {
        "ok": True,
        "grasped": grasped,
        "close_opening": round(opening, 3),
        "close_outcome": outcome,
        "motion_s": round(time.monotonic() - t_start, 2),
        "deltas_rad": deltas,
        "timings": {k: round(v, 2) for k, v in timings.items()},
    }


async def run_assembler(
    steps_to_run: list[int],
    model: str = "gpt-6.2-sol",
    service_tier: str | None = "ultrafast",
    speed_fast: float = 2.5,
    resize_width: int = 640,
    dry_run: bool = False,
    debug_snap: bool = False,
) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    overview_joints, H = load_homography()

    async with StationClient() as station:
        arm = station.arm("arm")
        async with station.holding_lease("fast_assembler_stream") as lease:
            moving = lease.arm("arm")
            st = await arm.state()
            if st.mode != ArmMode.holding:
                en = await arm.enable()
                assert en.completed, f"Enable failed: {en}"

            cur_j = np.array(st.measured_joints)
            if np.max(np.abs(cur_j - np.array(overview_joints))) > 0.015:
                await moving.move_to_joints(
                    overview_joints, max_joint_speed=JointSpeedRadiansPerSecond(speed_fast)
                )
                await asyncio.sleep(0.25)

            t_all = time.monotonic()
            ov_jpeg = grab_usb_jpeg()
            ts = int(time.time())
            (LOG_DIR / f"ov_before_{ts}.jpg").write_bytes(ov_jpeg)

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
            results = []

            driver = None
            if not dry_run:
                st = await arm.state()
                driver = FastStreamDriver(station, lease, "arm", max_speed=speed_fast)
                await driver.start(list(st.measured_joints))

            try:
                cur_ref = list(overview_joints)
                for idx, step in enumerate(steps_to_run):
                    if step not in by_step:
                        print(f"[SKIP] Step {step} not detected on desk")
                        continue
                    p = by_step[step]
                    spec = PART_SPECS[step]
                    gy, gx = p["grasp_yx_1000"]
                    u, v = gx * w / 1000.0, gy * h / 1000.0
                    raw_x, raw_y = uv_to_world_mm(H, u, v)
                    wx, wy = apply_parallax(raw_x, raw_y, spec.parallax_dz_mm)
                    img_ang = float(p.get("narrow_grasp_angle_deg", 0.0))
                    jaw_yaw_deg = (90.0 - img_ang) % 180.0

                    print(
                        f"\n[STEP {step}: {spec.name}] uv=({u:.0f},{v:.0f}) -> raw=({raw_x:.1f},{raw_y:.1f}) "
                        f"-> corr=({wx:.1f},{wy:.1f}) mm, yaw={jaw_yaw_deg:.1f}° -> drop={spec.drop_xy_mm}"
                    )
                    cv2.circle(img, (int(u), int(v)), 10, (0, 255, 0), 3)
                    cv2.putText(
                        img, f"S{step}", (int(u) + 12, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
                    )

                    if dry_run or driver is None:
                        continue

                    is_last = idx == len(steps_to_run) - 1
                    res = await stream_pick_and_place(
                        driver,
                        spec,
                        (wx, wy),
                        jaw_yaw_deg,
                        start_joints=cur_ref,
                        return_joints=overview_joints if is_last else None,
                        debug_snap_prefix=f"s{step}_{ts}" if debug_snap else None,
                    )
                    cur_ref = list((await arm.state()).measured_joints)
                    results.append({"step": step, "name": spec.name, **res})
                    print(
                        f"  -> motion={res['motion_s']}s | grasped={res['grasped']} "
                        f"(open={res['close_opening']}, {res['close_outcome']}) | d={res['deltas_rad']} | {res['timings']}"
                    )
            finally:
                if driver is not None:
                    await driver.stop()

            cv2.imwrite(str(LOG_DIR / f"ov_annotated_{ts}.jpg"), img)
            if not dry_run:
                await asyncio.sleep(0.25)
                (LOG_DIR / f"ov_after_{ts}.jpg").write_bytes(grab_usb_jpeg())

            total_wall = time.monotonic() - t_all
            n_done = len(results)
            print("\n" + "=" * 60)
            print(
                f"SUMMARY: {n_done} part(s) | VLM={vlm_s:.2f}s | Total wall={total_wall:.2f}s"
                + (f" ({total_wall/n_done:.2f} s/part)" if n_done else "")
            )
            print(f"Saved: ov_annotated_{ts}.jpg, ov_after_{ts}.jpg")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="1")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--tier", default="ultrafast")
    ap.add_argument("--speed", type=float, default=2.5)
    ap.add_argument("--resize", type=int, default=640)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--debug-snap", action="store_true")
    args = ap.parse_args()
    steps = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    tier = None if args.tier.lower() == "none" else args.tier
    asyncio.run(
        run_assembler(
            steps,
            model=args.model,
            service_tier=tier,
            speed_fast=args.speed,
            resize_width=args.resize,
            dry_run=args.dry_run,
            debug_snap=args.debug_snap,
        )
    )


if __name__ == "__main__":
    main()
