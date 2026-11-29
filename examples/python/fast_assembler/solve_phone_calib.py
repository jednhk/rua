"""Detect closed fingertip pixels in phone_scene_cam calibration frames & solve 3x4 projection matrix P."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

D = Path(
    "/Users/jedng/.gemini/antigravity-cli/brain/0ea195d4-54c8-49ee-8841-d515383c66d5/scratch/phone_calib"
)
OUT_CALIB = Path(__file__).resolve().parent / "phone_calib_3d.json"


def solve_dlt_projection(world_xyz_mm: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Solve 3x4 projection matrix P (normalized DLT) mapping [X,Y,Z,1] (mm) -> [u,v,1] (px)."""
    N = len(world_xyz_mm)
    # Normalize 3D and 2D coordinates for numerical conditioning
    w_mean = world_xyz_mm.mean(axis=0)
    w_scale = np.sqrt(np.mean(np.sum((world_xyz_mm - w_mean) ** 2, axis=1))) / np.sqrt(3.0)
    T_w = np.eye(4)
    T_w[:3, :3] = np.eye(3) / w_scale
    T_w[:3, 3] = -w_mean / w_scale

    u_mean = uv.mean(axis=0)
    u_scale = np.sqrt(np.mean(np.sum((uv - u_mean) ** 2, axis=1))) / np.sqrt(2.0)
    T_u = np.eye(3)
    T_u[0, 0] = 1.0 / u_scale
    T_u[1, 1] = 1.0 / u_scale
    T_u[0, 2] = -u_mean[0] / u_scale
    T_u[1, 2] = -u_mean[1] / u_scale

    wn = (world_xyz_mm - w_mean) / w_scale
    un = (uv - u_mean) / u_scale

    A = np.zeros((2 * N, 12), dtype=np.float64)
    for i in range(N):
        X, Y, Z = wn[i]
        u, v = un[i]
        A[2 * i] = [X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u]
        A[2 * i + 1] = [0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v]

    _, _, Vt = np.linalg.svd(A)
    Pn = Vt[-1].reshape(3, 4)
    P = np.linalg.inv(T_u) @ Pn @ T_w
    return P / P[2, 3]


def project_3d(P: np.ndarray, xyz_mm: np.ndarray) -> np.ndarray:
    p = P @ np.append(xyz_mm, 1.0)
    return p[:2] / p[2]


def unproject_uv_at_z(P: np.ndarray, u: float, v: float, z_mm: float) -> tuple[float, float]:
    """Exact ray-plane intersection: given pixel (u,v) and known height z_mm, solve for (X_mm, Y_mm)."""
    # (P[0,0]-u*P[2,0])*X + (P[0,1]-u*P[2,1])*Y = -(P[0,2]-u*P[2,2])*z - (P[0,3]-u*P[2,3])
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


def detect_tips(meta: dict) -> dict[str, tuple[float, float]]:
    bg = cv2.imread(str(D / "bg.jpg"))
    crops = []
    tips: dict[str, tuple[float, float]] = {}

    for name, info in meta.items():
        img = cv2.imread(str(D / f"{name}.jpg"))
        diff = np.max(np.abs(img.astype(np.int16) - bg.astype(np.int16)), axis=2)
        mask = (diff > 35).astype(np.uint8)
        mask[560:, 880:] = 0

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        tip_mask = (
            (mask > 0)
            & (hsv[:, :, 2] > 160)
            & (hsv[:, :, 1] > 8)
            & (hsv[:, :, 1] < 105)
            & (hsv[:, :, 0] >= 8)
            & (hsv[:, :, 0] <= 48)
        )
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(
            tip_mask.astype(np.uint8)
        )
        best = None
        best_area = 0
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            if area > best_area and 400 < cx < 1100 and 180 < cy < 680:
                best_area = area
                best = (i, cx, cy)
        if best is not None:
            comp_id, cx, cy = best
            cy_pts, cx_pts = np.where(labels == comp_id)
            d2 = (cx_pts - 820.0) ** 2 + (cy_pts - 760.0) ** 2
            top_idx = np.argsort(d2)[-12:]
            tu, tv = float(np.mean(cx_pts[top_idx])), float(np.mean(cy_pts[top_idx]))
            tips[name] = (tu, tv)
            pos = info["position_mm"]
            print(f"{name:8s}: area={best_area:4d} tip=({tu:6.1f}, {tv:5.1f}) pos_mm={pos}")
            x0, y0 = max(0, int(tu) - 130), max(0, int(tv) - 130)
            crop = img[y0 : y0 + 260, x0 : x0 + 260].copy()
            cv2.circle(crop, (int(tu - x0), int(tv - y0)), 6, (0, 0, 255), 2)
            cv2.putText(
                crop,
                f"{name} ({int(tu)},{int(tv)})",
                (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )
            crops.append(crop)
        else:
            print(f"{name:8s}: NOT FOUND")
            crops.append(np.zeros((260, 260, 3), dtype=np.uint8))

    while len(crops) < 8:
        crops.append(np.zeros((260, 260, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(crops[:4]), np.hstack(crops[4:8])])
    cv2.imwrite(str(D / "tip_crops.jpg"), grid)
    print("Saved tip_crops.jpg")
    return tips


def main() -> None:
    meta = json.loads((D / "meta_v2.json").read_text())
    tips = detect_tips(meta)
    names = [n for n in meta if n in tips]
    xyz = np.array([meta[n]["position_mm"] for n in names], dtype=np.float64)
    uv = np.array([tips[n] for n in names], dtype=np.float64)

    P = solve_dlt_projection(xyz, uv)
    print("\n=== 3D Projection Fit (all 7 points) ===")
    for n, w3, u2 in zip(names, xyz, uv):
        pred_uv = project_3d(P, w3)
        px_err = float(np.linalg.norm(pred_uv - u2))
        pred_xy = unproject_uv_at_z(P, u2[0], u2[1], w3[2])
        mm_err = float(np.linalg.norm(np.array(pred_xy) - w3[:2]))
        print(f"  {n:8s}: px_err={px_err:4.1f} px | xy_err={mm_err:4.1f} mm")

    print("\n=== Leave-One-Out 3D CV ===")
    loo_mm = []
    for i in range(len(names)):
        idx = [j for j in range(len(names)) if j != i]
        Pi = solve_dlt_projection(xyz[idx], uv[idx])
        pred_xy = unproject_uv_at_z(Pi, uv[i, 0], uv[i, 1], xyz[i, 2])
        err = float(np.linalg.norm(np.array(pred_xy) - xyz[i, :2]))
        loo_mm.append(err)
        print(f"  LOO {names[i]:8s}: true=({xyz[i,0]:5.1f},{xyz[i,1]:6.1f}) pred=({pred_xy[0]:5.1f},{pred_xy[1]:6.1f}) err={err:4.1f} mm")
    print(f"  Median LOO 3D error = {np.median(loo_mm):.1f} mm")

    OUT_CALIB.write_text(
        json.dumps(
            {
                "camera": "phone_scene_cam",
                "park_joints": [1.05, -1.25, 0.95, 0.70, 1.50],
                "P_3x4_mm": P.tolist(),
                "points": [
                    {"name": n, "xyz_mm": xyz[i].tolist(), "uv": uv[i].tolist()}
                    for i, n in enumerate(names)
                ],
            },
            indent=2,
        )
    )
    print(f"\nSaved {OUT_CALIB}")


if __name__ == "__main__":
    main()
