"""Multi-view hand-eye + intrinsics self-calibration from posed wrist-camera views."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def quat_xyzw_to_rot(q: list[float] | tuple[float, ...]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def world_from_tool(pos_m: list[float], quat_xyzw: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rot(quat_xyzw)
    T[:3, 3] = pos_m
    return T


def euler_xyz_to_rot(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


@dataclass(frozen=True)
class SimpleWristCalib:
    fx: float
    fy: float
    cx: float
    cy: float
    tool_from_camera: np.ndarray  # 4x4

    def pixel_to_world_at_z(
        self,
        tool_pos_m: list[float],
        tool_quat_xyzw: list[float],
        u: float,
        v: float,
        z_world_m: float,
    ) -> np.ndarray:
        """Intersect pixel ray with horizontal plane Z = z_world_m."""
        T_wc = world_from_tool(tool_pos_m, tool_quat_xyzw) @ self.tool_from_camera
        d_cam = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        d_cam = d_cam / np.linalg.norm(d_cam)
        origin = T_wc[:3, 3]
        d_world = T_wc[:3, :3] @ d_cam
        t = (z_world_m - origin[2]) / d_world[2]
        return origin + t * d_world

    def world_to_pixel(
        self,
        tool_pos_m: list[float],
        tool_quat_xyzw: list[float],
        p_world_m: np.ndarray,
    ) -> np.ndarray:
        T_wc = world_from_tool(tool_pos_m, tool_quat_xyzw) @ self.tool_from_camera
        R = T_wc[:3, :3]
        t = T_wc[:3, 3]
        p_cam = R.T @ (p_world_m - t)
        return np.array(
            [
                self.fx * p_cam[0] / p_cam[2] + self.cx,
                self.fy * p_cam[1] / p_cam[2] + self.cy,
            ]
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "fx": self.fx,
                    "fy": self.fy,
                    "cx": self.cx,
                    "cy": self.cy,
                    "tool_from_camera": self.tool_from_camera.tolist(),
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: Path) -> "SimpleWristCalib":
        d = json.loads(path.read_text())
        return cls(
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            tool_from_camera=np.array(d["tool_from_camera"], dtype=np.float64),
        )


def build_feature_tracks(
    imgs: dict[str, np.ndarray], names: list[str]
) -> list[dict[str, tuple[float, float]]]:
    """Build multi-view 2D feature tracks across posed views, excluding gripper jaws."""
    sift = cv2.SIFT_create(nfeatures=5000)
    kps: dict[str, list[cv2.KeyPoint]] = {}
    dess: dict[str, np.ndarray] = {}
    for k in names:
        img = imgs[k]
        h, w = img.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)
        # Mask out the gripper fingers at the bottom center/right (fixed in camera frame!)
        mask[int(h * 0.62) :, int(w * 0.38) : int(w * 0.85)] = 0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, mask)
        kps[k] = kp
        dess[k] = des

    bf = cv2.BFMatcher()
    # Match every view to g_center AND adjacent views
    pairs = [
        ("g_center", "g_dx"),
        ("g_center", "g_dy"),
        ("g_center", "g_dz"),
        ("g_center", "g_low"),
        ("g_center", "g_yaw30"),
        ("g_center", "g_yaw150"),
        ("g_center", "g_tilt"),
        ("g_tilt", "overview"),
        ("g_dx", "g_tilt"),
    ]
    # Union-find over (view_name, kp_idx)
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(x: tuple[str, int]) -> tuple[str, int]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: tuple[str, int], b: tuple[str, int]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in pairs:
        if a not in dess or b not in dess:
            continue
        raw = bf.knnMatch(dess[a], dess[b], k=2)
        good = [m for m, n in raw if m.distance < 0.72 * n.distance]
        if len(good) < 12:
            print(f"  pair {a}-{b}: only {len(good)} raw matches")
            continue
        pts_a = np.float32([kps[a][m.queryIdx].pt for m in good])
        pts_b = np.float32([kps[b][m.trainIdx].pt for m in good])
        _, inl = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 3.0, 0.99)
        if inl is None:
            continue
        in_mask = inl.ravel().astype(bool)
        print(f"  pair {a:8s} - {b:8s}: {in_mask.sum():3d}/{len(good):3d} F-inliers")
        for m, ok in zip(good, in_mask):
            if ok:
                union((a, m.queryIdx), (b, m.trainIdx))

    groups: dict[tuple[str, int], dict[str, tuple[float, float]]] = {}
    for node in list(parent.keys()):
        r = find(node)
        groups.setdefault(r, {})
    # Also include roots
    all_nodes = set(parent.keys()) | set(parent.values())
    for node in all_nodes:
        r = find(node)
        view, idx = node
        pt = kps[view][idx].pt
        # Avoid duplicate view in same track
        if view not in groups.setdefault(r, {}):
            groups[r][view] = (float(pt[0]), float(pt[1]))

    # Keep tracks visible in >= 3 views (much cleaner & overconstrained!)
    tracks = [g for g in groups.values() if len(g) >= 3]
    print(f"Built {len(tracks)} tracks seen in >=3 views (max len={max((len(t) for t in tracks), default=0)})")
    return tracks


def triangulate_point(
    T_wc_map: dict[str, np.ndarray],
    K: np.ndarray,
    obs: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Linear least-squares triangulation of a 3D world point from 2+ rays."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for view, (u, v) in obs.items():
        T = T_wc_map[view]
        d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        d_cam /= np.linalg.norm(d_cam)
        d = T[:3, :3] @ d_cam
        o = T[:3, 3]
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.lstsq(A, b, rcond=None)[0]


def unpack_params(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f, tx, ty, tz, rx, ry, rz = p
    cx, cy = 640.0, 360.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_tc = np.eye(4, dtype=np.float64)
    T_tc[:3, :3] = euler_xyz_to_rot(rx, ry, rz)
    T_tc[:3, 3] = [tx, ty, tz]
    return K, T_tc


def eval_residuals(
    p: np.ndarray,
    T_wt_map: dict[str, np.ndarray],
    tracks: list[dict[str, tuple[float, float]]],
    tip_uv: tuple[float, float],
    paper_corner_views: dict[str, tuple[float, float]],
    base_gt_obs: tuple[str, tuple[float, float], tuple[float, float, float]] | None = None,
) -> np.ndarray:
    K, T_tc = unpack_params(p)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    T_wc_map = {k: T_wt @ T_tc for k, T_wt in T_wt_map.items()}
    res = []

    # 1. Multi-view SIFT track reprojection errors (Huber-clipped at 12 px)
    for tr in tracks:
        X = triangulate_point(T_wc_map, K, tr)
        for view, (u, v) in tr.items():
            T = T_wc_map[view]
            pc = T[:3, :3].T @ (X - T[:3, 3])
            if pc[2] < 0.02:
                res.extend([30.0, 30.0])
                continue
            eu = fx * pc[0] / pc[2] + cx - u
            ev = fy * pc[1] / pc[2] + cy - v
            # Soft Huber clipping to ignore any remaining SIFT outlier
            norm = math.hypot(eu, ev)
            if norm > 8.0:
                scale = math.sqrt(8.0 / norm)
                eu *= scale
                ev *= scale
            res.extend([eu, ev])

    # 2. White paper TL corner must lie on Z = 0 plane AND agree across all views (weighted x3)
    if len(paper_corner_views) >= 2:
        pts_z0 = []
        for view, (u, v) in paper_corner_views.items():
            T = T_wc_map[view]
            d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
            d_w = T[:3, :3] @ d_cam
            t_hit = (0.0 - T[2, 3]) / d_w[2]
            pts_z0.append(T[:3, 3] + t_hit * d_w)
        X_paper = np.mean(pts_z0, axis=0)
        X_paper[2] = 0.0
        for view, (u, v) in paper_corner_views.items():
            T = T_wc_map[view]
            pc = T[:3, :3].T @ (X_paper - T[:3, 3])
            eu = (fx * pc[0] / pc[2] + cx - u) * 3.0
            ev = (fy * pc[1] / pc[2] + cy - v) * 3.0
            res.extend([eu, ev])

    # 3. Tool origin [0, 0, 0] in tool frame projects to closed fingertip pixel tip_uv (weighted x4)
    p_tip_cam = T_tc[:3, :3].T @ (-T_tc[:3, 3])
    if p_tip_cam[2] > 0.02:
        eu = (fx * p_tip_cam[0] / p_tip_cam[2] + cx - tip_uv[0]) * 4.0
        ev = (fy * p_tip_cam[1] / p_tip_cam[2] + cy - tip_uv[1]) * 4.0
        res.extend([eu, ev])
    else:
        res.extend([200.0, 200.0])

    return np.array(res, dtype=np.float64)


def lm_optimize(
    p0: np.ndarray,
    fn,
    max_iter: int = 80,
) -> np.ndarray:
    p = p0.copy()
    r = fn(p)
    cost = 0.5 * float(np.dot(r, r))
    lam = 1e-2
    eps = np.array([1.0, 1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3])
    for it in range(max_iter):
        J = np.zeros((len(r), len(p)), dtype=np.float64)
        for j in range(len(p)):
            dp = np.zeros_like(p)
            dp[j] = eps[j]
            J[:, j] = (fn(p + dp) - r) / eps[j]
        JTJ = J.T @ J
        JTr = J.T @ r
        diag = np.maximum(np.diag(JTJ), 1e-6)
        step = -np.linalg.solve(JTJ + lam * np.diag(diag), JTr)
        p_new = p + step
        p_new[0] = np.clip(p_new[0], 500.0, 1500.0)
        p_new[1] = np.clip(p_new[1], -0.08, 0.08)
        p_new[2] = np.clip(p_new[2], -0.10, 0.10)
        p_new[3] = np.clip(p_new[3], -0.18, -0.04)
        r_new = fn(p_new)
        cost_new = 0.5 * float(np.dot(r_new, r_new))
        if cost_new < cost:
            rel = (cost - cost_new) / max(cost, 1e-9)
            p, r, cost = p_new, r_new, cost_new
            lam = max(lam * 0.5, 1e-6)
            if rel < 1e-6:
                break
        else:
            lam = min(lam * 4.0, 1e6)
    return p


def detect_white_paper_tl_corner(img_bgr: np.ndarray) -> tuple[float, float] | None:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray > 230).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 5000:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        if M["m10"] / M["m00"] > img_bgr.shape[1] * 0.45 and (best is None or area > best[0]):
            best = (area, c)
    if best is None:
        return None
    pts = best[1].reshape(-1, 2).astype(np.float64)
    h, w = img_bgr.shape[:2]
    interior = pts[(pts[:, 0] > 10) & (pts[:, 0] < w - 10) & (pts[:, 1] > 10) & (pts[:, 1] < h - 10)]
    if len(interior) == 0:
        return None
    idx = np.argmin(interior[:, 0] + interior[:, 1])
    return float(interior[idx, 0]), float(interior[idx, 1])


def main() -> None:
    calib_dir = Path(
        "/Users/jedng/.gemini/antigravity-cli/brain/0ea195d4-54c8-49ee-8841-d515383c66d5/scratch/calib"
    )
    meta = json.loads((calib_dir / "meta.json").read_text())
    names = list(meta.keys())
    imgs = {k: cv2.imread(str(calib_dir / f"{k}.jpg")) for k in names}
    T_wt_map = {k: world_from_tool(meta[k]["position"], meta[k]["quaternion"]) for k in names}

    tracks = build_feature_tracks(imgs, names)
    paper_views = {}
    for k in ["g_center", "g_dy", "g_dz", "g_low"]:
        if k in imgs:
            c = detect_white_paper_tl_corner(imgs[k])
            if c is not None and 50 < c[1] < 670 and 50 < c[0] < 1230:
                paper_views[k] = c
    print("Paper corner views (strictly interior):", paper_views)

    tip_uv = (678.0, 530.0)
    best_p = None
    best_cost = float("inf")
    for rx_init in [-0.25, -0.10, 0.0, +0.10, +0.25]:
        p0 = np.array([920.0, 0.0, -0.040, -0.100, rx_init, 0.0, 0.0])
        p_opt = lm_optimize(
            p0,
            lambda p: eval_residuals(p, T_wt_map, tracks, tip_uv, paper_views),
            max_iter=80,
        )
        r = eval_residuals(p_opt, T_wt_map, tracks, tip_uv, paper_views)
        c = float(np.sqrt(np.mean(r**2)))
        print(f"Init rx={rx_init:+.2f} -> rms={c:.2f} px | f={p_opt[0]:.1f} t_mm={[round(v*1000,1) for v in p_opt[1:4]]} rot_deg={[round(math.degrees(v),1) for v in p_opt[4:7]]}")
        if c < best_cost:
            best_cost = c
            best_p = p_opt

    # Prune outlier tracks (> 10 px error) and refine!
    K, T_tc = unpack_params(best_p)
    T_wc_map = {k: T_wt @ T_tc for k, T_wt in T_wt_map.items()}
    clean_tracks = []
    for tr in tracks:
        X = triangulate_point(T_wc_map, K, tr)
        errs = []
        for view, (u, v) in tr.items():
            T = T_wc_map[view]
            pc = T[:3, :3].T @ (X - T[:3, 3])
            eu = K[0, 0] * pc[0] / pc[2] + K[0, 2] - u
            ev = K[1, 1] * pc[1] / pc[2] + K[1, 2] - v
            errs.append(math.hypot(eu, ev))
        if max(errs) < 10.0 and X[2] > -0.03 and X[2] < 0.12:
            clean_tracks.append(tr)
    print(f"\nRefining with {len(clean_tracks)}/{len(tracks)} clean tracks (<10 px, z in [-30, 120] mm)...")
    p_final = lm_optimize(
        best_p,
        lambda p: eval_residuals(p, T_wt_map, clean_tracks, tip_uv, paper_views),
        max_iter=100,
    )
    K, T_tc = unpack_params(p_final)
    calib = SimpleWristCalib(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        tool_from_camera=T_tc,
    )
    out_path = Path("examples/python/fast_assembler/wrist_calib.json")
    calib.save(out_path)
    print(f"SAVED {out_path}:")
    print(f"  f={calib.fx:.1f} px, cx={calib.cx:.1f}, cy={calib.cy:.1f}")
    print(f"  t_tool_from_cam (mm) = {[round(v*1000, 1) for v in T_tc[:3, 3]]}")
    print(f"  rot_deg = {[round(math.degrees(v), 2) for v in p_final[4:7]]}")

    # Validate reprojection error on clean tracks
    T_wc_map = {k: T_wt @ T_tc for k, T_wt in T_wt_map.items()}
    all_errs = []
    for tr in clean_tracks:
        X = triangulate_point(T_wc_map, K, tr)
        for view, (u, v) in tr.items():
            pred = calib.world_to_pixel(meta[view]["position"], meta[view]["quaternion"], X)
            all_errs.append(math.hypot(pred[0] - u, pred[1] - v))
    print(f"  Clean track reprojection error: median={np.median(all_errs):.2f} px, mean={np.mean(all_errs):.2f} px")

    # Validate white paper TL corner world agreement across ALL views!
    print("\nValidation — White Paper TL corner (z=0):")
    pts = []
    for k, (u, v) in paper_views.items():
        pw = calib.pixel_to_world_at_z(meta[k]["position"], meta[k]["quaternion"], u, v, 0.0)
        pts.append(pw[:2] * 1000.0)
        print(f"  {k:10s}: ({pw[0]*1000:6.1f}, {pw[1]*1000:6.1f}) mm")
    pts = np.array(pts)
    print(f"  Spread std: ({pts[:,0].std():.1f}, {pts[:,1].std():.1f}) mm")

    # Validate overview.jpg projections of key parts (from overview_grid.jpg!)
    print("\nValidation — overview.jpg part projections:")
    checks = [
        ("Base tower neck (z=35mm)", 125, 255, 0.035),
        ("Base tower top (z=65mm)", 88, 345, 0.065),
        ("Motor 1 L1 horn (z=35mm)", 658, 435, 0.035),
        ("Base Motor Holder (z=25mm)", 760, 270, 0.025),
        ("Shoulder Part (z=30mm)", 900, 150, 0.030),
        ("Shoulder Motor Holder (z=25mm)", 495, 240, 0.025),
        ("Motor 2 L2 horn (z=35mm)", 272, 385, 0.035),
        ("White paper center (z=0mm)", 1100, 200, 0.0),
    ]
    for label, u, v, z in checks:
        pw = calib.pixel_to_world_at_z(meta["overview"]["position"], meta["overview"]["quaternion"], u, v, z)
        print(f"  {label:32s} ({u:4d},{v:3d}) -> X={pw[0]*1000:6.1f}, Y={pw[1]*1000:6.1f}, Z={z*1000:4.0f} mm")


if __name__ == "__main__":
    main()
