"""Fast 1-shot VLM localization of all SO-101 parts from the fixed overview frame."""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

REF_SHEET_PATH = Path(
    "/Users/jedng/.gemini/antigravity/brain/55fe634e-d7f9-4a7c-88d6-7c64279a6487/so101_ref_sheet_joint1_2.jpg"
)
HOMOGRAPHY_PATH = Path(__file__).resolve().parent / "overview_homography.json"

PROMPT = """You are a precision robotics vision system.
Image 1 is the SO-101 6-step Visual Reference Sheet (Steps 1-6):
  1: Base (large grey V-wings with diamond grid + center tower)
  2: Motor 1 (black STS3215 servo sitting next to the white/black box labeled "L1")
  3: Base Motor Holder (grey smooth collar with 2 side cable clips — NO diamond holes on its side walls)
  4: Shoulder Part (grey C-bracket with two round horn mounts)
  5: Shoulder Motor Holder (grey boxy sleeve WITH rows of small diamond/square holes on its walls)
  6: Motor 2 (black STS3215 servo sitting next to the box labeled "L2")

Image 2 is a 1280x720 overhead wrist-camera photo of the desk. The bright white sheet of paper on the right is the DROP ZONE.

Locate EVERY loose SO-101 part still on the wooden desk (NOT yet placed on the white paper).
Return ONLY valid JSON (no markdown fences) with this exact structure:
{
  "on_paper_steps": [list of step integers already on the white paper],
  "parts": [
    {
      "step": 1,
      "name": "Base",
      "grasp_yx_1000": [y, x],
      "box_2d": [ymin, xmin, ymax, xmax],
      "narrow_grasp_angle_deg": 0
    }
  ]
}
Coordinates are normalized 0..1000 where [0,0] is top-left and [1000,1000] is bottom-right.
CRITICAL RULES:
- Only list a step in `on_paper_steps` if its ENTIRE body is clearly sitting INSIDE the bright white paper sheet on the right (NOT merely sitting next to or touching the left edge of the paper!).
- Step 1 (Base): point to the center of the base tower where it meets the V-wings (NOT the very top tip).
- Step 2 (Motor 1) & Step 6 (Motor 2): point to the center of the black servo body itself (NOT the cardboard box!).
- Step 3 (Base Motor Holder) & Step 5 (Shoulder Motor Holder): point to the center of ONE thick flat wall edge (or center of the part if small) suitable for pinching.
- Step 4 (Shoulder Part): point to the center of the sturdy central bridge between the two horn mounts.
- narrow_grasp_angle_deg: angle in image degrees [0..180) of the JAW CLOSING LINE across the narrowest flat opposite walls (0 = jaws close left-right across a vertical wall; 90 = jaws close top-bottom across a horizontal wall)."""


def load_homography(path: Path = HOMOGRAPHY_PATH) -> tuple[list[float], np.ndarray]:
    d = json.loads(path.read_text())
    return d["overview_joints"], np.array(d["H_world_mm_from_uv"], dtype=np.float64)


def uv_to_world_mm(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    pt = cv2.perspectiveTransform(
        np.array([[[float(u), float(v)]]], dtype=np.float64), H
    )[0, 0]
    return float(pt[0]), float(pt[1])


def _resize_jpeg(jpeg_bytes: bytes, max_width: int = 800, quality: int = 82) -> bytes:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def detect_parts_openai(
    overview_jpeg: bytes,
    model: str = "gpt-6.2-astra",
    reasoning_effort: str | None = "none",
    service_tier: str | None = None,
    ref_sheet_bytes: bytes | None = None,
    resize_width: int = 800,
) -> tuple[dict, float]:
    load_dotenv()
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    ref_bytes = ref_sheet_bytes if ref_sheet_bytes is not None else REF_SHEET_PATH.read_bytes()
    ov_small = _resize_jpeg(overview_jpeg, max_width=resize_width)
    ref_small = _resize_jpeg(ref_bytes, max_width=900)

    ref_b64 = base64.b64encode(ref_small).decode("ascii")
    ov_b64 = base64.b64encode(ov_small).decode("ascii")

    kwargs: dict = {
        "model": model,
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{ref_b64}", "detail": "high"},
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{ov_b64}", "detail": "high"},
                    {"type": "input_text", "text": PROMPT},
                ],
            }
        ],
        "text": {"format": {"type": "json_object"}},
    }
    if reasoning_effort is not None:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    if service_tier is not None:
        kwargs["service_tier"] = service_tier

    t0 = time.monotonic()
    resp = client.responses.create(**kwargs)
    dt = time.monotonic() - t0
    text = (resp.output_text or "").strip()
    return json.loads(text), dt


def main() -> None:
    ov_path = Path(
        "/Users/jedng/.gemini/antigravity-cli/brain/0ea195d4-54c8-49ee-8841-d515383c66d5/scratch/calib/overview.jpg"
    )
    ov_bytes = ov_path.read_bytes()
    img = cv2.imread(str(ov_path))
    h, w = img.shape[:2]
    _, H = load_homography()

    configs = [
        ("gpt-6-luna", "low", None),
        ("gpt-6-luna", "minimal", None),
        ("gpt-6.2-astra", "low", "priority"),
        ("gpt-6.2-astra", "none", "priority"),
        ("gpt-6.2-sol", "low", "priority"),
    ]
    for model, eff, tier in configs:
        tag = f"{model}_{eff}_{tier or 'std'}"
        try:
            data, dt = detect_parts_openai(
                ov_bytes, model=model, reasoning_effort=eff, service_tier=tier
            )
            print(f"\n=== {tag} ({dt:.2f} s) ===")
            print("  on_paper_steps:", data.get("on_paper_steps"))
            vis = img.copy()
            for p in sorted(data.get("parts", []), key=lambda x: x["step"]):
                gy, gx = p["grasp_yx_1000"]
                u, v = gx * w / 1000.0, gy * h / 1000.0
                wx, wy = uv_to_world_mm(H, u, v)
                print(
                    f"  Step {p['step']} ({p['name']:22s}): uv=({u:6.1f},{v:5.1f}) -> world=({wx:5.1f}, {wy:6.1f}) mm | ang={p.get('narrow_grasp_angle_deg')}°"
                )
                cv2.circle(vis, (int(u), int(v)), 10, (0, 255, 0), 3)
                cv2.putText(
                    vis,
                    f"S{p['step']}",
                    (int(u) + 12, int(v)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            cv2.imwrite(str(ov_path.parent / f"vlm_{tag}.jpg"), vis)
        except Exception as exc:
            print(f"\n=== {tag} FAILED: {str(exc)[:180]} ===")


if __name__ == "__main__":
    main()
