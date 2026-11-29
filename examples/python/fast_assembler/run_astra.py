"""Minimal runner that sends task_prompt.txt + Visual Reference Sheet to the live RUA Viewer API."""

from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT_PATH = HERE / "task_prompt.txt"
REF_SHEET_PATH = Path(
    "/Users/jedng/.gemini/antigravity/brain/55fe634e-d7f9-4a7c-88d6-7c64279a6487/so101_ref_sheet_joint1_2.jpg"
)
OUT_DIR = Path(
    "/Users/jedng/.gemini/antigravity-cli/brain/0ea195d4-54c8-49ee-8841-d515383c66d5/scratch"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=Path, default=PROMPT_PATH)
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--mode", default="ultrafast")
    ap.add_argument("--timeout", type=int, default=200)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    task = args.prompt.read_text(encoding="utf-8").strip()
    ref_b64 = base64.b64encode(REF_SHEET_PATH.read_bytes()).decode("ascii")

    payload = {
        "arm": "arm",
        "task": task,
        "cameras": ["phone_scene_cam", "usb"],
        "optionalCameras": [],
        "promptImages": [
            {"filename": REF_SHEET_PATH.name, "jpegBase64": ref_b64}
        ],
        "settings": {
            "provider": "openai",
            "model": args.model,
            "reasoningEffort": args.effort,
            "inferenceMode": args.mode,
        },
    }

    req = urllib.request.Request(
        "http://127.0.0.1:8793/api/runs",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req) as resp:
        run = json.loads(resp.read().decode())
    run_id = run["id"]
    print(f"Started run {run_id} ({args.model}, {args.effort}, {args.mode})")

    with urllib.request.urlopen(
        f"http://127.0.0.1:8793/api/runs/{run_id}/events",
        timeout=args.timeout + 20,
    ) as stream:
        for raw in stream:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data:
                continue
            ev = json.loads(data)
            dt = time.monotonic() - t0
            et = ev.get("type")
            if et == "output":
                print(f"[{dt:5.1f}s] {ev.get('line', '')[:200]}")
            elif et == "phase":
                ph = ev.get("phase", {})
                print(f"[{dt:5.1f}s] PHASE: {ph}")
                if ph.get("state") == "ended":
                    break
            if dt > args.timeout:
                print(f"TIMEOUT {args.timeout}s — stopping run")
                urllib.request.urlopen(
                    urllib.request.Request(
                        f"http://127.0.0.1:8793/api/runs/{run_id}/stop",
                        method="POST",
                    )
                )
                break

    final = json.loads(
        urllib.request.urlopen(
            f"http://127.0.0.1:8793/api/runs/{run_id}"
        ).read().decode()
    )
    print("FINAL USAGE:", json.dumps(final.get("usage")))
    print("FINAL PHASE:", json.dumps(final.get("phase")))
    out = OUT_DIR / f"{args.tag}_after.jpg"
    out.write_bytes(
        urllib.request.urlopen(
            "http://127.0.0.1:8792/cameras/phone_scene_cam"
        ).read()
    )
    print("Saved", out)


if __name__ == "__main__":
    main()
