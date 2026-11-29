# Point & Pick — Comprehensive Handoff & Teammate Agent Integration Guide (2026-11-29)

For the next engineer or coding agent continuing from branch `nhien`. Read `CLAUDE.md` (Safety Rules R1–R7) and `CONTRIBUTING.md` first. Never commit `calibration/`, `models/`, `runs/`, `.env`, or local arm profiles.

---

## 1. What Was Accomplished on `nhien`

1. **Direct USB Wrist Capture + Native LiveKit Phone Scene (`gui_runtime.py`, `gui_server.py`, `gui_static/index.html`, `sop/start_station.sh`)**
   - `resolve_media_endpoint()` connects `StationClient` directly to `hebbian-rua-media` (`http://127.0.0.1:8781`), serving `local:wrist` straight from V4L2 capture memory (`1280x720`, ~40 ms frame age, zero JPEG re-encoding when unannotated).
   - Starts `sop/start_station.sh --phone` automatically when LiveKit credentials exist, creates a 1-hour `phone_scene` invite (`POST /api/phone-invite`) with QR modal, and hot-attaches `phone_scene` as soon as the phone joins.
   - `_open_lease_or_camera_only()` passes `take=True` to reclaim stale leases and keeps USB + LiveKit feeds live even if motor preflight returns HTTP 409 (`Retry Arm Lease` button).

2. **Merged `origin/mintie/point-and-pick-demo` & Unified Interactive Skills (`point_and_pick/skills/demo_actions.py`)**
   - `WaveHi` (`wave_hi`): station-checked watch pose + 25 Hz `CameraAimer` / `JointStream` tracking a waving hand with `shoulder_pan` + `wrist_flex` only (Rule R6); returns to observe 2 s after hand leaves.
   - `PointAtItem` (`point_at_item`): reuses cached sightings (0 vision calls when fresh), hovers closed fingertips ~3 cm above target, pauses, returns to observe.
   - `GiveToHand` (`give_to_hand`): runs `auto_pick`, checks `probably_holding`, waits at observe for an open palm, and executes speed-capped `PlaceOnHand` (`0.25 rad/s`).
   - `NO_FALLBACK_SKILLS` (`agent_loop.py`): prevents `give_to_hand`, `place_on_hand`, `take_from_hand`, and `wave_hi` from ever entering raw SDK fallback.
   - `FINGER_REGION_1280 = (630, 460, 990, 720)` (`object_finder.py`): rejects `find_named` boxes overlapping `> 65%` of the wrist camera's soft gripper jaw.
   - `skin_palm_px()` (`demo_actions.py` + `handover.py`): YCrCb top-down palm fallback when MediaPipe misses an upturned palm straight from above.
   - `run_idle_breath()`: 25 Hz `±5 mm` Z cosine idle breathing with instant 0-latency cancellation, plus GUI toggles for **Wave Hi**, **Gestures**, **Breath**, and **Voice** (Web Speech API).
   - Fixed hardcoded Mac URDF path in `fit_joint_offsets.py` to fall back to `robots/so101/robot-soft-gripper-camera.urdf`.

3. **2D Index-Finger Pointing Ray -> Scene Agent Pipeline (`pointing.py`, `pointing_lock.py`, `gesture_watch.py`, `skills/handover.py`, `gui_runtime.py`)**
   - Works even on an **uncalibrated / handheld** `phone_scene` (`phone_search_locked: true`):
     - `pointing_ray_2d()` & `draw_index_ray()` fit a 2D line through index-finger landmarks `5 -> 6 -> 7 -> 8` and render a live ray from the fingertip across the scene feed (keeping `_scene_latest_bgr` raw so MediaPipe is never polluted).
     - `SteadyPixelRayLock` locks after `1.5 s` steady hold in 2D pixel space and stores `GestureEvent.annotated_jpeg`.
     - `_scene_first()` feeds `ev.annotated_jpeg` (`images["scene"]`) to `scene_agent`, which runs `SceneObserveFirst` (supports uncalibrated mode without stale 3D poses) -> `PromptWrist` naming the object hit by the ray -> `wrist_agent` acquires and grasps it with the calibrated USB wrist camera.

---

## 2. Current Git & Hardware Checklist

- **Uncommitted changes**: Commit or stash current working-tree changes (`git status -s`) before merging another branch.
- **Run tests & checks** (all 60 tests passing):
  ```bash
  PYTHONPATH=examples/applications/point-and-pick uv run --project examples/python --with pytest \
    pytest examples/applications/point-and-pick/tests/ -q
  ```
- **Hardware (`5B7B008348`)**:
  - Verify USB devices are present (`ls /dev/serial/by-id /dev/v4l/by-id`).
  - Start the physical arm from an **open pose** (never folded rest pose).
  - If station preflight reports `Motor homing_offset differs from the calibration file`, run `so101 setup` with torque off and arm supported.

---

## 3. Integrating With Teammate's Agent

### Path A: Merging `origin/shawn/dev/peer_communication` (`b289421`)
Shawn's branch adds multi-robot GUI peer coordination:
- **New modules (no conflicts)**: `point_and_pick/peer_link.py` (`PeerRegistry`), `point_and_pick/peer_setup.py` (Tailscale/LAN discovery & pairing URLs), `point_and_pick/skills/peer.py` (`peer_inspect`, `peer_command`), `sim/start_two_sims.sh`, `tests/test_peer_coordination.py`.
- **Clean additions**: `SkillRouter.without("peer_command")` in `skills/router.py` (prevents recursive peer delegation) and per-robot `shared_context_<mode>_<robot>.json` in `shared_context.py`.
- **4 files to reconcile carefully during `git merge origin/shawn/dev/peer_communication`**:
  1. `gui.py`: keep `--phone` alongside `--robot-name`, `--peer`, `--peer-token`, `--allow-remote-ui`.
  2. `point_and_pick/gui_server.py`: keep `POST /api/phone-invite` + `X-Frame-Seq` `204` camera polling alongside `/api/setup`, `/api/peers*`, and token-checked `/api/peer/*`.
  3. `point_and_pick/gui_runtime.py`: keep direct `:8781` USB media resolution, LiveKit invite/hot-attach, camera-only lease fallback, `WaveHi`/`PointAtItem`/`GiveToHand`, idle breath, and 2D pointing ray `_scene_first` alongside `PeerRegistry`, `PeerInspect`/`PeerCommand`, and `execute_peer_command`.
  4. `point_and_pick/gui_static/index.html`: keep `#phone-modal` + **Wave Hi / Gestures / Breath / Voice** controls alongside the **Setup / Pairing** tab, peer tiles, and **STOP ALL**.

### Path B: External Teammate Agent via HTTP (`http://<host>:8795`)
Run `uv run --project examples/python python examples/applications/point-and-pick/gui.py --host 0.0.0.0 --port 8795`:
- `GET /api/state` or `GET /api/poll?after=<log_id>` — live arm telemetry, `busy` state, `shared_items`, and agent replies.
- `POST /api/request` — `{"text": "<instruction>", "target": "wrist", "start_observe": true}`.
- `POST /api/action` — `{"action": "survey" | "wave_hi" | "observe" | "clear_halt" | "set_gesture_watch" | "set_idle_breath", ...}`.
- `POST /api/stop` — immediate lease-free emergency stop.
- `GET /api/camera/wrist.jpg` / `GET /api/camera/phone_scene.jpg` — latest camera frames (`?after=<seq>` supported).
