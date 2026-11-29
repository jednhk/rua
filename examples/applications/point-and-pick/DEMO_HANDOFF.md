# Demo handoff (2026-11-29, Mac)

For the next agent continuing the hackathon demo on arm **5B7B008348** from the user's
**MacBook**. The older `HANDOFF.md` describes the Linux box and the agent-skills pipeline; this
file covers the fast pick work that replaced it for the demo. Read this first.

## The demo the user wants

Typed commands today (voice will be added later). `./demo.sh` runs it all:

1. **Say hi:** the user waves; the wrist camera follows the hand (base pan and wrist flex). This
   step ends 2 s after the hand leaves.
2. **Observe pose:** 15 cm up, camera tilted 30° forward. The arm "breathes" (±6 mm, 4.5 s
   period) while idle. Breathing must never add command latency.
3. **`which one is the <X>`:** PD lock-on over X, point ~2 cm above it, back to the observe pose.
4. **`give me the <X>`:** PD lock-on, grab (top pick if X is 5 cm tall or shorter, side pick if
   taller), back up, check X left the table, follow the user's palm, lower to ~7 cm above the
   table, drop it, back to the observe pose.

The user wants speed: "when I call out, it should be instantaneous". A background scene agent
(iPhone + wrist camera + `gpt-6-luna`) catalogues the objects (name, size, solid or hollow,
wrist-view appearance, table position) during "hi" and idling, so commands skip model calls.

## Status

| Part | State |
|---|---|
| Joint calibration | Redone 2026-11-29. Wrist-flex zero set back to the old -0.0126 rad (the new one was 26° off). Gripper points straight down. |
| Wrist camera calibration | `calibration/wrist_camera.json`: lens 0.28 px, board agreement 2.9 mm, 7.2 px end to end. Real table ≈ 11 mm below model z = 0. |
| Box top pick | Works: ~8 s from box still to lifted (close ~1.1 s). |
| 15 cm tracking, then pick (`fast_pick.py track`) | Picked twice. Note: a bug meant its streamed IK goals were never applied until late in the session (fixed now, not rerun). |
| PD lock-on at hover (streamed joints) | Works after fixes: tape locked in 3.2 s. |
| Tape (hollow) wall grip | **Not working.** The lock-on landed off and the jaws missed the wall. The user didn't say which way. |
| `demo.py` / `demo.sh` | **Never run end to end.** Pieces tested offline: command parsing, grip settings, scene prompt, phone invite and LiveKit viewer join. |
| Side pick for objects taller than 5 cm | Written, never run. |
| Drop onto the hand | Written, never run. |
| Breathing idle | Rewritten (smooth 25 Hz cosine between two IK poses); not run since the rewrite. |
| Hi phase hand follow | Written, never run. Steering uses an image Jacobian from URDF FK plus calibration. |

## Fresh checkout on the Mac: local files git doesn't carry

These are git-ignored, so copy or fetch them before running `demo.sh` or the GUI:

| What | Where | How |
|---|---|---|
| SO-101 model files (URDF + meshes) | `robots/so101/` (repo root) | Copy from the wheel's station copy, e.g. `cp -R ~/.config/rua/station-5B7B008348/robots/so101/. robots/so101/`. Checksums must match `robots/so101-assets.toml`. Without them the GUI fails with `FileNotFoundError ... robot-soft-gripper-camera.urdf`. |
| Wrist camera calibration | `calibration/wrist_camera.json` | **Committed** for arm 5B7B008348 (user decision, 2026-11-29); other arms need their own (`demo.sh` refuses to start without it). |
| Hand model | `models/hand_landmarker.task` | `demo.sh` downloads it if missing. |
| Overhead iPhone calibration | `calibration/phone_homography.json` | Type `calibrate` in the demo with the ChArUco board visible to both cameras. Redo it if the phone moves. |
| Saved phone link | `calibration/phone_invite.json` | Made on first run; valid 7 days (fixed LiveKit room `rua-demo-scene`). |

The GUI's **Real** button runs `sop/start_station.sh`; on macOS without a cargo build it starts
the published wheel's station with `~/.config/rua/so101-arm-configs` and the private profile copy.

## How to run

Before anything: arm on USB, wrist camera on USB, arm resting in an **open pose** (gripper on
the table ~20 cm out). **Never start from the folded rest pose**: the model sees it as
self-collision and the station can't plan out of it. If that happens, disable, have the user
unfold the arm by hand, then enable again.

```sh
cd examples/applications/point-and-pick   # from the repo root
./demo.sh        # station (local-only) + live window + demo.py; type commands in this terminal
```

The demo opens a QR code. The user scans it with the iPhone (on a stand across the table,
facing the robot at about table height) and taps Start streaming.

Running the station by hand (always these flags):

```sh
uvx --from hebbian-rua==0.1.11 rua serve \
  --profile-directory ~/.config/rua/station-5B7B008348/profiles \
  --so101-config-directory ~/.config/rua/so101-arm-configs \
  --so101-serial 5B7B008348 --local-only-no-remote-cameras
```

Running scripts: the repo's uv settings pin packages to before 0.1.11, so run from a temp folder:
`./fast_pick.sh <mode>` (it handles this) or
`cd $TMPDIR && PYTHONPATH=<this folder> uv run --no-project --with hebbian-rua==0.1.11 ...`.

## Files (all new, uncommitted, in this folder)

| File | What it is |
|---|---|
| `demo.py`, `demo.sh` | The full demo (see above). |
| `phone_feed.py` | iPhone over LiveKit, received directly. Makes the invite (`<page>#url=..&token=..`), shows the QR code, joins as a viewer, keeps the newest frame. |
| `fast_pick.py`, `fast_pick.sh` | Library and modes: `teach pick place rest follow follow-pd track grab task`. `demo.py` imports its helpers (`pd_lock`, `descend`, `close_on_object`, `match_template`, finger mask, `table_point`, `ik_pose`, `publish_view`, ...). |
| `live_view.py` | Window showing the annotated frames from `runs/fast_pick/live_view.jpg`. |
| `powered_capture.py` | Calibration views from powered poses (`--replay <session> --flex-shift <rad>` repeats earlier poses). |
| `fit_joint_offsets.py` | Fits joint-zero corrections plus the camera mount from a session (`--square-mm 34`). Also has the URDF FK `demo.py` uses. |
| `enable_probe.py` | Shows which joint moves during enable. |
| `fast_pick_teach.json`, `fast_pick_template.jpg` | Teach data: target pixel (box right edge 632, 329 at the 8 cm hover), pixels per metre, jaws-down quaternion (jaw yaw 90°). |
| `fast_pick_hover_*.png` | Saved hover-view appearances per object. |
| `models/hand_landmarker.task` | MediaPipe hand model (git-ignored). |

Outside the repo:
- `~/.config/rua/so101-arm-configs/arms/5B7B008348/setup.toml`: calibration (backups in `backups/`).
- `~/.config/rua/station-5B7B008348/`: a copy of the bundled profiles where **only**
  `enable_drift_limit_radians` = 0.08 (was 0.05). The wrist sags ~3.7° on enable because its P gain
  is 16, so enable always failed at 0.05.
- Keys: `rua-hackathon-main/.env`. Values are written `KEY= value` (with a space): trim them.
  `OPENAI_API_KEY`, `LIVEKIT_*`, `GEMINI_API_KEY` (set, not used yet).

## Key facts and gotchas (each cost a round trip)

- **Wrist camera fps:** in LiveKit mode the station also encodes and publishes the wrist feed, and
  on this Mac it dropped to **10 fps, ~550 ms old**. The user wants **at least 20 fps**. Hence a
  local-only station plus `phone_feed.py`. **Measure the local-only wrist fps first thing**
  (`fps.py`-style: count unique snapshots and `captured_at` age). If it's under 20 there, the
  problem is elsewhere (Mac capture settings).
- **Jaws:** this gripper is mirrored from stock: **the right jaw is fixed, the left one opens.** The
  teach data puts the tool point at the physical fixed jaw. Jaw yaw 90° = jaws close left-right;
  wrist roll stays near its rest angle.
- **Jaws-down reach is small:** z ≤ ~9 cm, x ≈ 16-24 cm, |y| ≲ 9 cm (the wrist-flex limit binds).
  Higher means tilting the gripper (15 cm tracking uses a 30° radial tilt; the 30 cm lift lets
  the solver tilt).
- **Gripper:** closes at ~0.37 of travel per second (10% torque cap), so **open only as wide as
  needed**. The box holds at ~0.35. After a stall the station ignores goals on the same side
  until `stop()`; `open_gripper()` handles that and confirms the opening.
- **IK results:** the error is `outcome.pose.position_error_meters` (**not** on the outcome); an
  exact answer has `within_tolerance=True`. Use `fp.ik_pose(preview, tolerance)`. Reading it wrong
  silently threw away every IK goal.
- **"Limited" moves:** the station often stops 1-3 mm short (`was_limited`). `fp.move` accepts
  ≤3 mm, `fp.descend` ≤5 mm.
- **The gripper finger is always in view** (bottom centre, ~x630-990, y460-720 at 1280x720).
  Every match and model box goes through the finger mask. The old `Tracker` class has none: don't use it.
- **PD lock-on:** use the finger-masked full-frame match, an **adaptive template** (re-crop
  when the match is above 0.75; the view changes as the object slides), outlier rejection (match
  below 0.5 or a jump over 80 px), and a divergence guard. Before these it chased the finger or
  tripped on one bad frame.
- **Killing a run leaves a lease** ("waiting for approval") for a few seconds. `fast_pick.py`
  retries 6 times, 2 s apart. Kill the python process with SIGINT (not the uv wrapper).
- **Station restart = arm returns to its enable pose, then torque off.** If the arm was enabled
  folded, that rehome can trip the table guard; the arm then just drops (it's resting).
- **Repo safety rules overridden by the user** (explicitly): contact speed 0.8 rad/s
  (`fp.CONTACT`, repo rule 0.5), and moving toward the hand for the handover.
  Still mention it when overriding.
- **Vision model:** `gpt-6-luna`, ~3.5-7 s per call, boxes `[ymin,xmin,ymax,xmax]` on 0-1000.
  Keep it out of every control loop.

## Open issues, in order

1. **Wrist fps ≥ 20:** run `./demo.sh` (local-only now) and measure before anything else.
2. **First end-to-end demo run:** expect to tune the hi-phase steering signs and gains, the
   breathing, side-pick lateral placement, and drop-on-hand palm detection (MediaPipe often
   misses hands from above; there's a skin-colour fallback).
3. **Tape wall grip offset:** save a frame at lock-on and at grasp height, measure where the wall
   is relative to the jaws, and check it before closing. Feature = the tape's left outer edge
   mapped to the taught right-edge pixel, no extra shift (user: "1 cm right of the left wall").
4. **Scene agent speed:** consider Gemini for detection (key is set; the user picked gpt-6-luna for
   now). Each scene call takes ~7 s.
5. **Speed:** descend and lift are the biggest remaining costs (~4 s).

## How the user works

Runs the arm hands-on, types short messages (often voice-typed: "Henry" = "hand me"), wants me
to run things and fix time or accuracy issues between runs without asking, and reports what they
see ("lower", "a bit right"). Ask only for physical facts I can't sense (sizes, which way a grasp
was off).
