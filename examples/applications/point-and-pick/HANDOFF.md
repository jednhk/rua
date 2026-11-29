# Point and Pick: handoff (2026-11-29)

For the next agent picking this up. Read the repo's `CLAUDE.md` ("Point and
Pick" section) and this folder's `README.md` first; this file is what changed
in the last session and where things stand.

## State in one paragraph

The real SO-101 (serial 5B7B008348) is calibrated and picks things up. Both
cameras are calibrated to the robot: the wrist camera (on the gripper) and a
phone over LiveKit, mounted behind and above the robot (`phone_scene`). A top
pick lifted a 30x30 mm aluminium extrusion 6 cm. Three later tries at a red
tape roll (48 mm across, 24 mm tall, 5 mm wall) missed: the grasp landed in the
hole or ~3 cm short. The simpler centred grasp is now implemented (below),
tested on hardware: it reached closing but missed, reopened and backed out.

## Implemented: centred close; real-arm attempt missed

Previously the planner always put the tool off-centre so the fixed jaw landed
~8 mm beside the object, pressed that jaw on, then closed. That needs width and position
right to a few mm; the cameras are still 1-3 cm off. The planner now chooses:

- Short objects (height < ~1.5x width: rolls, blocks, boxes): centre the
  gripper on the object, open to clear it with margin (~70 mm gap for the
  roll), no press step, close until the gripper stalls (the station already
  stops the jaw when the encoder stops changing); opening well above 0 = held.
  The moving jaw pushes the object onto the fixed jaw: fine for short things.
- Tall narrow objects (bottles, the extrusion): keep offset-and-press (a push
  can tip them).
- Choice is automatic from full measured height and width in
  `point_and_pick/skills/grasp.py` / `grasp_pose.py:plan_grasp`. Unknown heights
  keep offset-and-press; `rim_wall_mm` overrides the choice for wide hollow things.
  The centred gap is about 68 mm for the 48 mm roll. Its midpoint is centred,
  accounting for the tool point near the fixed jaw. Close-up correction keeps
  the original outer width so a ring's hole cannot shrink it to one wall.

Hardware-free tests cover jaw clearance, strategy choice, closing without a
press, width/height preservation and camera-resolution changes; see README
for the command. The first attempt stopped at hover on a 385 px mismatch:
the wrist stream had switched from calibrated 1280x720 to 960x540. Wrist
frames and the tracker now rescale consistently. A fresh attempt passed hover,
refined +4 mm sideways / +16 mm forward, reached closing without a press, but
closed empty (opening 0.006); it reopened and backed out. No lift occurred.

User instruction: after Luna first finds the item in the wrist view, never
prompt the phone to find it again, including on retries or lost tracking.
`ArmContext.wrist_acquired` enforces this per object (the phone may still look
for a different object); `phone_search_locked` turns the phone off for the
whole session. Look_at
and pick dry runs no longer request phone triangulation. The user then
disconnected the phone; the live dashboard is now wrist-only, offering locate,
PD centring and top-pick tools. The known 3 cm positioning error remains unresolved.

Then: the 3 cm forward shortfall (both cameras read objects short along the
arm's heading; measure it against the ChArUco board's known squares), and the
pan zero (fingertips 16 mm left of the model at one pose, consistent with ~3
deg, but a second pose didn't fit a constant offset; base is clamped).

## How to run things

From `examples/applications/point-and-pick/`:

```sh
sop/start_station.sh --phone          # LiveKit mode so the phone can join
cargo run --locked -p hebbian-rua-cli -- phone-invite scene   # link for the phone (1 h)
# a pick (look_at, dry run, real run; parks out of the phone's view first):
POINT_AND_PICK_JAWS_FLIPPED=1 POINT_AND_PICK_GRIPPER_RANGE_RAD=1.905 PYTHONPATH=. uv run --project ../../python --no-sync \
    python runs/tools/real_pick.py top "red tape roll on the checkerboard paper" --run
# unified web GUI (auto-detects sim vs real, or launch either from the UI):
uv run --project ../../python --no-sync python gui.py
# or launch directly into simulator or real arm:
uv run --project ../../python --no-sync python gui.py --mode sim
uv run --project ../../python --no-sync python gui.py --mode real
```

`runs/` is git-ignored: `runs/tools/real_pick.py` (writes the full result to
`runs/tools/last_pick.json` and camera images beside it) is a local helper.
The unified web GUI (`gui.py`, `http://127.0.0.1:8795/`) replaces the old
`runs/tools/live_arm.py`, `runs/tools/reload_dashboard.py`, and
`runs/tools/view.py`. It attaches to an already-running station (auto-detecting
simulator `sim_wrist` vs real arm `wrist`, calibrations, and gripper geometry)
or launches `sim/start_sim.sh` / `sop/start_station.sh` directly, shows live
camera streams with tracker overlays, arm telemetry, shared workspace context,
agent console (wrist + optional scene agent), and an always-reachable Stop
button (`Esc`). Closing stops motion and leaves real-arm torque on to support
the arm.
Stop: `cargo run -p hebbian-rua-cli -- stop`.

## Things that will bite you

- **Jaws flipped:** this arm's gripper is mounted half a turn round from the
  station's model relative to the wrist camera (model camera board at tool
  y = +71 mm, real camera at -68 mm). The roll is left as calibrated, so the
  camera and collision model are right; always set
  `POINT_AND_PICK_JAWS_FLIPPED=1` for picks. Correcting the roll instead put the
  model's camera mount inside the shoulder and the station refused to move.
  Backups of that attempt: `setup.toml.with-roll-fix`,
  `calibration/wrist_camera.json.with-roll-fix`.
- **Calibration folder:** `so101 setup` saves to `~/.config/so101-setup/`;
  the station binary (built 2026-11-27) defaulted to the old team folder.
  `sop/start_station.sh` exports both env vars. Joint offsets there carry
  corrections (lift +3.2, elbow -11.9, flex -12.6 deg; backup
  `setup.toml.before-offset-fix`) found by fitting wrist-camera board views;
  checked with a ruler (tool height 149 mm vs ~14 cm).
- **Station restart = phone reconnect:** a new invite is needed every restart.
  The phone must not move afterwards, or rerun
  `calibrate_scene_camera.py place --camera phone_scene --square-mm 35 --seconds 260`
  while the arm runs poses that show the wrist camera the taped board.
- **Park the arm before the phone looks:** over the board it hides the object
  and the phone guesses centimetres off.
- **Name objects specifically:** "red tape coil" got a white tape roll on the
  desk; "red tape roll on the checkerboard paper" worked.
- **Gripper on this arm** runs -0.12 rad (closed) to -2.03 rad (open); use the
  station's `gripper_opening` (0-1), never raw angles.
- **The station's gripper latches** after a stall ("holding an object or
  blocked"), ignoring goals on the same side; `station.arm(name).stop()`
  resets it (the skill does this).
- **Firmer squeeze requested:** the user means more force after contact.
  Close already targets opening 0.0; do not push past the calibrated endpoint.
  Automatic arm discovery now reads optional `arms/<serial>/gripper.toml`
  (`force_fraction = 0.12` for this arm, up from the default 0.10). This caps
  closing and holding torque at 12% of rated torque (the file is capped at
  0.3). It is station code: the server was rebuilt on 2026-11-29 03:02, so it
  takes effect at the next station restart; normal shutdown returns to rest
  then releases torque, so coordinate arm support with the user first.
- **Gripper range for the planner:** set
  `POINT_AND_PICK_GRIPPER_RANGE_RAD=1.905` for this arm (jaw travel -0.121 to
  -2.026 rad); the default 1.5 is the simulator's and made every opening ~27%
  wider than planned, shifting a "centred" gap 6-8 mm toward the moving jaw.
- **Powered poses for calibration:** the user can't hold the arm steady by
  hand. The pose generator used (station `preview_poses` with
  `ApproachDirection` + `jaw_yaw`, approximate solutions accepted, tool >= 13 cm
  up, path checked) lived in a temp folder that got cleared; rebuild it from
  this description if needed (a 5-joint arm can't take arbitrary orientations).
- **Phone resolution switches** (960x540 / 640x360 / 1280x720); frames are
  rescaled to the lens size (`camera_intrinsics.fit_to_size`).
- **Direct USB wrist capture:** the media companion now serves configured USB
  snapshots straight from capture even if a room is enabled, never its room
  echo. Measured 28.8-29.4 unique frames/s at 1280x720 and 54-56 ms median age;
  old room path was 14.6 frames/s, 640x360, 240 ms. The wrist-only dashboard
  refreshes at up to 25 fps and shows actual received FPS/frame age.
- **Preliminary camera PD/watch stage REMOVED:** the user explicitly rejected
  the camera-centring/watch-pose wrapper. The active pick path no longer imports
  or calls `WristCentring`; `prepare_pick_target` was removed. `locate` is read
  only. Flow: detected box -> chosen pick -> normal grasp hover/approach,
  alignment, close and lift. Do not re-enable camera centring or its watch-pose
  fallback. The unused controller source remains for reference only.
  The appearance tracker and displayed box keep the user's 0.4 cutoff.
  The user requested no repeated arm trials; leave physical testing to them.
- **Stop on the first action error:** the router now skips later actions in
  the same batch after an error (stop remains available), and the agent ends
  the request without retrying. This is enforced in code, not just the prompt.
- **One agent call per pick:** top/side tools now hide dry-run/plan-id fields
  from the model and locally preview then execute with exactly the same grip
  settings. Explicit Python dry-run helpers still work. This prevents the model
  from changing `fixed_jaw` between planning and execution. Both pick tools are
  offered in the wrist dashboard. State text is supplied with each request;
  `observe` and `preview_pose` are no longer agent tools in the arm runners.
  The router logs a pick invocation before its internal PD/grasp messages and
  logs its result afterwards, avoiding a misleading apparent extra PD stage.
  No extra arm trial
  was run for this routing change; leave execution to the user.
- Vision-model (gpt-6-luna) calls per pick went 17 -> ~9 -> 4-8: the dry run
  reuses a fresh `look_at` sighting, the scene camera takes one call, and a
  wrist tracker (`point_and_pick/wrist_tracker.py`, confidence >= 0.6) answers
  between steps. Up close the tracker often loses confidence and falls back.

## Measured on the real arm

| What | Result |
| --- | --- |
| Wrist calibration | lens 0.34 px; board agreement 10.8 mm; board height -7 mm |
| Phone placement | spread 16 mm / 2.8 deg; grid and tool point line up on its view |
| Extrusion position (ruler) | phone 17 mm off, wrist alone 43 mm off (mostly forward) |
| Picks | extrusion lifted (then released by a false "slipped", since fixed); tape roll missed x3 |
