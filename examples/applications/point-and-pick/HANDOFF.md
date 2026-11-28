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
hole or ~3 cm short. The next step is a simpler grasp (below).

## Next step: centred close for short objects

The planner puts the tool off-centre so the fixed jaw lands ~8 mm beside the
object, presses that jaw on, then closes. It needs the width and position
right to a few mm; the cameras are still 1-3 cm off. Agreed plan (not built):

- Short objects (height < ~1.5x width: rolls, blocks, boxes): centre the
  gripper on the object, open to clear it with margin (~70 mm gap for the
  roll), no press step, close until the gripper stalls (the station already
  stops the jaw when the encoder stops changing); opening well above 0 = held.
  The moving jaw pushes the object onto the fixed jaw: fine for short things.
- Tall narrow objects (bottles, the extrusion): keep offset-and-press (a push
  can tip them).
- Choose automatically from the measured height and width in
  `point_and_pick/skills/grasp.py` / `grasp_pose.py:plan_grasp`. Keep
  `rim_wall_mm` only as an override for wide hollow things.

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
POINT_AND_PICK_JAWS_FLIPPED=1 PYTHONPATH=. uv run --project ../../python --no-sync \
    python runs/tools/real_pick.py top "red tape roll on the checkerboard paper" --run
# live phone | wrist window:
PYTHONPATH=. uv run --project ../../python --no-sync python runs/tools/view.py
```

`runs/` is git-ignored: `runs/tools/real_pick.py` (writes the full result to
`runs/tools/last_pick.json` and camera images beside it) and
`runs/tools/view.py` are local helpers. Stop: `cargo run -p hebbian-rua-cli -- stop`.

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
- **Powered poses for calibration:** the user can't hold the arm steady by
  hand. The pose generator used (station `preview_poses` with
  `ApproachDirection` + `jaw_yaw`, approximate solutions accepted, tool >= 13 cm
  up, path checked) lived in a temp folder that got cleared; rebuild it from
  this description if needed (a 5-joint arm can't take arbitrary orientations).
- **Phone resolution switches** (960x540 / 640x360 / 1280x720); frames are
  rescaled to the lens size (`camera_intrinsics.fit_to_size`).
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
