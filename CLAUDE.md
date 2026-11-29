# Agent guide

Follow [CONTRIBUTING.md](./CONTRIBUTING.md) for project instructions.

## Working on robot tasks

The arm is a physical SO-101. Use MuJoCo only for training or when asked.

### Run every task in three stages

1. **Dry run (no motion).** Find the objects in the image and in the world frame.
   Print a plan table (step, target pose in mm, speed, expected outcome) and
   check every pose with `preview_pose`. Stop here if anything is
   `unavailable`, outside tolerance or near a limit.
2. **Hover and verify.** Move to a pose above the target. Confirm it with a fresh
   wrist-camera frame before descending. If what you see doesn't match the plan,
   go back to stage 1.
3. **Execute, check, retry.** Run the contact steps as planned moves. Check each
   `CommandResult` (`completed`, `was_limited`, outcome) before the next step.
   On failure, say why from the record and the camera, then retry from a safe
   pose a bounded number of times.

### Safety rules

- R1: Check the outcome of every motion before sending the next one.
- R2: `tripped`, `faulted` or `interrupted` means stop and inspect. Never retry
  blind.
- R3: Clamp speed for new motion: at most 0.5 rad/s for contact steps. The
  profile ceiling is 2.5 rad/s.
- R4: Tune limits in a local profile that `extends` the SO-101 profile (surface
  height and leeway, `following_lag_seconds`). Never disable the surface guard,
  self-collision, effort or watchdog checks.
- R5: Keep an immediate stop in reach. `station.arm(name).stop()` needs no lease.
- R6: When tracking a person (hand, gesture), only rotate the camera (pan, wrist
  flex). Never move the tool toward the person.
  Exception (user decision, Point and Pick): the hand-over skills
  (`give_to_hand`, `place_on_hand`, `take_from_hand`) come down to the hand at
  0.25 rad/s. Nothing else may move toward a person: hand-over failures are
  never handed to the raw-SDK fallback.
- R7: Keep calibration, private profiles and recordings out of commits.

### Grounding vision in robot coordinates

- Never guess positions from an image. Convert pixels with the wrist-camera
  calibration: cast a pixel ray and intersect it with the table plane (Z = 0
  plus the object height).
- Before asking a model to locate something, draw aids on the image: a
  reticle at the tool point, a metric grid, or a pointing ray. Models judge
  "which object does this line hit" better than raw geometry.
- Treat model-returned boxes and points as candidates. Check them against the
  geometry (for example, near the pointing ray) and the tracker's confidence.
- Check a vision model's coordinate format in its API docs before parsing it.
  Formats differ, for example normalized 0–1000 and [y, x] order.

### Real-time paths in RUA

Each path has a different latency. Choose by how fast the decision has to be.

| Path | Rate | Use for | API |
| --- | --- | --- | --- |
| Joint stream | 10–50 Hz goals | Visual servoing, follow-the-hand, teleop | `StationStreamJointsCommand` via `lease.send(...)`, then `lease.update_stream_goal(op, seq, joints)`. Ends after 0.5 s without a goal (hard-coded). Speed is fixed at start. Joints only. |
| Pose stream | 10–50 Hz goals | Cartesian streaming | Only with `controller = "policy"` and an ONNX policy (`docs/hardware.md#learned-policies`). Otherwise refused. |
| Station IK per goal | ~1 round trip | Turning a Cartesian target into stream joints | `station.arm(name).preview_pose(...)`, then `outcome.pose.joints`. Reject large jumps between solutions. |
| State changes | Event-driven | Reacting to arm state without polling | `station.change_stamp()` and `wait_for_change(...)`, `wait_for_state(predicate)`, SSE event stream (`docs/reference.md`) |
| Run telemetry | Event-driven | Following action-sequence progress | `station.run_telemetry()` |
| Observations | Per request | Arm state and camera frames with revisions, so stale commands are refused | `capture_observation(...)`, `capture_when_ready(robot)` |
| Camera snapshots | Per request (tens of ms) | Frames for trackers and models | `station.camera_jpeg(name)`. Frames are not time-synchronized with state: pair them only while the arm is still. |
| Live video | Continuous | Watching, low-latency feeds | LiveKit room (`docs/cameras.md`) |
| Action sequence | Planned | Multi-step motion with optional `at_seconds` timing | `lease.arm(name).run_action_sequence(...)` |
| Model loop | Seconds per turn: measure it. NVIDIA's Astranomy study measured 11–19 s per call with GPT-6 Astra as a policy | Intent, planning, choosing between candidates. Never continuous control | `RobotTools` plus provider adapters (`docs/write-your-own-loop.md`) |
| Stop | Immediate | Safety | `station.arm(name).stop()` |

Split the work between the paths:
- Fast local loops (MediaPipe, OpenCV trackers, joint stream) handle anything
  continuous or safety-critical.
- The model loop handles slow decisions only.
- Never put a model call inside a stream's keepalive path. Measure model latency
  before relying on it.

## Point and Pick (`examples/applications/point-and-pick/`)

Point at an object and the arm finds it; hold out a hand and it decides what to
hand over. The folder README has setup, every step, a status table, and
measurements. Keep it current when behaviour changes.

### Decisions (and why)

- **The vision model names things; geometry and local code do numbers.** Use
  `gpt-6-luna` by default (user's choice, for cost). On real frames its boxes
  overlapped the object by 0.90–0.98 (IoU) in 3–4 s, about $0.0007 per scene
  listing (~$0.30/h). `gpt-6.1-terra` scored 0.92–0.97 at ~$0.0044 (~$2/h);
  `gpt-5.4-mini` named the right object but scored 0.16. Boxes
  are `[ymin, xmin, ymax, xmax]` on a 0–1000 scale. OpenAI strict JSON schemas
  must list every property under `required`.
- **Don't hard-code gesture semantics** such as hand shape implying object type.
  Send the vision model an enlarged hand close-up with guidance and let it judge. Local
  landmark code only decides *when* to ask: pointing, steadiness, palm-down.
- **Scene memory stores directions, not distances.** Image directions are
  reliable; distances from the wrist or laptop camera are 1–5 cm off.
  Relations (left/right/between) come from directions. Add distances only with
  an uncertainty: box bottom-centre, triangulation, or a depth camera.
- **Scene listings (on hold, laptop-tested only):** every 15 s, two photos
  about 7 s apart. The model says which photos each object is in, and code keeps
  objects in both: told to filter by itself, the model kept an object seen in
  only one photo. Between listings, `box_follower.py` template-matches boxes
  every 0.5 s and hides a box after 2 s of misses. A model-side "previous list"
  prompt was tried and replaced by this. Not yet tried live: the follower runs
  in the camera loop (~26 ms per check); move it to a thread if video hitches.
- **Pointing:** finger extension ratios (tip-to-wrist over knuckle-to-wrist),
  3D or 2D, thresholds measured on a real hand (`pointing.py`). Hysteresis of 3
  frames, One Euro landmark smoothing, MediaPipe confidences 0.7/0.5/0.5, and
  the line must hold still 1.5 s (`SteadyLineLock`). A simulated hand set the
  thresholds wrong once; tune from logged real scores.
- **A pointing line can go anywhere.** The arm looks along it by turning only
  shoulder pan and wrist flex, from 5 cm past the fingertip to where the line
  meets the table, then 15 cm further. One model call covers all the photos.
  Afterwards it returns to the pose where it last saw the hand. Travelling to
  look poses is only a fallback.
- **Following a person's hand:** pan and wrist flex only, never reach toward
  them. Aim 150 ms ahead with a Kalman filter. Keep the palm 30% down the image,
  above the gripper fingers. Match every frame to the arm joints at its
  capture time.
- **Hand-over trigger:** any pose held still 2 s, except pointing and palm-down.
  The vision model decides give, take or place from the scene memory, recent events, and
  the activity each listing reports. This is decision only so far.
- **Box tracking:** ViT beat CSRT in tests. Boxes are checked against pivots
  (the original box plus recent confident views, colour similarity ≥ 0.6). It's
  on hold and off by default.
- **Scene and wrist cameras have separate jobs (user decision).** The scene
  camera (phone) only finds the item and gives its direction: `look_at` turns
  the shoulder pan alone until the item sits at the wrist image's horizontal
  centre, and refuses if the item would then fall above or below the wrist
  view (a pan can't fix tilt). Everything after (finding it, hover, centring,
  grasp, held check) uses only the wrist camera; no estimate falls back to
  the scene camera's position.
- **Wrist-camera survey (no scene camera needed).** `observe_workspace`
  goes to a fixed survey pose (tool ~21 cm up and close to the base, camera
  ~59 deg down, image upright with the robot at its bottom), turns only the
  base to -80/-40/0/+40/+80 deg, and sends all five photos to the vision
  model in one call; it lists each object once with the exact base turn that
  centres it. `find_item` goes up, looks in the current view, then uses the
  survey (redone if missing or >5 min old, and once more before giving up).
  Every agent request starts by moving to the survey pose. The pose is chosen
  once with the station's pose check and kept in
  `calibration/survey_pose.json`; the station only solves it approximately,
  so the wrist roll is set afterwards for an upright image.
- **Observe pose, shared context, two agents (user design).** The survey
  pose is *the* observe pose; "look at angle X" = observe pose + shoulder pan
  to X (+ = robot's left). What was seen lives in one shared context keyed by
  that angle (`shared_context.py`, `runs/shared_context.json`): the wrist
  sweep writes each item at the angle that centres it; the scene camera's
  items are converted to the same angle through the arm model and wrist
  calibration. `two_agents.py` runs a wrist agent (only one that moves the
  arm: go_observe, observe_workspace, find_item, locate, picks, stop) and a
  scene agent (scene_observe, request_look, context_read; never moves the
  arm). Typed lines go to the wrist agent; "scene:" lines to the scene agent.
  request_look becomes a wrist-agent event; the wrist agent decides. The
  scene agent looks only when asked.
- **Hardware direction:** a depth scene camera handles pointing and the scene
  memory in 3D; the wrist camera handles final alignment. Depth alone is 1–3 cm
  off, too loose to grasp blind. Hover from depth, centre with the wrist
  camera, then descend.

- **Agent skills (`point_and_pick/skills/`).** Actions are skills: pydantic
  input, structured result, offered as `RobotToolSpec`. `SkillRouter` merges them
  with RUA tools, because `RobotTools.execute` only runs native tools. In the
  arm runners it exposes only `stop` (the robot state is sent with each
  request instead of `observe`), and it is passed straight to RUA's
  `OpenAIRobotTools`. Picks are one agent call: the skill previews (station
  checks every pose) and executes with the same settings; the model changed
  `fixed_jaw` between a separate dry run and the real run. Other moving skills
  still need a fresh, single-use `plan_id` from a dry run (60 s, same target,
  arm unmoved). Any failed action ends the request: no automatic retries, with one exception (user decision): when a centred close's fingers stop short on top of the object, the pick backs out and goes in once more with the gap 2 cm wider.
  Gestures are events to the agent, which
  decides give/take itself: one model call, not two. Turn directions are
  robot-frame degrees, + = robot's right, posed in Cartesian terms so joint signs
  don't matter. Scene-camera bearings are not robot directions until that camera
  is calibrated.

### Plan

Current state and next steps in detail: `examples/applications/point-and-pick/HANDOFF.md`.

1. Done on the real arm: servo calibration (joint-offset corrections fitted
   from wrist-camera board views), wrist-camera calibration, phone scene camera
   over LiveKit placed in the robot frame (`calibrate_scene_camera.py`), a top
   pick that lifted an extrusion.
2. Implemented, real-arm attempt reached closing but missed: centred close for short objects
   (height < ~1.5x width). Centre the open jaw gap, open to clear the object,
   close until the gripper stalls, no press step. Tall narrow objects and
   unknown heights keep offset-and-press; `rim_wall_mm` is an explicit override.
   Choice uses the full measured height, distinct from the grip height.
   Wrist frames and tracking now rescale to the calibrated resolution when
   LiveKit changes stream size. User instruction: once Luna acquires the item
   in the wrist view, never ask the phone to find it again, even on retries or
   lost tracking. The phone remains preview-only for the rest of the session.
3. Then the ~3 cm forward shortfall of both cameras (measure against the
   ChArUco board), and the pan zero (~3 deg at one pose, inconsistent at
   another).
4. Test the laptop features on real hands: shape-aware give, take, activity.
5. Hand-overs on the arm: slow approach, stop short of the hand, release only
   once the person lets go.

### Gotchas that cost time

- Real arm 5B7B008348: its gripper is mounted half a turn round from the
  station's model relative to the wrist camera. Keep the roll as calibrated
  (camera and collision model right) and run picks with
  `POINT_AND_PICK_JAWS_FLIPPED=1`; correcting the roll put the model's camera
  mount inside the shoulder and the station refused every move.
- `so101 setup` saves to `~/.config/so101-setup/`; a station built before
  that default moved reads the old team folder and refuses ("differs from the
  registry"). `sop/start_station.sh` sets both folder variables.
- Calibration views must be taken with the arm holding itself still (powered
  poses): hand-held views were too noisy to show the elbow/flex zeros being
  12 deg off. Check heights with a ruler afterwards.
- A phone scene camera needs `sop/start_station.sh --phone` (LiveKit mode;
  the wrist camera then lags ~230 ms instead of 26-85 ms) and a new
  `phone-invite` after every station restart; if it moves, rerun `place`.
- Park the arm before the scene camera looks: over the object it hides it.
  Name objects specifically ("red tape roll on the checkerboard paper"); a
  vague name got a white roll elsewhere on the desk.
- Gripper angles differ per arm (this one: -0.12 closed, -2.03 open); use the
  station's `gripper_opening` (0-1). After a stall the station ignores goals
  on the same side until `stop()`. The grasp planner's gap maths needs the
  arm's jaw travel: `POINT_AND_PICK_GRIPPER_RANGE_RAD=1.905` on this arm
  (default 1.5, the simulator's). Grip force: optional
  `arms/<serial>/gripper.toml` `force_fraction` (0.12 here, capped at 0.3);
  station code, so it needs a station rebuild, then a restart.
- The phone isn't asked again for an object the wrist camera has found
  (`ArmContext.wrist_acquired`, per object); `phone_search_locked` switches
  it off for the whole session (the wrist-only dashboard).
- Don't filter tool output with grep when checking motion results: a pose run
  printed "done" having moved nothing (0 reachable poses) and it went unseen.
- `locate` once took the box's bottom edge as the object's base. A rolled look
  pose (yaw 90) put a 160 mm bottle 128 mm off. It now walks from the box centre
  towards image world-down, then steps to the centre by half the width (capped
  at 35 mm). In the sim: 10 mm mean, 16 mm worst. Measure against ground truth
  (`/tmp/point-and-pick-sim/objects.json`), not the scene file: the folded start
  pose pushed an object.
- Sim (`sim/start_sim.sh`): set `MUJOCO_GL=egl` (the fixture's OSMesa default
  isn't installed); the first run fetches the MJCF model and can fail
  transiently; station camera names are `sim_wrist`, `sim_scene`, `sim_overview`.

- Grasping (`grasp_pose.py`, measured in the sim): the fixed jaw never moves
  (inner face at tool x = +5 mm) and the tool point is at the fingertips, so
  put the object against the fixed jaw, not centred on the tool point. The
  moving jaw swings down from above: open only as wide as needed. The gripper
  stops at first contact, so press the fixed jaw onto the object before
  closing. Aim from the pan axis (x = 38.8 mm), not the origin. Give the full
  orientation (tool Z = approach, X = closing line): the station's jaw-yaw
  convention shifts with tilt. A stopped gripper keeps reporting its opening
  after the object is gone: close again to check.
- Vision widths are rough and usually too wide (often the 70 mm cap); too wide
  drives a jaw into the object. Straight-down views give no world-down image
  direction: treat a world-down vector under ~20 px as straight down.
- After any `so101 setup`, check `joint_signs` in the arm's `setup.toml`. One
  arm came out with shoulder pan and wrist roll mirrored (`[-1,1,1,1,-1]`). It
  broke calibration and would swing the arm the wrong way. Verify with a
  physical swing: robot-left must read +Y.
- The station won't plan from a pose its model considers in self-collision,
  such as the folded rest pose with a wrist camera. Start from an open pose.
- For low camera lag, use a release build plus `--local-only-no-remote-cameras`.
  The dev build plus LiveKit gave frames about 660 ms old at 4 fps; this gives
  26 ms at 20 fps.
- `JointStream` learns joint limits from refusals: an arm may rest just outside
  its limits. Scripts that move the arm must offer torque-off in a `finally`.
- Background asyncio tasks fail silently: check their errors (see `StateHistory`).
