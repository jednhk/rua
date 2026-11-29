# Point and Pick

Point at an object with your index finger, and the SO-101 works out which one
you mean and goes to get it. Hold out an open hand, and it works out what you
probably want handed over. A vision model (`gpt-6-luna` by default) keeps a
running memory of the objects on the table and what you seem to be doing, and
uses it to fill the gaps.

**With the arm, follow [SOP.md](SOP.md)**: a step-by-step bring-up with a
script for every step (`sop/sop.sh`).
Without the arm, `sim/start_sim.sh` runs a MuJoCo arm with a wrist camera, a
scene camera and objects, for the same steps ([SOP.md section 3a](SOP.md)).

## What works today

| Part | Status | Script |
| --- | --- | --- |
| Unified web GUI (sim & real auto-detect, launcher, live cameras, telemetry, workspace context, wrist/scene agents, STOP) | Works with both MuJoCo simulator and real SO-101 | `gui.py` |
| One command: station (real arm or simulator), scene + wrist views, agent prompt | Works in the simulator; the real-arm path is untested | `./run.sh` |
| Wrist-camera calibration (lens and mount on the gripper) | Calibrated on the real arm; lens fit 0.34 px, board agreement 10.8 mm | `calibrate_wrist_camera.py` |
| Scene-camera calibration (a phone over LiveKit or a webcam, placed in the robot frame) | Phone `phone_scene` calibrated on the real arm; placement spread 16 mm / 2.8 deg | `calibrate_scene_camera.py` |
| Camera follows your hand, with Kalman prediction | Works on the arm | `track_hand.py` |
| Pointing gesture and 3D pointing line | Works | `point_to_table.py` |
| Point along a line; the arm looks along it, the model boxes the first object | Built; not yet run end to end on the arm | `find_target.py` |
| Scene memory: objects by direction, relations, your activity, questions | Works on the laptop camera and the simulated scene camera | `laptop_pointing.py` |
| Hand-over decisions (open palm means give, held object means take) | Decision only; nothing moves yet | `laptop_pointing.py` |
| Box tracking (OpenCV ViT) | On hold; `--track` | `laptop_pointing.py` |
| Agent with skills (`context_get`, gesture events) on the laptop | Works; tested live with `gpt-6-luna` | `agent_laptop.py` |
| Agent on the arm: `context_get` (scene camera), `locate`, `overview_n_turn` | Works in the simulator; untested on the arm | `agent_arm.py` |
| Top pick (`track_n_pick_top`) | Lifted an extrusion 6 cm on the real arm. Centred closing reached the tape roll but closed empty, reopened and backed out; a successful roll pick is still pending | `agent_arm.py` |
| Side pick (`track_n_pick_side`) | In the simulator it now goes in clean, closes and lifts a bottle (2 of the last 4 runs; 1 failed from a 25 mm position error, reported as a slip), but the bottle drops within about 2 s of the lift; not working yet | `agent_arm.py` |
| Drop (`track_n_drop_top`, `track_n_drop_side`) | Implemented and unit-tested; not yet run on the arm. Finds the target like `find_item`, plans the descent in one station batch, lowers at 0.5 rad/s, opens and lifts away | `agent_arm.py`, `two_agents.py` |
| Placing | Not built yet | |

Next: verify centred closing on short objects, then measure the roughly 3 cm
forward positioning error against the ChArUco board and investigate pan zero.
Side picks, turned objects and physical hand-overs remain unfinished. See
[HANDOFF.md](HANDOFF.md) for the real-arm setup and measurements.

## Quick start

You need the shared [Python example environment](../../python/README.md),
`OPENAI_API_KEY` in `.env`, and two model files (the `models/` folder stays
out of Git):

```sh
curl -L -o examples/applications/point-and-pick/models/hand_landmarker.task --create-dirs \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
curl -L -o examples/applications/point-and-pick/models/vittrack.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx
```

No robot: try pointing, the scene memory and hand-over decisions on the
laptop camera (see [Without the robot](#without-the-robot-laptop-camera)):

```sh
uv run --project examples/python examples/applications/point-and-pick/laptop_pointing.py
```

With the robot: start a release-build station with local cameras for low
camera lag (see [Step 2](#step-2-follow-your-hand)), calibrate the wrist camera
([Step 1](#step-1-calibrate-the-wrist-camera)), then work through the steps
below.

All scripts that move the arm say whether it is still powered when they end
and ask before turning torque off. Support the arm before you answer.

## Step 1: calibrate the wrist camera

Later steps turn pixels into table positions, so they need two things the
hardware profile does not provide:

- **Intrinsics**: the lens's focal length, image centre and distortion.
- **Hand-eye transform**: where the camera sits on the tool (`tool_from_camera`).

Both come from one capture session with a printed ChArUco board. The script only
reads arm state and camera frames; it never commands motion.

### 1. Print the board

From the repository root:

```sh
uv run --project examples/python examples/applications/point-and-pick/calibrate_wrist_camera.py board
```

Print `calibration/charuco_board.png` at 100% ("actual size"), glue it flat to
card or board, and measure one square with a ruler (nominally 25 mm).

### 2. Capture views

Lay the board flat on the table in front of the arm, where it will not move.
Start the station with the wrist camera registered, then:

```sh
uv run --project examples/python examples/applications/point-and-pick/calibrate_wrist_camera.py \
  capture --camera wrist --square-mm 25.0
```

Move the arm to a pose that sees the board and hold it still; press **SPACE** when
the corners show green (or just hold still; see below). Repeat for 12–20 views, then press **Q** to solve.

Move the arm by hand with torque off (support it: an unpowered arm falls), or with
the viewer's manual controls. A view is only saved while the arm is still,
because frames and arm state are not time-synchronized.

For a good result:

- Tilt the camera in different directions, about 20–40° from looking straight down.
- Roll the wrist between views. Views that only slide the arm cannot locate the camera.
- Vary the distance, and include views with the board near the image edges.
- Keep the board sharp: no motion blur, no glare.

Views are saved automatically when the arm holds still for about a second in a
pose different enough from earlier views. SPACE also saves; `--no-auto` turns
automatic saving off.

#### No printer: show the board on this computer

```sh
uv run --project examples/python examples/applications/point-and-pick/calibrate_wrist_camera.py \
  capture --camera wrist --board-on-screen
```

The board fills the screen with status and a camera preview beside it. Place the
computer where the wrist camera can see the screen, then leave it completely
still. Don't type on it during the capture, because automatic saving means you
don't need to. Measure one square on the screen with a ruler while it is shown;
the script asks for the size at the end. Use full brightness and turn off night
mode and auto-dimming. The board does not need to be on the table, so ignore the
report's board height line.

### 3. Read the report

| Line | Good | Means |
| --- | --- | --- |
| Lens fit | < 0.5 px | How well the lens model fits the board corners |
| Arm-pose prediction | < 3 px | Predicting the board in each image from arm pose alone: the end-to-end check |
| Board position agreement | < 3 mm | How closely all views agree on where the board lies |
| Board height in world | ≈ board thickness | Confirms the table plane is where the profile says (Z = 0) |

The calibration is saved to `calibration/wrist_camera.json`. If you re-measure the
square, re-solve without capturing again:

```sh
uv run --project examples/python examples/applications/point-and-pick/calibrate_wrist_camera.py \
  solve --square-mm 24.8
```

### 4. Check it live

```sh
uv run --project examples/python examples/applications/point-and-pick/calibrate_wrist_camera.py \
  check --camera wrist --square-mm 25.0
```

A cross is drawn where the calibration says the tool point is: the midpoint
between the fingertips. It should stay between the fingertips as you move the
arm. With the board in view, its origin is shown in world millimetres; the value
should hardly change as the arm moves.

If the board is never found even when it is clearly in view, the camera image may
be mirrored: ArUco markers cannot be read in a mirror image.

## Step 2: follow your hand

The wrist camera follows your palm. Only `shoulder_pan` and `wrist_flex` move,
so the tool stays where you put it and the camera only looks around. Goals are
streamed to the station with the joint-stream API.

Download MediaPipe's hand model once (the `models/` folder stays out of Git):

```sh
curl -L -o examples/applications/point-and-pick/models/hand_landmarker.task --create-dirs \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Try a dry run first: nothing is powered, and the overlay shows the turn it would make.

```sh
uv run --project examples/python examples/applications/point-and-pick/track_hand.py \
  --camera wrist --dry-run
```

Then run it live. With torque off, hold the arm in a watch pose (tool raised, camera
facing where you'll stand, room to turn either way) and press Enter to power it:

```sh
uv run --project examples/python examples/applications/point-and-pick/track_hand.py --camera wrist
```

Press **Q** in the preview to stop. The arm stops and holds, then asks before
turning torque off. Defaults are deliberately gentle: 30°/s, at most 60° of pan
and 35° of tilt from the start pose, and at most 15° per frame (`--max-speed-deg`,
`--pan-limit-deg`, `--tilt-limit-deg`).

Each frame is matched to the arm's joints *when it was captured*, so camera lag
slows tracking but doesn't make it overshoot. Without a hand in view, the arm
holds its last goal.

A constant-velocity Kalman filter tracks the palm in world coordinates. The
camera aims where the hand is expected to be `--predict-ms` from now (default
150 ms), which covers the arm's own lag. The yellow circle in the preview marks
that predicted point. A detection more than 15 cm from the prediction is ignored
as a glitch unless three in a row agree, and predicted speed is capped at
1.5 m/s. In simulation, prediction cut aiming error 3–5× for a moving hand and
added about 3 mm of jitter for a still one. `--predict-ms 0` turns it off.

For low camera lag, use a release-build media companion. Configured USB camera
snapshots come straight from local capture even with a phone connected.
On this arm, direct capture measured 29.4 unique frames/s at 1280x720, with
median frame age 54 ms. The previous room path delivered 14.6 frames/s at
640x360 and 240 ms median age. The local-only command below also disables
phone cameras:

```sh
CC=clang-21 CXX=clang++-21 cargo build --release --locked -p hebbian-rua-server -p livekit-cameras
target/release/hebbian-rua-server serve --no-recording --local-only-no-remote-cameras --camera wrist=<device>
```

## Step 3a: point at the table

Point at a spot on the table with your index finger; the tool finds where the
finger's line meets the table. Nothing moves.

```sh
uv run --project examples/python examples/applications/point-and-pick/point_to_table.py --camera wrist
```

The camera window shows your hand and the pointing ray. The top-down map shows
the robot base, the camera, your fingertip and the table point on a 10 cm grid.
Once the point holds steady (within 5 cm for 8 frames), it locks and is printed
in robot coordinates: millimetres, +X forward from the base, +Y to the robot's
left. Pass `--table-height-mm` to intersect at object-top height instead of the
table surface.

How the 3D ray is found: MediaPipe gives each landmark both in pixels and in
metres around the hand, so OpenCV's `solvePnP` recovers the hand's pose relative
to the camera. A line fitted through the four index-finger points, moved into the
world frame with the wrist-camera calibration, is the pointing ray. In
simulation with an exact hand model, the table point was within 1–4 mm (median)
for 1–2 px landmark noise. Real hands differ from MediaPipe's average hand, and
people don't point exactly along their finger, so expect a few centimetres per
30 cm of reach. Check by pointing at something whose position you know.

## Step 3b: point along a line; the arm searches it

Point at an object. The arm sweeps its camera along your pointing line, and a
vision model names the first object the line runs into. The line can go in any
direction; it doesn't have to meet the table. Set `OPENAI_API_KEY` (default
provider, `gpt-6-luna`) or `GEMINI_API_KEY` (`--provider gemini`,
`gemini-4-argon`) in `.env`.

Try a dry run first. It locks the line and plans the sweep without powering
the arm. Hold the arm raised: the station won't plan from a folded pose it
considers in self-collision.

```sh
uv run --project examples/python examples/applications/point-and-pick/find_target.py --camera wrist --dry-run
```

Then run it live:

```sh
uv run --project examples/python examples/applications/point-and-pick/find_target.py --camera wrist
```

1. With torque off, hold the arm in an open watch pose (upper arm raised and
   forward, wrist well away from the shoulder) and press Enter to power it.
2. Point. The camera follows your hand as in step 2 (pan and wrist flex only,
   60°/s, Kalman prediction). It keeps the palm 30% of the way down the image,
   above the gripper fingers that cover the bottom (`--hand-at`). When the line
   holds steady (fingertip within 3 cm, direction within 4°, for 8 frames), the
   stability countdown begins. Detection, presence and tracking thresholds are 0.85.
3. Keep pointing steadily for 1.5 s to start the search automatically. The camera
   window shows the elapsed hold time. Losing the point, changing direction or
   position beyond the limits, or a frame gap over 0.5 s restarts the countdown.
   Your hand can stay in view. Press **Q** to cancel.
4. The wrist camera first pivots upward by 15° for a higher view. The tilt
   direction comes from the calibrated camera orientation; only wrist flex
   changes. After the move completes, the sweep is planned from the raised pose.
   An incomplete or limited pivot stops the search. Dry run includes the proposed
   pivot without moving. The arm then looks along the line: it stays where it is and turns the camera
   (shoulder pan and wrist flex) through up to six stops, taking a photo at
   each with the line drawn on it. The stops run from 5 cm past your fingertip
   to where the line meets the table, then 15 cm further along the table
   (people tend to point short). The line doesn't need to come within the arm's
   reach. Only if turning can't see any of it does the arm move to look poses
   near the line instead (`--max-speed-deg` for those moves).
5. One model call over all the photos picks the photo and box of the first
   object along the line (about 5 s for three photos). The arm returns to that
   stop and shows the box. Photos and the answer are saved under `runs/`.
6. The arm goes straight back to where it last saw your hand and follows it
   again, ready for the next point. Press **Q** in the camera window to finish.

In the travelling fallback, each stop's pose is planned like a table target:
the tool sits above the point and set back towards the base, with the fingers
aimed at the point, previewed by the station in one batch. Pointing straight down is usually beyond the
wrist's range, and the station's default near-horizontal pose leaves low
targets below the camera's 41° vertical view. Poses the station can only reach
approximately are accepted, because image positions are computed from the
joints the station actually returns.

The station refuses to plan from a pose its model considers in self-collision,
and it stops streamed motion that would enter one. On one arm, the folded rest
pose with the camera on top counted as one, and following a hand from a folded
watch pose tilted the camera mount into the shoulder. Start from an open pose.

However a run ends (finished, safety stop, error or Ctrl-C), the script says
whether the arm is still powered and asks before turning torque off. Support
the arm before you answer.

## Without the robot: laptop camera

To work on the vision side without the arm or wrist camera, run the pointing
pipeline on the laptop's built-in camera:

```sh
uv run --project examples/python examples/applications/point-and-pick/laptop_pointing.py
```

Point at an object the laptop camera can see. It uses the same hand detector,
gesture classifier, 3D pointing line and 1.5 s steady-line lock as
`find_target.py`. Once the line locks, it is drawn on the frame and sent to the
vision model, which boxes the first object the line runs into. Then, as step 4
will on the robot, the object is re-found in the newest frame and its box is
tracked live: green while held, orange while a frame's box is rejected, red and
"LOST" once it can't be found. Lower your hand before the next one. Results are
saved as `runs/laptop-*`.

Every box the tracker reports is checked against the object's pivots: the
origin (the object as the model boxed it, kept for the whole run) and up to
four recent views from confident frames that look noticeably different
(tilted, closer, further). A box must look like one of them: colour-histogram
similarity of at least 0.6, which ignores rotation and size. On a real frame the
object scored 0.90–0.95 (tilted or closer), the table 0.51 and the pointing hand
0.30, so a tracker that latches onto a hand is rejected even when it reports
high confidence. Boxes covering over 60% of the image, or changing size more
than 2 times in one frame, are rejected too. There is no limit on total growth,
since objects grow a lot as the gripper approaches. After 3 bad frames, every
pivot searches near the last good box at 0.75, 1 and 1.33 times its size, and
tracking restarts on the best match that also looks like the object. The
object is reported lost after 45 bad frames (about 1.5 s), with the reasons
printed. The label above the box shows the tracker's score and how much the
box looks like the object.

`--tracker csrt` switches to OpenCV's CSRT tracker for comparison. In a
simulated phone pick-up (covered by a hand for a third of a second, then lifted
2.2 times closer and tilted 25°), ViT stayed within 8 px. CSRT drifted 73 px off
without noticing, since it reports no confidence score, and was 2.4 times
slower.

Tracking needs OpenCV's ViT tracker model (the `models/` folder stays out of Git):

```sh
curl -L -o examples/applications/point-and-pick/models/vittrack.onnx \
  https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx
```

Re-finding matches the object's appearance from the photo the model saw within
a window 2.5 times its box around the old position, in milliseconds and without
a model call. It falls back to the model's box if the match is weak. On
synthetic scenes the tracker ran at about 4 ms a frame, held a moving block to
within a few pixels, and its score fell from about 0.85 to 0.1 when the object
was removed.

The laptop camera can't be calibrated with the on-screen board, so its lens is
estimated from a typical 65° horizontal field of view (`--hfov-deg`) and the
drawn line is approximate. `--no-ask` locks lines without calling the model.
Anything the arm does (following, sweeping, picking) needs the robot.

### Scene memory

While the laptop tool runs, the vision model lists the objects in view every
15 s in the background (`--scene-interval-s`; a two-photo listing with
`gpt-6-luna` takes about 11-14 s, roughly $0.20 an hour). The memory stores each item by its direction
from the camera and merges repeat sightings. Every 7 s a frame is kept; every 15 s
a listing sends two photos (a kept frame at least 5 s old, and the current
frame). The model says which photos each object is in and only objects in both
are kept, which drops things passing through and one-off misreads; boxes are
for the current frame. Between listings, `box_follower.py` keeps the boxes on
their objects: every 0.5 s it template-matches each object's crop near its
last box (about 25 ms for four objects), and hides a box after about 2 s of
failed matches, until a listing sees the object again. From an unmoved camera,
overlapping boxes are the same object however it's worded; otherwise a similar
label within 6° is. An object of the same kind that wasn't seen in its old
spot is treated as moved, and an object listed twice in one answer is dropped.
Only what the newest listing saw is drawn and used for snapping, so moved
objects never leave a stale box behind; the longer memory still feeds the
relations, questions and decisions. Directions are the reliable part of image geometry, needing only
the lens and the camera's orientation; distances aren't stored on the laptop.
Numbered boxes, the left-to-right order, each item's immediate neighbours ("3
phone is between 2 pen and 4 pen") and whether it is left, ahead or right of
the camera are shown in the bottom-left corner. Items unseen for 30 s are
marked as possibly moved.

Each listing also asks what the person is most likely doing and what they may
want or do next, given earlier activity notes and recent events (what was
pointed at or asked). A desk frame where someone had just asked "where is my
mouse?" and was pointing at it came back as "pointing toward the white
computer mouse, likely showing where it is", with "may pick up or use the white
computer mouse" next. The activity is shown on the fourth status line, printed
when it changes, and fed into the hand decisions and answers.

Type a question in the terminal while it runs, such as "what is between the
mouse and the bottle?" or "what am I doing?". It is answered from the memory's facts in a couple of
seconds, without another image.

When a pointing line locks, the first remembered item it runs into is chosen
at once, with no model call. Only if the line meets no known item is the frame
sent to the model. `--no-scene` turns the memory off.

Box tracking is on hold and off by default; `--track` turns it back on.

### Handing over (decision only)

Hold your hand still in one pose for 2 seconds. Any pose counts except
pointing, which has its own path, and a palm facing down, which is resting
rather than presenting. The palm's direction comes from the wrist and the index
and pinky knuckles, rotated into the camera frame with the hand's pose. A
right hand pointing palm-down read as down, and so did the same frame mirrored
into a left hand. The third status line shows the pose, the palm direction and
the time held. A close-up of the
hand, the full view and the scene memory's facts go to the vision model in one
call (about 4 s), and it decides what you want:

- an empty open palm: give. It picks the remembered item you most likely want,
  and highlights it. The item must fit the hand's shape. The model is asked to
  look closely at the hand: an open palm facing up can only take something
  small or flat, a cylinder grip suggests a bottle, cup or marker about that
  wide, and a pinch suggests something thin. It judges the shape from an
  enlarged close-up rather than from rules over landmarks, and reports what
  the hand seems shaped for. Among fitting items it prefers one you pointed at
  or asked about, then one that fits what you're doing.
- a hand holding an object, or an object resting on the palm: take. It says
  where to put it: back where it was, if it matches a remembered item that has
  gone missing from its spot, else a spot beside a remembered item.
- otherwise, nothing. It is told to prefer this when unsure.

The memory logs what you pointed at and asked about as context. There's one
decision per held-out hand; move your hand away or change its pose for another.
Nothing moves yet. When the arm carries these out, approaching a person's hand
will need slow speeds, stopping short of the hand and, for take, waiting until
the person lets go.

### Steadier hand detection

All tools smooth the 21 hand landmarks over time with One Euro filters (pixel
and metric): strong smoothing while the hand is still, little lag while it
moves. In simulation with MediaPipe-like noise, a still hand's pixel jitter
fell from 2.4 to 0.8 px and the index-finger score's wobble fell fourfold; a
hand moving at 300–1000 px/s lagged by about 6–14 ms. The filters restart when
the hand is lost, so a re-detected hand doesn't blend with the old one.

MediaPipe's thresholds are split: 0.7 to find a new hand, 0.5 to keep tracking
one. A high tracking threshold makes it drop tracking and re-detect from
scratch, and each re-detection makes the landmarks jump. `laptop_pointing.py`
has `--no-smooth`, `--detection-confidence` and `--tracking-confidence` to
compare.

## Agent skills

An agent (a model with tools) decides what to do; the skills do it. Each skill
has a typed input and a structured result, offered in RUA's own tool format, so
the agent sees the skills and RUA's robot tools in one list. The camera loops
send the agent events instead of the agent polling.

| Name | Kind | In | Out |
| --- | --- | --- | --- |
| `context_get` | tool, read only | `fresh` (new listing first, 10-15 s) | items (number, label, side, bearing, age, on screen), activity, likely next, relations, recent events |
| `gesture_detected` | event to the agent | (sent by the camera loop) | `pointing` with the item pointed at, or `hand_held_out` with a hand close-up; both carry the scene context |
| `locate` | tool, read only | `target` | detects the wrist box and returns its table point and image; no PD or motion |
| `look_at` | tool, moves | `target` (item or label from the scene camera) | uses the phone for initial acquisition, aims the wrist, then locks further phone item searches |
| `overview_n_turn` | tool, moves | `direction_deg` (robot frame, + = robot's right), `target`, steps | found, turn, wrist image |
| `track_n_pick_top` | tool, moves | `target`, `grip_height_mm` (optional), `fixed_jaw` | stage reached, grip, gripper opening, held on camera, stage trace |
| `track_n_pick_side` | tool, moves | `target`, `grip_height_mm`, `fixed_jaw` | as above |
| `track_n_drop_top`, `track_n_drop_side` | tool, moves | `target`, `angle_deg`, `drop_height_mm` (unset: placed about 5 mm above the surface after a pick, else 40) | needs something held; finds the target, lowers, opens, lifts away |

The agent chooses top (low, small things) or side (tall upright things), the
grip height and the side for the fixed jaw (which doesn't open), or declines.
Once the item is found in the wrist view, all later searches, dry runs and
refinement use that camera. Phone item-search prompts stay disabled for the
session, even after a miss or lost tracking; the phone can remain a live
preview. A fresh, unchanged wrist sighting can seed the pick dry run directly.

The flow is box detection directly into the chosen top/side pick skill's
normal grasp approach. The preliminary camera-PD centring and raised-watch-pose
wrapper is disconnected. Detection and `locate` are read only. There is no
separate tracking or pose-check tool. Normal grasp hover verification and
pre-grasp alignment remain part of the grasp, along with station motion
protections. A separate locate call is only needed for an explicit find-only
request. The saved grasp settings
are reused unchanged for execution. Python SOP helpers can still request an
explicit dry run and execute its plan separately.

A pick hovers and checks, then chooses how to close from the full measured
height and width. Short objects (height < 1.5 times width) use a centred open
jaw gap, with clearance on both sides (about 68 mm for a 48 mm tape roll).
The tool point accounts for the midpoint of that gap: the tool itself is near
the fixed jaw. The gripper comes in, skips the press and closes until stalled,
letting the moving jaw push the object onto the fixed jaw. Close-up checks
retain the earlier outer width so a view through a ring's hole cannot shrink
the opening to one wall's width.

The close target is already fully shut (`opening = 0`); a firmer squeeze
requires more motor torque. For a registered arm, set `force_fraction` in
its local `gripper.toml`, as described in the
[arm tuning guide](../../../docs/so101-manual-control.md#tune-motion-for-one-registered-arm).
The local setting for arm 5B7B008348 is 0.12 (12% of rated torque, up from 10%);
it applies after a station restart and covers closing and holding after contact.

Tall objects and objects without a measured height keep offset-and-press:
approach beside the fixed jaw, press that jaw against the object, then close.
`rim_wall_mm` explicitly overrides either choice to grip one wall of a wide
hollow object. Both strategies lift 6 cm and check the hold twice: close again
(empty, the gripper closes fully) and check that the object kept its size on
camera. `track_n_pick` (hover only) remains for the SOP's hover step.

On arm 5B7B008348, run picks with `POINT_AND_PICK_JAWS_FLIPPED=1` and preserve
the calibrated roll; see the handoff for why. Centred closing has automated
geometry and execution coverage. A real-arm attempt reached closing but missed;
the gripper reopened and backed out. The wrist stream also switched resolution
during testing; frames and tracking now stay in the calibrated pixel grid.

Run the hardware-free grasp checks from the repository root:

```sh
PYTHONPATH=examples/applications/point-and-pick uv run --project examples/python --no-sync \
  python -m unittest discover -s examples/applications/point-and-pick/tests -v
```

A target is one of `{"item": 3}`, `{"label": "black bottle"}` or
`{"box": [ymin, xmin, ymax, xmax], "camera": "wrist"}`. Scene-camera boxes are
refused until that camera is calibrated to the robot.

Safety, in code rather than in the prompt:
- Detection is read only. There is no preliminary camera-centring stage.
  Pick skills plan and execute locally in one agent call; turn skills and
  explicit Python dry runs expose their plan separately. A plan is single-use, must
  be under 60 s old, for the same skill and target, with the arm unmoved.
- Moves to hover and look poses roll the wrist first, on their own, when the
  roll changes by more than 30 degrees and the tool is high (a combined move
  with a big roll once tripped). Camera turns stay inside the joint limits
  from the URDF.
- Every move is capped at 0.5 rad/s and checked. Tripped, faulted or
  interrupted halts: the remaining calls are skipped and the agent stops.
- The arm runners offer only RUA's `stop` next to the skills. Robot state is
  supplied locally; joint solving and motion guards remain internal.
- Give and take are decisions only; nothing moves toward a person.

Run it:
- `agent_laptop.py`: laptop camera, no robot. Point or hold a hand out still;
  the agent's reply is printed and shown on screen.
- `agent_arm.py`: the arm, typed requests ("what's on the table?", "pick up the
  blue block"). `./run.sh` starts it with the station, both camera views and
  `context_get`. Untested on the arm; tune `point_and_pick/overview_pose.py`
  (the raised, tilted-up pose) first.

## Code layout

| Module | Responsibility |
| --- | --- |
| `calibrate_wrist_camera.py` | Command line: `board`, `capture`, `solve`, `check` |
| `calibrate_scene_camera.py` | Command line: `lens` (board held in front of it), `place` (board on the table, seen by both cameras), `check` (robot axes and a table grid drawn on its view); writes `calibration/<camera>_camera.json` for `agent_arm.py --scene-camera` |
| `point_and_pick/charuco_board.py` | Board definition, printing and detection |
| `point_and_pick/station_frames.py` | Camera frames paired with the still arm's tool pose |
| `point_and_pick/capture_session.py` | Saves and loads captured views |
| `point_and_pick/camera_intrinsics.py` | Lens calibration and point projection |
| `point_and_pick/hand_eye.py` | Camera mount on the tool, with quality measures |
| `point_and_pick/calibration_solve.py` | Session to calibration plus the report |
| `point_and_pick/wrist_camera.py` | Saved calibration; projects world points and casts pixel rays |
| `point_and_pick/rigid_transforms.py` | 4x4 transform helpers (`a_from_b` naming) |
| `track_hand.py` | Step 2 command line: follow your hand |
| `point_and_pick/hand_detector.py` | MediaPipe hand landmarks and palm centre |
| `point_and_pick/landmark_filter.py` | One Euro filters that steady the landmarks |
| `point_and_pick/kinematics.py` | SO-101 forward kinematics from the station's URDF |
| `point_and_pick/camera_aim.py` | Pan and wrist-flex angles that centre a pixel |
| `point_and_pick/state_history.py` | Arm joints at the moment a frame was captured |
| `point_and_pick/motion_predictor.py` | Kalman filter that predicts where the hand is going |
| `point_and_pick/hand_follower.py` | Keeps a hand centred: prediction plus pan/tilt aiming (steps 2 and 3b) |
| `point_to_table.py` | Step 3a command line: point at the table |
| `point_and_pick/pointing.py` | Pointing gesture, 3D finger ray, table intersection |
| `point_and_pick/box_follower.py` | Keeps scene boxes on their objects between listings (template matching); hides lost ones |
| `point_and_pick/pointing_lock.py` | Locks a steady table point or pointing line; `SteadyLineLock` holds it 1.5 s |
| `laptop_pointing.py` | Pointing and object finding on the laptop camera, no robot |
| `point_and_pick/laptop_camera.py` | Laptop camera frames and an estimated lens model |
| `point_and_pick/scene_memory.py` | Remembers items by direction; relations; snaps a pointing line to a known item |
| `point_and_pick/hand_state.py` | Hand pose (open, closed, curled, pointing) and steadiness |
| `point_and_pick/scene_watcher.py` | Background scene listings and question answering on worker threads |
| `point_and_pick/object_tracker.py` | Tracks the boxed object (OpenCV ViT), checked against origin and recent pivots |
| `point_and_pick/pointing_view.py` | Shared frame loop, pointing analysis, overlay and table map |
| `find_target.py` | Step 3b command line: sweep the pointing line and box the object |
| `point_and_pick/look_pose.py` | Chooses a station-checked hover pose that frames the target |
| `point_and_pick/line_sweep.py` | Plans camera stops along a pointing line: turn-to-look, or travel as a fallback |
| `point_and_pick/object_finder.py` | Vision-model box: one marked image, or the first object along a line across photos |
| `point_and_pick/joint_stream.py` | Joint stream with keepalive; always stops on exit |
| `run.sh` | One command: real arm or simulator, views, agent prompt |
| `gui.py` | Unified web GUI (`http://127.0.0.1:8795/`) for both simulator and real SO-101 |
| `point_and_pick/gui_runtime.py`, `gui_server.py`, `gui_static/index.html` | Auto-detecting sim/real GUI runtime, stdlib async HTTP/SSE/MJPEG server, and browser console |
| `agent_arm.py`, `agent_laptop.py` | The agent on the arm (typed requests, `--scene-camera`, `--watch`) or the laptop camera |
| `point_and_pick/skills/` | Skills (`base`), the router joining them with RUA tools, events, the agent loop, `context_get`, arm skills (`arm`, `motion`), picks (`grasp`) |
| `point_and_pick/grasp_pose.py` | Station-checked grasp poses: approach, press, lift; the gripper's measured geometry |
| `point_and_pick/overview_pose.py` | The raised, tilted-up look pose for `overview_n_turn` (first version, to tune) |
| `sim/` | MuJoCo rehearsal: table scene with objects and a scene camera, runner, exact calibrations, `start_sim.sh`, `watch_cameras.py`, `replay_contacts.py` (what a recorded move touched) |
| `sop/` | The bring-up procedure's scripts (see SOP.md) |

Calibration files are per arm and stay out of Git (see `.gitignore`).
