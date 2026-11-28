# SOP: bring up and verify Point and Pick on the SO-101

Standard operating procedure for the first sessions with the arm after the
laptop-only work: verify the arm, the calibration and every skill, in an order
where each step relies on the one before. Every step has a script.

| | |
| --- | --- |
| Scope | Physical SO-101 with the Sonix wrist camera, the RUA station, the Point and Pick skills |
| Scripts | `sop/start_station.sh`, `sop/sop.sh <step>` (all steps), `sop/sop.sh all` (guided run) |
| Records | `runs/sop/<date>/log.jsonl`, images, `report.md` (git-ignored) |
| Time | About 60-90 minutes the first time |

## 1. Safety

Read before every session.

**Hazards:** a powered arm moves suddenly and can pinch; cables can snag; a
held pose drops when torque turns off.

**Rules** (from the repo's `CLAUDE.md`):
1. Keep a stop within reach: **Ctrl+C** in the running script (it stops the arm
   and offers torque off), or `station.arm(name).stop()`, which needs no lease.
2. **Clear the table** of hands, cables and fragile things within reach of the
   arm before any moving step.
3. **Read the plan before typing `y`.** Every moving step plans first (nothing
   moves), prints the plan and moves only on `y`.
4. Moves are capped at **0.5 rad/s**. Never raise this to save time.
5. **Tripped, faulted or interrupted means stop.** Look at the arm and the
   printed reason. Never rerun a step blind (see section 6).
6. **Support the arm before torque off.** It drops when torque goes.
7. Never test motion with a hand near the tool. Hand-overs are decisions only.
8. Calibration files, arm profiles and recordings stay out of commits
   (`runs/`, `calibration/` and `models/` are git-ignored).

## 2. Before you start

**Hardware**
- [ ] SO-101 on its base, on a clear table, powered and connected by USB.
- [ ] Sonix wrist camera on the gripper, connected (`ls /dev/v4l/by-id/`).
- [ ] A tape measure or ruler, and 2-3 graspable objects (bottle, mouse, cup).

**Software** (already set up on this machine; on a new machine see the folder
README and `docs/install-from-source.md`)
- [ ] Release station built (`sop/start_station.sh` builds it if missing;
      needs clang-21 and mold).
- [ ] `OPENAI_API_KEY` in your environment or `.env`.
- [ ] Wrist calibration at `calibration/wrist_camera.json`.

## 3. Procedure

Run the steps in order. For each one: **why** it comes here, the
**command**, what **pass** looks like, and what to do if it **fails**.
`sop/sop.sh all --label "black water bottle"` walks through steps 1-7 and
writes the report; the steps can also be run one by one as below.

### Step 0: start the station

- **Why:** the release build with local cameras gives about 26 ms camera lag,
  against about 660 ms for the dev build with LiveKit. The skills pair camera
  frames with arm poses, so lag becomes position error.
- **Command** (own terminal, leave running): `sop/start_station.sh`
- **Pass:** the station logs that it is serving; no camera errors.
- **If it fails:** wrist camera not found: plug it in, or set
  `WRIST_CAMERA=/dev/v4l/by-id/...`. Build errors: `sop/start_station.sh --rebuild`.

### Step 1: preflight (read-only)

- **Why:** catches setup problems (keys, files, station, a stale camera, an
  active trip) before anything is powered.
- **Command:** `sop/sop.sh preflight`
- **Pass:** every line `PASS`; the camera lag under 0.25 s; `joint_signs`
  printed (all `1` on this arm after the fix).
- **If it fails:** fix what the failing line names. Station unreachable: check
  step 0. Signs other than all `1` after a recent `so101 setup`: don't move the
  arm; see step 2.

### Step 2: direction check (arm unpowered)

- **Why:** every skill works out directions in Cartesian coordinates, and this
  arm once came out of `so101 setup` mirrored on shoulder pan and wrist roll.
  A mirrored axis sends the arm the wrong way, including in `overview_n_turn`.
- **Command:** `sop/sop.sh direction`. Stand behind the robot, hold the arm
  near straight ahead, press Enter, then push it slowly to the **robot's left**.
- **Pass:** `tool_y_change_mm` is positive ("robot's left reads +Y").
- **If it fails:** stop. Fix `joint_signs` (and offsets) in the arm's
  `setup.toml` under `~/.config/rua/so101-arm-configs/arms/<serial>/`, restart
  the station, and repeat steps 1-2. Don't continue with a mirrored arm.

### Step 3: wrist-camera calibration check

- **Why:** `locate` turns a box in the image into a table point through this
  calibration. The mount fit was rough (about 16 mm) and the roll zero may be
  half a turn off; errors here become grasp errors later.
- **Command:** `sop/sop.sh calibration` (opens a window; Q to close, then
  answer y/n).
- **Pass:** the drawn tool point sits on the real gripper tip in several poses.
- **If it fails:** recalibrate with
  `calibrate_wrist_camera.py capture --camera wrist --board-on-screen --auto`,
  then repeat this step.

### Step 4: pointing sweep (never run end to end before)

- **Why:** the only motion code not yet run on hardware. It checks the gaze
  sweep, the vision-model call and the return to your hand on its own, before
  the agent is added on top.
- **Command:** `sop/sop.sh sweep`. First a dry run (point at an object; it plans
  without moving), then, if you type `y`, the live sweep.
- **Pass:** the dry run locks the line and plans stops; live, the arm looks
  along the line, boxes the object you pointed at, and returns to your hand.
- **If it fails:** note what it printed; a trip means section 6.

### Step 5: tune the overview pose

- **Why:** `point_and_pick/overview_pose.py` (wrist raised, tilted up, turned)
  is a first guess; only the real arm shows what's reachable and what the camera
  sees. This also checks physically that **+ = robot's right**.
- **Command:** `sop/sop.sh overview` (default 30 degrees; `--degrees 20` for
  smaller). It plans and runs a right turn, then a left turn; you confirm each.
- **Pass:** each plan step is `within_tolerance: true`; it turns the way you
  were told; the wrist image shows a raised, slightly upward view.
- **If it fails:**
  - No reachable pose, or `within_tolerance: false`: edit `POSITIONS_M`
    (distance and height) or `TILT_UP_DEG` at the top of `overview_pose.py`
    and rerun.
  - Turned the wrong way: stop; go back to step 2.

### Step 6: locate accuracy

- **Why:** sets the grasp's error budget. Within about 20 mm, the planned
  hover-then-centre approach can close the gap; much worse means fixing the
  calibration first.
- **Command:** `sop/sop.sh locate --label "black water bottle"`. Put the object
  in the wrist view, measure where its base touches the table from the robot
  base, the station's world origin (**x forward, y to the robot's left**, mm), press Enter, type `x,y`.
  Repeat at 3-4 spots.
- **Pass:** error within 20 mm at each spot.
- **If it fails:** repeat step 3 (or recalibrate), then this step.

### Step 7: track_n_pick to the hover pose

- **Why:** proves the whole loop the grasp will build on: find, plan, move,
  look again, check against the plan, report.
- **Command:** `sop/sop.sh hover --label "black water bottle"`. You are asked to
  place the object near, far, left and right in turn; each is planned, shown,
  and run on `y`.
- **Pass:** `stage_reached: hover_verified` at each spot.
- **If it fails:**
  - "view doesn't match the plan" or "not in view after hovering": note the
    spot; usually calibration (step 3) or a hover pose seeing the object at the
    image edge.
  - "no reachable hover pose": the spot is outside reach; note it.

### Step 8: report

- **Command:** `sop/sop.sh report`
- **Result:** `runs/sop/<date>/report.md`, with every result and the mean and
  worst locate error. Send it with the images beside it.

## 3a. Rehearse in the simulator (no arm needed)

MuJoCo runs the same arm model behind the same station and checks, with a wrist
camera on the gripper, a fixed scene camera across the table, and five objects
(green bottle, red cylinder, blue block, white ball; a yellow tin off to the
robot's left). Use it to tune the overview pose and to practise steps 5-7.

1. Terminal 1: `sim/start_sim.sh`. It starts the station and MuJoCo and writes
   exact calibrations (`calibration/sim_wrist_camera.json`,
   `calibration/sim_scene_camera.json`). Leave it running. A MuJoCo window
   shows the arm and table (mouse: left-drag rotates, right-drag pans, scroll
   zooms; double-click an object, then Ctrl+right-drag pushes it). Closing the
   window leaves the sim running; `SIM_HEADLESS=1` skips it.
   `sim/start_sim.sh --watch` also opens the scene and wrist cameras side by
   side with the trackers (scene listings, box follower, hand detection);
   `--watch --no-scene` skips the vision-model calls (~$0.20/h per camera).
   Typed questions are answered from the scene camera's memory.
2. Terminal 2:
   ```sh
   export POINT_AND_PICK_CAMERA=sim_wrist
   export POINT_AND_PICK_CALIBRATION=calibration/sim_wrist_camera.json
   sop/sop.sh preflight
   sop/sop.sh overview
   sop/sop.sh locate --label "green bottle"
   sop/sop.sh hover --label "green bottle"
   ```
   Results go to `runs/sop/<date>-sim/`, apart from the arm's.

| Works in the sim | Needs the real arm |
| --- | --- |
| preflight, overview, locate, hover, `agent_arm.py` | direction (push by hand), calibration check, sweep (needs a real hand) |

Notes:
- **Ground truth:** the sim writes every object's true position (mm, robot
  frame, then its turn in degrees) to `/tmp/point-and-pick-sim/objects.json`
  about once a second; type the x, y when `locate` asks for your measurement.
- **Answer `k` (keep holding) at the torque-off prompt.** With torque off, the
  simulated arm falls onto the table and pushes objects, just as a real arm would.
- **What did the arm touch?** After a move that tripped or pushed something,
  replay it (from the repo root, with the sim's work directory):
  ```sh
  uv run --project examples/mujoco_sim --no-sync python \
      examples/applications/point-and-pick/sim/replay_contacts.py \
      /tmp/point-and-pick-sim --last 30 --objects start
  ```
  It poses the model at every 20 ms sample of the station's controller trace
  and lists each contact (part, object, time, depth, the tool point then),
  plus effort peaks and the largest following lag. Objects stay where you put
  them (`start` = the scene file, default = where they are now), so a push
  shows as growing depth. The trace has no gripper opening: pass `--gripper`.
- Call the red object "red cylinder": the vision model won't accept "mug" for
  a plain cylinder.
- Measured on 2026-11-28: `locate` 10 mm mean, 16 mm worst (8 views); `hover`
  verified on the bottle; the overview pose turned the right way both sides
  but planned only approximately (`within_tolerance: false`) and looked over
  the nearby objects, so tune `POSITIONS_M` / `TILT_UP_DEG` here first.

## 4. After the steps: the agent

Once steps 1-7 pass, the same skills can be driven by the agent:
`agent_arm.py`, then type requests such as "look to the left for a cup" or
"pick up the black bottle". The agent goes through the same dry-run gate
(a move needs a fresh, single-use plan) and stops on any trip.

`--scene-camera` gives the agent `context_get` (the items on the table by
number, label and side, and what the person seems to be doing), from a scene
camera: `sim_scene` in the simulator (or `export
POINT_AND_PICK_SCENE_CAMERA=sim_scene`), a local device such as `/dev/video0`
on the bench. Then "what's on the table?" and "pick item 2" work. Only the
wrist camera steers the arm: an item is found again in the wrist view by name,
because the scene camera is not calibrated to the robot.

## 5. Ending a session

1. Let the script finish, or press Ctrl+C.
2. When asked, **support the arm**, then press Enter for torque off (or `k` to
   keep it holding).
3. Stop the station (Ctrl+C in its terminal).
4. `sop/sop.sh report`, and keep `runs/sop/<date>/`.

## 6. Abort and recovery

| Situation | Do |
| --- | --- |
| Anything unexpected moving | Ctrl+C now; the script stops the arm |
| `HALTED`, tripped, faulted, interrupted | Don't rerun. Look at the arm (collision, cable, overload) and the printed reason. Clear the cause, put the arm in an open pose, then restart the step |
| Station refuses to plan from the current pose | The folded rest pose counts as self-collision: move the arm to an open pose by hand (torque off), then retry |
| Stream refused near a joint limit | The arm may rest just outside its limits: move it inwards by hand and retry |
| Arm left powered after a crash | Run any step and answer the torque-off prompt, or support the arm and disable it from the station |

## 7. Records

Each step appends to `runs/sop/<date>/log.jsonl` (time, step, PASS/FAIL/note,
details) and saves its wrist images beside it. Bring back for the next stage:

1. Steps 2 and 5: did directions match?
2. The overview-pose numbers you settled on (or the plan tables if none worked).
3. Step 6 locate errors in mm.
4. Step 7 result at each spot, with any error text.
5. Anything the station refused, word for word.

That is what the next stage (centring with the wrist camera, slow descent,
grip, and the camera check after lifting) needs.

## Quick reference

| Step | Command | Moves? |
| --- | --- | --- |
| 0 Station | `sop/start_station.sh` (sim: `sim/start_sim.sh`) | no |
| 1 Preflight | `sop/sop.sh preflight` | no |
| 2 Direction | `sop/sop.sh direction` | no (you push it) |
| 3 Calibration | `sop/sop.sh calibration` | no |
| 4 Sweep | `sop/sop.sh sweep` | yes, after a dry run |
| 5 Overview | `sop/sop.sh overview` | yes, after a plan and `y` |
| 6 Locate | `sop/sop.sh locate --label "..."` | no (powered, holding) |
| 7 Hover | `sop/sop.sh hover --label "..."` | yes, after a plan and `y` |
| 8 Report | `sop/sop.sh report` | no |
| All | `sop/sop.sh all --label "..."` | as above, asks before each |
