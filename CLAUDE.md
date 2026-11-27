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
