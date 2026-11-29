#!/usr/bin/env bash
# Start a simulated SO-101 for Point and Pick: station + MuJoCo + exact calibrations.
#
# The simulated arm has the real arm's model and the same station checks, a
# wrist camera on the gripper, a fixed scene camera across the table, and
# objects on the table. Then run the SOP or the agent against it, in another
# terminal, with the two exports this script prints.
#
# Usage:  sim/start_sim.sh            (Ctrl+C stops the station and MuJoCo)
#         sim/start_sim.sh --watch    also shows the scene and wrist cameras side
#                                     by side with the trackers (scene listings
#                                     use the vision model, ~$0.20/h per camera)
#         sim/start_sim.sh --watch --no-scene   the same without model calls
#         SIM_WORK=/some/dir sim/start_sim.sh
#         SIM_HEADLESS=1 sim/start_sim.sh   (no MuJoCo window)
#         SIM_PORT=8892 SIM_WORK=/tmp/sim2 sim/start_sim.sh   a second sim beside
#                     another station (then HEBBIAN_STATION_URL=http://127.0.0.1:8892)
# The MuJoCo window opens when there is a display; closing it leaves the sim
# running (cameras and arm keep working).
# Rendering uses EGL (GPU, no window) unless MUJOCO_GL says otherwise; the
# fixture's own default, OSMesa, needs libOSMesa installed.
set -euo pipefail

watch=0
watch_args=()
for arg in "$@"; do
    case "$arg" in
        --watch) watch=1 ;;
        --no-scene) watch_args+=(--no-scene) ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done
if [[ "$(uname -s)" != "Darwin" ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$APP/../../.." && pwd)"
WORK="${SIM_WORK:-/tmp/point-and-pick-sim}"
PORT="${SIM_PORT:-8792}"
MEDIA_PORT="${SIM_MEDIA_PORT:-$((PORT - 11))}"
export HEBBIAN_STATION_URL="http://127.0.0.1:$PORT"
BINARY="$REPO/target/release/hebbian-rua-server"
FIXTURE="$REPO/examples/mujoco_sim"

if [[ ! -x "$BINARY" ]]; then
    echo "Building the station (release; needs clang-21 and mold)..."
    (cd "$REPO" && CC=clang-21 CXX=clang++-21 cargo build --release --locked \
        -p hebbian-rua-server -p livekit-cameras)
fi
if [[ ! -d "$FIXTURE/.venv" ]]; then
    uv sync --project "$FIXTURE" --locked
fi

if curl -s --max-time 1 "$HEBBIAN_STATION_URL/state" >/dev/null 2>&1; then
    echo "A station is already answering on port $PORT. Stop it first" >&2
    echo "(a station that is still shutting down can delete this run's files)." >&2
    exit 1
fi
if ((${#WORK} > 60)); then  # sockets in it need paths under ~108 characters
    echo "SIM_WORK is too long for its sockets; use a short path such as /tmp/sim2" >&2
    exit 1
fi
rm -rf "$WORK" && mkdir -p "$WORK"
pids=()
cleanup() {
    for pid in ${pids[@]+"${pids[@]}"}; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
    echo "Stopped the simulated station and MuJoCo."
}
trap cleanup EXIT INT TERM

wait_for_log() {  # file, text, seconds
    local deadline=$((SECONDS + $3))
    until grep -q "$2" "$1" 2>/dev/null; do
        if ((SECONDS > deadline)); then
            echo "Timed out waiting for '$2'. Last lines of $1:" >&2
            tail -20 "$1" >&2
            exit 1
        fi
        sleep 0.5
    done
}

echo "Starting the simulated station (log: $WORK/station.log)..."
# From the work directory, so the station's controller traces land there too.
(cd "$WORK" && exec "$BINARY" serve --no-recording --local-only-no-remote-cameras \
    --profile "$FIXTURE/profiles/single.toml" --work-directory "$WORK" \
    --http-address "127.0.0.1:$PORT" --media-address "127.0.0.1:$MEDIA_PORT" \
    --simulator-connect-seconds 120) >"$WORK/station.log" 2>&1 &
pids+=($!)
wait_for_log "$WORK/station.log" "Simulator plant sockets are ready" 90
for _ in $(seq 1 40); do [[ -f "$WORK/.simulator-arms.json" ]] && break; sleep 0.25; done

viewer=()
if [[ -z "${SIM_HEADLESS:-}" && ( -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ) ]]; then
    viewer=(--viewer)
    # GLFW's Wayland windows get no title bar on GNOME; XWayland's do.
    if [[ -n "${DISPLAY:-}" ]]; then
        export PYGLFW_LIBRARY_VARIANT="${PYGLFW_LIBRARY_VARIANT:-x11}"
    fi
fi
scene_args=()
if [[ -n "${SIM_SCENE_XML:-}" ]]; then
    scene_args=(--scene-xml "$SIM_SCENE_XML")
fi
echo "Starting MuJoCo with the table scene ${viewer:+and its window }(log: $WORK/mujoco.log)..."
(cd "$REPO" && uv run --project "$FIXTURE" --no-sync python \
    "$APP/sim/run_sim.py" --socket-directory "$WORK" ${scene_args[@]+"${scene_args[@]}"} ${viewer[@]+"${viewer[@]}"}) >"$WORK/mujoco.log" 2>&1 &
pids+=($!)

if [[ -z "${SIM_SKIP_CALIBRATION:-}" ]]; then
    echo "Writing exact calibrations for the simulated cameras..."
    (cd "$REPO" && uv run --project "$FIXTURE" --no-sync python \
        "$APP/sim/make_sim_calibration.py" "$WORK")
fi

cat <<EOF

Simulated arm ready. Cameras: sim_wrist, sim_scene, sim_overview
(check with: cargo run --locked -p hebbian-rua-cli -- camera list).
In another terminal, from $APP:
$( [[ "$PORT" != 8792 ]] && echo "
  export HEBBIAN_STATION_URL=$HEBBIAN_STATION_URL" )
  export POINT_AND_PICK_CAMERA=sim_wrist
  export POINT_AND_PICK_CALIBRATION=calibration/sim_wrist_camera.json
  export POINT_AND_PICK_SCENE_CAMERA=sim_scene     (context_get in agent_arm.py)
  sop/sop.sh preflight
  sop/sop.sh overview
  sop/sop.sh locate --label "red cylinder"
  sop/sop.sh hover --label "green bottle"
  python agent_arm.py          (camera and calibration from the exports)

Ctrl+C here stops the simulation.
EOF
if ((watch)); then
    echo "Opening the camera window (Q in it closes it; the sim keeps running)..."
    (cd "$APP" && uv run --project "$REPO/examples/python" --no-sync python \
        sim/watch_cameras.py ${watch_args[@]+"${watch_args[@]}"}) || true
    echo "Camera window closed. The sim is still running; Ctrl+C stops it."
fi
wait
