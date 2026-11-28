#!/usr/bin/env bash
# Point and Pick in one command: station (real arm or simulator), the scene and
# wrist cameras in one window, and the agent's prompt in this terminal.
#
# Usage:  ./run.sh            real arm if it is plugged in (its USB serial and the
#                             wrist camera are present), otherwise the simulator
#         ./run.sh --sim      the simulator, even with the arm plugged in
#         ./run.sh --real     the real arm (fails if it isn't found)
#         ./run.sh --sim -- --agent-model gpt-6-luna   (after --: agent_arm.py options)
#
# Real arm: the station starts with the wrist camera; the laptop's built-in
# camera is the scene camera (SCENE_CAMERA=/dev/... to choose another). You
# confirm before the agent gets the arm, because it moves it by itself (dry run
# first, 0.5 rad/s, stops on any trip).
# Simulator: sim/start_sim.sh (MuJoCo window too; SIM_HEADLESS=1 hides it).
# Logs: runs/run/. Quit with Ctrl+C at the prompt; everything it started stops.
set -euo pipefail

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$APP/../../.." && pwd)"
# Where the station reads arm calibrations (its default; `so101 setup` saves here).
REGISTRY="${RUA_ARM_REGISTRY:-${SO101_SETUP_DIRECTORY:-${XDG_CONFIG_HOME:-$HOME/.config}/so101-setup}/arms}"
WRIST_CAMERA="${WRIST_CAMERA:-/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0}"
LOGS="$APP/runs/run"
mkdir -p "$LOGS"

mode=auto
agent_args=()
while (($#)); do
    case "$1" in
        --sim) mode=sim ;;
        --real) mode=real ;;
        --) shift; agent_args=("$@"); break ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done

arm_serial() {  # the first plugged-in USB serial device that is a registered arm
    local device serial
    for device in /dev/serial/by-id/*; do
        [[ -e "$device" ]] || continue
        for serial in "$REGISTRY"/*/; do
            serial="$(basename "$serial")"
            [[ "$device" == *"$serial"* ]] && { echo "$serial"; return 0; }
        done
    done
    return 1
}

if [[ "$mode" != sim ]]; then
    if serial="$(arm_serial)" && [[ -e "$WRIST_CAMERA" ]]; then
        mode=real
    elif [[ "$mode" == real ]]; then
        echo "--real, but the arm isn't ready:" >&2
        arm_serial >/dev/null || echo "  no registered SO-101 on USB (/dev/serial/by-id/)" >&2
        [[ -e "$WRIST_CAMERA" ]] || echo "  no wrist camera at $WRIST_CAMERA (set WRIST_CAMERA)" >&2
        exit 1
    else
        mode=sim
    fi
fi

if curl -s --max-time 1 http://127.0.0.1:8792/state >/dev/null 2>&1; then
    echo "A station is already running on port 8792; stop it first." >&2
    exit 1
fi

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
    echo "Stopped the station."
}
trap cleanup EXIT INT TERM

wait_for() {  # seconds, what, command...
    local deadline=$((SECONDS + $1)) what=$2
    shift 2
    until "$@" >/dev/null 2>&1; do
        if ((SECONDS > deadline)); then
            echo "Timed out waiting for $what. See $LOGS/." >&2
            exit 1
        fi
        for pid in "${pids[@]}"; do
            kill -0 "$pid" 2>/dev/null || { echo "The station exited. See $LOGS/." >&2; exit 1; }
        done
        sleep 0.5
    done
}

if [[ "$mode" == real ]]; then
    calibration="$APP/calibration/wrist_camera.json"
    [[ -f "$calibration" ]] || {
        echo "No wrist calibration at $calibration (see the README, calibration)." >&2
        exit 1
    }
    scene="${SCENE_CAMERA:-$(ls /dev/v4l/by-id/*Integrated*video-index0 2>/dev/null | head -1)}"
    echo "Real arm $serial with wrist camera $WRIST_CAMERA."
    echo "Starting the station (log: $LOGS/station.log)..."
    # Own session: Ctrl+C reaches only the agent, which stops the arm first;
    # the station is stopped after it, on the way out.
    WRIST_CAMERA="$WRIST_CAMERA" setsid "$APP/sop/start_station.sh" \
        >"$LOGS/station.log" 2>&1 </dev/null &
    pids+=($!)
    wait_for 300 "the station" curl -s --max-time 1 http://127.0.0.1:8792/state
    camera=wrist
    cat <<EOF

  REAL ARM. The agent moves it by itself when you ask (dry run first, at most
  0.5 rad/s, stops on any trip). Clear the table of hands, cables and anything
  fragile. Ctrl+C stops the arm at any time.

EOF
    read -r -p "Press Enter to start, or Ctrl+C to cancel: "
else
    echo "Simulator (no arm plugged in, or --sim). Log: $LOGS/sim.log"
    SIM_WORK="${SIM_WORK:-/tmp/point-and-pick-sim}" setsid "$APP/sim/start_sim.sh" \
        >"$LOGS/sim.log" 2>&1 </dev/null &
    pids+=($!)
    wait_for 300 "the simulator" grep -q "Simulated arm ready" "$LOGS/sim.log"
    calibration="$APP/calibration/sim_wrist_camera.json"
    camera=sim_wrist
    scene="${SCENE_CAMERA:-sim_scene}"
fi

scene_args=()
if [[ -n "$scene" ]]; then
    scene_args=(--scene-camera "$scene")
else
    echo "No scene camera found: running without context_get."
fi
cd "$APP"
uv run --project "$REPO/examples/python" --no-sync python agent_arm.py \
    --camera "$camera" --calibration "$calibration" --watch \
    "${scene_args[@]}" "${agent_args[@]}" || true
