#!/usr/bin/env bash
# Full demo: local-only station (fast wired wrist camera), live window, demo.py (which shows the
# iPhone QR invite and receives the phone over LiveKit directly).
#
#   ./demo.sh
#
# Before running: arm plugged in and resting in an OPEN pose (gripper on the table ~20 cm out,
# not folded: the station can't plan out of the folded rest pose), wrist camera plugged in,
# phone on a stand across the table facing the robot. Type commands in this terminal.
# Quit with "quit" or Ctrl+C: the station then returns the arm to its start pose and turns torque off.
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${DEMO_ENV:-$APP/../../../../rua-hackathon-main/.env}"
LOGS="$APP/runs/demo"
mkdir -p "$LOGS"
export PYTHONPATH="$APP${PYTHONPATH:+:$PYTHONPATH}"
UV=(uv run --no-project -q --with hebbian-rua==0.1.11 --with opencv-python-headless --with openai --with mediapipe --with scipy --with livekit --with livekit-api --with "qrcode[pil]")

if [[ -f "$ENV_FILE" ]]; then
    # macOS bash 3.2 ignores `source <(...)`, so read the keys line by line
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        if [[ "$line" =~ ^(LIVEKIT_URL|LIVEKIT_API_KEY|LIVEKIT_API_SECRET|OPENAI_API_KEY|GEMINI_API_KEY)=(.*)$ ]]; then
            value="${BASH_REMATCH[2]}"
            value="${value#"${value%%[![:space:]]*}"}"; value="${value%"${value##*[![:space:]]}"}"  # trim spaces (the .env has "KEY= value")
            value="${value%\"}"; value="${value#\"}"; value="${value%\'}"; value="${value#\'}"
            export "${BASH_REMATCH[1]}=$value"
        fi
    done <"$ENV_FILE"
fi
[[ -n "${LIVEKIT_URL:-}" ]] || echo "warning: no LIVEKIT_URL in $ENV_FILE; the iPhone can't join" >&2

# Git-ignored files a fresh checkout lacks: fetch the hand model, insist on the camera calibration.
if [[ ! -f "$APP/models/hand_landmarker.task" ]]; then
    echo "downloading the MediaPipe hand model..."
    mkdir -p "$APP/models"
    curl -sL -o "$APP/models/hand_landmarker.task" \
        https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
fi
if [[ ! -f "$APP/calibration/wrist_camera.json" ]]; then
    echo "missing $APP/calibration/wrist_camera.json (wrist camera calibration; see DEMO_HANDOFF.md)" >&2
    exit 1
fi

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
    echo "demo stopped (station shut down: arm back to its start pose, torque off)"
}
trap cleanup EXIT

cd "${TMPDIR:-/tmp}"  # the repo's uv settings pin packages older than 0.1.11
if curl -s --max-time 1 http://127.0.0.1:8792/state >/dev/null 2>&1; then
    echo "using the station that is already running (it should be local-only: the demo receives the iPhone itself)"
else
    echo "starting the station (log: $LOGS/station.log)..."
    uvx --from hebbian-rua==0.1.11 rua serve \
        --profile-directory "$HOME/.config/rua/station-5B7B008348/profiles" \
        --so101-config-directory "$HOME/.config/rua/so101-arm-configs" \
        --so101-serial 5B7B008348 --local-only-no-remote-cameras >"$LOGS/station.log" 2>&1 &
    pids+=($!)
    for _ in $(seq 1 120); do
        curl -s --max-time 1 http://127.0.0.1:8792/state | grep -q '"mode"' && break
        kill -0 "${pids[0]}" 2>/dev/null || { echo "station exited; see $LOGS/station.log" >&2; tail -5 "$LOGS/station.log" >&2; exit 1; }
        sleep 1
    done
fi

# The iPhone invite (QR code) is created by demo.py, which receives the phone over LiveKit itself.

uv run --no-project -q --with opencv-python python "$APP/live_view.py" >"$LOGS/viewer.log" 2>&1 &
pids+=($!)

"${UV[@]}" python -u "$APP/demo.py" 2>&1 | tee "$LOGS/demo.log" | grep --line-buffered -vE '^(INFO|W0000|I0000|WARNING)|libwebrtc'
