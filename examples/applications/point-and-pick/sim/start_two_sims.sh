#!/usr/bin/env bash
# Launch TWO independent MuJoCo simulator stations AND TWO peered gui.py consoles
# on separate ports for testing multi-robot peer coordination on one machine:
#
#   arm-a: station http://127.0.0.1:8792 (table_scene_arm_a.xml — has red_block)
#          GUI     http://127.0.0.1:8795/
#   arm-b: station http://127.0.0.1:8892 (table_scene_arm_b.xml — NO red_block)
#          GUI     http://127.0.0.1:8796/
#
# Usage:
#   sim/start_two_sims.sh
#   sim/start_two_sims.sh --no-browser
#   sim/start_two_sims.sh --unpaired   (no --peer flags: pair them in the Setup tab)
#   SIM_HEADLESS=0 sim/start_two_sims.sh   (open MuJoCo viewers when supported)
#
# Ctrl+C stops both GUIs and both MuJoCo simulator stations.
set -euo pipefail

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$APP/../../.." && pwd)"

SIM_A_PORT="${SIM_A_PORT:-8792}"
SIM_B_PORT="${SIM_B_PORT:-8892}"
GUI_A_PORT="${GUI_A_PORT:-8795}"
GUI_B_PORT="${GUI_B_PORT:-8796}"
SIM_A_WORK="${SIM_A_WORK:-/tmp/pnp-sim-a}"
SIM_B_WORK="${SIM_B_WORK:-/tmp/pnp-sim-b}"
SCENE_A="${SIM_A_SCENE_XML:-$APP/sim/table_scene_arm_a.xml}"
SCENE_B="${SIM_B_SCENE_XML:-$APP/sim/table_scene_arm_b.xml}"

browser_a=()
browser_b=(--no-browser)
peer_a=(--peer "http://127.0.0.1:$GUI_B_PORT")
peer_b=(--peer "http://127.0.0.1:$GUI_A_PORT")
for arg in "$@"; do
    case "$arg" in
        --no-browser) browser_a=(--no-browser) ;;
        --unpaired) peer_a=(); peer_b=() ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
    esac
done

export SIM_HEADLESS="${SIM_HEADLESS:-1}"

pids=()
kill_tree() {  # children first, so a killed `uv run` can't orphan its python
    local child
    for child in $(pgrep -P "$1" 2>/dev/null); do
        kill_tree "$child"
    done
    kill "$1" 2>/dev/null || true
}
cleanup() {
    trap - EXIT INT TERM
    echo ""
    echo "Stopping both Point & Pick GUIs and MuJoCo simulators..."
    for pid in ${pids[@]+"${pids[@]}"}; do
        kill_tree "$pid"
    done
    wait 2>/dev/null || true
    echo "Stopped cleanly."
}
trap cleanup EXIT INT TERM

wait_for_http() {
    local url="$1"
    local label="$2"
    local deadline=$((SECONDS + 180))
    until curl -s --max-time 1 "$url" >/dev/null 2>&1; do
        if ((SECONDS > deadline)); then
            echo "Timed out waiting for $label at $url" >&2
            exit 1
        fi
        sleep 0.5
    done
}

echo "Starting Sim A (port $SIM_A_PORT, scene: $(basename "$SCENE_A"))..."
SIM_PORT="$SIM_A_PORT" SIM_WORK="$SIM_A_WORK" SIM_SCENE_XML="$SCENE_A" \
    "$APP/sim/start_sim.sh" >"$SIM_A_WORK.launcher.log" 2>&1 &
pids+=($!)
wait_for_http "http://127.0.0.1:$SIM_A_PORT/state" "Sim A station"

echo "Starting Sim B (port $SIM_B_PORT, scene: $(basename "$SCENE_B"))..."
SIM_PORT="$SIM_B_PORT" SIM_WORK="$SIM_B_WORK" SIM_SCENE_XML="$SCENE_B" \
    SIM_SKIP_CALIBRATION=1 \
    "$APP/sim/start_sim.sh" >"$SIM_B_WORK.launcher.log" 2>&1 &
pids+=($!)
wait_for_http "http://127.0.0.1:$SIM_B_PORT/state" "Sim B station"

echo "Starting GUI A (arm-a on http://127.0.0.1:$GUI_A_PORT)..."
uv run --project "$REPO/examples/python" --no-sync python "$APP/gui.py" \
    --mode attach \
    --name arm-a \
    --host 127.0.0.1 \
    --port "$GUI_A_PORT" \
    --station-url "http://127.0.0.1:$SIM_A_PORT" \
    ${peer_a[@]+"${peer_a[@]}"} \
    ${browser_a[@]+"${browser_a[@]}"} &
pids+=($!)

echo "Starting GUI B (arm-b on http://127.0.0.1:$GUI_B_PORT)..."
uv run --project "$REPO/examples/python" --no-sync python "$APP/gui.py" \
    --mode attach \
    --name arm-b \
    --host 127.0.0.1 \
    --port "$GUI_B_PORT" \
    --station-url "http://127.0.0.1:$SIM_B_PORT" \
    ${peer_b[@]+"${peer_b[@]}"} \
    ${browser_b[@]+"${browser_b[@]}"} &
pids+=($!)

wait_for_http "http://127.0.0.1:$GUI_A_PORT/api/peer/info" "GUI A"
wait_for_http "http://127.0.0.1:$GUI_B_PORT/api/peer/info" "GUI B"

cat <<EOF

Two MuJoCo simulators and two peered GUIs are running:
  arm-a (has red_block):  http://127.0.0.1:$GUI_A_PORT/   (station :$SIM_A_PORT)
  arm-b (no red_block):   http://127.0.0.1:$GUI_B_PORT/   (station :$SIM_B_PORT)

Try opening http://127.0.0.1:$GUI_B_PORT/ and asking:
  "Pick up the red block"
arm-b should inspect both wrist views, leave itself still, and delegate to arm-a.
Press Ctrl+C here to stop everything.
EOF

wait
