#!/usr/bin/env bash
# SOP step 0: start the RUA station for Point and Pick, low-latency setup.
#
# Release build + local cameras only: 26 ms camera lag at 20 fps, against
# ~660 ms at 4 fps with the dev build and LiveKit. The skills pair camera
# frames with arm poses, so lag matters. Recording is off (no FFmpeg needed).
#
# Usage:  sop/start_station.sh            (builds first if the binary is missing)
#         WRIST_CAMERA=/dev/v4l/by-id/... sop/start_station.sh
#         sop/start_station.sh --rebuild
#         sop/start_station.sh --phone   LiveKit mode, so a phone can join as the
#                     scene camera (cargo run -p hebbian-rua-cli -- phone-invite scene).
#                     Wrist snapshots still come directly from USB capture;
#                     the phone uses the room. Needs LIVEKIT_* in .env.
# Leave it running in its own terminal; Ctrl+C stops the station.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
# macOS without a cargo build (e.g. the hackathon MacBook): run the published wheel's
# station instead. The wrist camera is picked from the arm registry's camera selector (no
# /dev/v4l on macOS). Override the folders with RUA_SO101_CONFIG_DIR / RUA_PROFILE_DIR.
if [[ "$(uname)" == "Darwin" && ! -x "$REPO/target/release/hebbian-rua-server" ]] && command -v uvx >/dev/null; then
    config_dir="${RUA_SO101_CONFIG_DIR:-}"
    [[ -z "$config_dir" && -d "$HOME/.config/rua/so101-arm-configs" ]] && config_dir="$HOME/.config/rua/so101-arm-configs"
    [[ -z "$config_dir" ]] && config_dir="${SO101_SETUP_DIRECTORY:-$HOME/.config/so101-setup}"
    profile_args=()
    profile_dir="${RUA_PROFILE_DIR:-}"
    if [[ -z "$profile_dir" ]]; then  # a private profile copy (e.g. a relaxed enable-drift limit), if there is one
        for candidate in "$HOME"/.config/rua/station-*/profiles; do
            [[ -d "$candidate" ]] && profile_dir="$candidate" && break
        done
    fi
    [[ -n "$profile_dir" ]] && profile_args=(--profile-directory "$profile_dir")
    mac_remote=(--local-only-no-remote-cameras)
    for arg in "$@"; do
        [[ "$arg" == "--phone" ]] && mac_remote=(--no-recording)  # LiveKit on, no FFmpeg needed
    done
    echo "macOS: starting the published hebbian-rua station (config $config_dir${profile_dir:+, profiles $profile_dir})"
    exec uvx --from "hebbian-rua==${RUA_WHEEL_VERSION:-0.1.11}" rua serve \
        --so101-config-directory "$config_dir" ${profile_args[@]+"${profile_args[@]}"} "${mac_remote[@]}"
fi

BINARY="$REPO/target/release/hebbian-rua-server"
MEDIA_BINARY="$REPO/target/release/hebbian-rua-media"
WRIST_CAMERA="${WRIST_CAMERA:-/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0}"

if [[ ! -e "$WRIST_CAMERA" && -d /dev/v4l/by-id ]]; then
    mapfile -t candidates < <(find /dev/v4l/by-id -maxdepth 1 -name '*-video-index0' ! -iname '*Integrated_Webcam*' | sort)
    if [[ "${#candidates[@]}" -eq 1 ]]; then
        WRIST_CAMERA="${candidates[0]}"
    fi
fi

if [[ ! -e "$WRIST_CAMERA" ]]; then
    echo "Wrist camera not found at: $WRIST_CAMERA" >&2
    echo "Plug it in, or set WRIST_CAMERA. Cameras present:" >&2
    ls /dev/v4l/by-id/ >&2 || true
    exit 1
fi

# Arm calibrations: where `so101 setup` saves them. Builds before the move read
# HEBBIAN_SO101_CONFIG_DIRECTORY (default ~/.config/rua/so101-arm-configs),
# newer ones SO101_SETUP_DIRECTORY (default ~/.config/so101-setup); set both so
# an old binary doesn't compare a stale copy against a fresh calibration.
SO101_SETUP_DIRECTORY="${SO101_SETUP_DIRECTORY:-${XDG_CONFIG_HOME:-$HOME/.config}/so101-setup}"
export SO101_SETUP_DIRECTORY
export HEBBIAN_SO101_CONFIG_DIRECTORY="${HEBBIAN_SO101_CONFIG_DIRECTORY:-$SO101_SETUP_DIRECTORY}"

remote=(--local-only-no-remote-cameras)
for arg in "$@"; do
    [[ "$arg" == "--phone" ]] && remote=()
done

if [[ ! -x "$BINARY" || ! -x "$MEDIA_BINARY" || " $* " == *" --rebuild "* ]]; then
    echo "Building the station and USB/LiveKit media companion (release; needs clang-21 and mold)..."
    (cd "$REPO" && CC=clang-21 CXX=clang++-21 cargo build --release --locked \
        -p hebbian-rua-server -p livekit-cameras)
fi

export HEBBIAN_MEDIA="${HEBBIAN_MEDIA:-$MEDIA_BINARY}"

echo "Starting the station with direct USB wrist camera $WRIST_CAMERA"
exec "$BINARY" serve --no-recording "${remote[@]}" \
    --camera "wrist=$WRIST_CAMERA"
