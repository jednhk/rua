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
# Leave it running in its own terminal; Ctrl+C stops the station.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
BINARY="$REPO/target/release/hebbian-rua-server"
WRIST_CAMERA="${WRIST_CAMERA:-/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0}"

if [[ ! -e "$WRIST_CAMERA" ]]; then
    echo "Wrist camera not found at: $WRIST_CAMERA" >&2
    echo "Plug it in, or set WRIST_CAMERA. Cameras present:" >&2
    ls /dev/v4l/by-id/ >&2 || true
    exit 1
fi

if [[ ! -x "$BINARY" || "${1:-}" == "--rebuild" ]]; then
    echo "Building the station (release; needs clang-21 and mold)..."
    (cd "$REPO" && CC=clang-21 CXX=clang++-21 cargo build --release --locked \
        -p hebbian-rua-server -p livekit-cameras)
fi

echo "Starting the station with wrist camera $WRIST_CAMERA"
exec "$BINARY" serve --no-recording --local-only-no-remote-cameras \
    --camera "wrist=$WRIST_CAMERA"
