#!/usr/bin/env bash
# Runs fast_pick.py with the published hebbian-rua 0.1.11 wheel. It runs from a
# temp folder because the repo's uv settings pin packages to before 0.1.11.
set -euo pipefail
script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/fast_pick.py"
export PYTHONPATH="$(dirname "$script")${PYTHONPATH:+:$PYTHONPATH}"
cd "${TMPDIR:-/tmp}"
exec uv run --no-project -q --with hebbian-rua==0.1.11 --with opencv-python-headless --with openai --with mediapipe \
    python "$script" "$@"
