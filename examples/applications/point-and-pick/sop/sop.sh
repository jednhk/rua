#!/usr/bin/env bash
# Run one step of the Point and Pick SOP (see ../SOP.md).
#
# Usage:  sop/sop.sh <step> [options]      e.g.  sop/sop.sh preflight
#         sop/sop.sh --help                lists the steps
#         sop/sop.sh all                   walks through every step in order
set -euo pipefail

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$APP/../../.." && pwd)"
cd "$APP"
exec uv run --project "$REPO/examples/python" --no-sync python -m sop.sop_steps "$@"
