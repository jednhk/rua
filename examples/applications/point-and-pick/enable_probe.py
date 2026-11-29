"""Diagnose "Moved during enable": try one enable and report which joint jumped.

The station refuses enable if any joint moves more than 0.05 rad (2.9 deg) in the
0.25 s hold after torque turns on. This samples the joints during that hold.
Run (station running): ./fast_pick.sh is not needed; use
    cd "${TMPDIR:-/tmp}" && uv run --no-project -q --with hebbian-rua==0.1.11 python <this file>
"""

import asyncio
import json
import math
import time
import urllib.request

from hebbian_rua import StationClient

NAMES = ["pan", "lift", "elbow", "flex", "roll"]


def read() -> tuple[list | None, list | None, str, float | None]:
    arm = json.load(urllib.request.urlopen("http://127.0.0.1:8792/state"))["arms"][0]
    return (
        arm.get("measured_joints"),
        arm.get("measured_joint_efforts"),
        arm["mode"],
        arm.get("gripper_opening"),
    )


async def main() -> None:
    base, _, mode, grip = read()
    if base is None:
        raise SystemExit("the station reports no joint readings")
    print("before", mode, [round(math.degrees(x), 2) for x in base], "gripper", grip)
    samples = []
    done = False

    async def poll() -> None:
        while not done:
            samples.append((time.perf_counter(), *await asyncio.to_thread(read)))

    task = asyncio.create_task(poll())
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        result = await station.arm(arm).enable()
        print("enable:", result.outcome, result.detail)
        await asyncio.sleep(0.3)
        if result.completed:
            print("enabled and holding (Ctrl+C in fast_pick, or `stop`, as usual)")
    done = True
    await task
    for k, name in enumerate(NAMES):
        deviation = max(abs(s[1][k] - base[k]) for s in samples if s[1])
        print(f"{name:6} max deviation {math.degrees(deviation):6.2f} deg")
    print(
        "gripper opening range",
        min(s[4] or 0 for s in samples),
        max(s[4] or 0 for s in samples),
    )
    for t, joints, efforts, m, g in samples[:: max(1, len(samples) // 15)]:
        print(
            f"{t - samples[0][0]:5.2f}s {m:9} {[round(math.degrees(x), 1) for x in joints]} "
            f"eff {[round(x, 2) for x in (efforts or [])]} grip {g}"
        )


asyncio.run(main())
