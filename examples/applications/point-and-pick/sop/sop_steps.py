"""The Point and Pick SOP steps, one command each (see SOP.md).

Run through sop/sop.sh, from any directory:  sop/sop.sh <step>

Steps, in order (each builds on the one before):
  preflight    read-only checks: keys, calibration file, joint signs, station,
               arm, wrist camera and its lag
  direction    push the unpowered arm to its left; tool Y must increase
  calibration  live wrist-calibration check (opens a window)
  sweep        find_target.py: dry run, then a live pointing sweep
  overview     overview_n_turn right and left: dry run, confirm, move
  locate       find a placed object; compare with your ruler measurement
  hover        track_n_pick to the hover pose at several object positions
  report       collect today's results into report.md
  all          every step above in order, asking before each

Simulator: start sim/start_sim.sh, then export POINT_AND_PICK_CAMERA=sim_wrist
and POINT_AND_PICK_CALIBRATION=calibration/sim_wrist_camera.json. The direction,
calibration and sweep steps need the real arm and a real hand.

Every moving step plans first (nothing moves), prints the plan, and moves only
after you type y. Moves are capped at 0.5 rad/s. Ctrl+C at any time: the arm is
stopped and you are offered torque off. Results and images go to
runs/sop/<date>/ (git-ignored).
"""

import asyncio
import contextlib
import datetime
import json
import os
import subprocess
import sys
import time
import tomllib
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, cast

import numpy as np
from calibrate_wrist_camera import CALIBRATION_FILE
from cyclopts import App, Parameter
from point_and_pick.arm_power import offer_release, power_on
from point_and_pick.object_finder import ObjectFinder
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.base import SkillResult
from point_and_pick.skills.motion import LocateSkill, OverviewNTurn, TrackNPick
from point_and_pick.station_frames import tool_pose_of
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment

APP = Path(__file__).resolve().parents[1]
ARM_CONFIGS = (
    Path(os.environ["SO101_SETUP_DIRECTORY"])
    if os.environ.get("SO101_SETUP_DIRECTORY")
    else Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    / "so101-setup"
) / "arms"
"""Where the station reads arm calibrations (its default; `so101 setup` saves here)."""
CAMERA = os.environ.get("POINT_AND_PICK_CAMERA", "wrist")
"""The station's wrist camera; the simulator's is sim_wrist (see sim/start_sim.sh)."""
CALIBRATION = Path(os.environ.get("POINT_AND_PICK_CALIBRATION", CALIBRATION_FILE))
SIMULATED = CAMERA.startswith("sim_")
RUNS = (
    APP
    / "runs"
    / "sop"
    / (datetime.date.today().isoformat() + ("-sim" if SIMULATED else ""))
)
"""Today's results; simulator runs go to their own folder, apart from the arm's."""
MAX_CAMERA_LAG_S = 0.25
DIRECTION_SECONDS = 15.0
DIRECTION_MIN_MOVE_M = 0.02

app = App(help=__doc__, version_flags=())
ArmOption = Annotated[
    str | None, Parameter(name="--arm", help="Arm name; default: the sole arm.")
]


# ---------------------------------------------------------------- logging


def log(step: str, passed: bool | None, **details: object) -> None:
    """Append one result to today's log (runs/sop/<date>/log.jsonl)."""
    RUNS.mkdir(parents=True, exist_ok=True)
    entry = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "step": step,
        "passed": passed,
        **details,
    }
    with (RUNS / "log.jsonl").open("a") as file:
        file.write(json.dumps(entry, default=str) + "\n")
    mark = {True: "PASS", False: "FAIL", None: "NOTE"}[passed]
    print(f"[{mark}] {step}: {json.dumps(details, default=str)[:300]}")


def save_images(name: str, result: SkillResult) -> list[str]:
    RUNS.mkdir(parents=True, exist_ok=True)
    paths = []
    for camera, jpeg in result.cameras.items():
        path = RUNS / f"{datetime.datetime.now():%H%M%S-%f}-{name}-{camera}.jpg"
        path.write_bytes(jpeg)
        paths.append(str(path))
    return paths


async def ask(question: str) -> str:
    return (await asyncio.to_thread(input, question)).strip().lower()


async def confirm(question: str) -> bool:
    return (await ask(f"{question} [y/N] ")) == "y"


def print_steps(steps: list[dict[str, object]]) -> None:
    print("  Plan (nothing has moved):")
    for step in steps:
        shown = {k: v for k, v in step.items() if k != "joints"}
        print("   ", json.dumps(shown))


# ---------------------------------------------------------------- arm session


@contextlib.asynccontextmanager
async def arm_session(requested_arm: str | None) -> AsyncGenerator[ArmContext]:
    """Lease and power the arm; always stop it and offer torque off afterwards."""
    load_environment()
    calibration = WristCameraCalibration.load(CALIBRATION)
    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        try:
            async with station.holding_lease(
                "point and pick: SOP", required_cameras=[CAMERA]
            ) as lease:
                print("Put the arm in an open pose (not folded), clear the table.")
                await ask("Press Enter to power the arm (it holds its pose)... ")
                await power_on(station, arm)
                yield ArmContext(
                    station, lease, arm, CAMERA, calibration, ObjectFinder("gemini")
                )
        finally:
            await station.arm(arm).stop()
            await offer_release(station, arm)


async def plan_then_run(
    skill: OverviewNTurn | TrackNPick, args: dict[str, object], name: str
) -> SkillResult | None:
    """Dry run, show the plan, and run it only if confirmed."""
    planned = await skill.call({**args, "dry_run": True})
    if planned.is_error:
        log(name, False, stage="plan", **planned.data)
        save_images(f"{name}-plan", planned)
        return None
    print_steps(cast(list[dict[str, object]], planned.data["steps"]))
    save_images(f"{name}-plan", planned)
    if not await confirm("Run this plan?"):
        log(name, None, stage="plan", note="not run", steps=planned.data["steps"])
        return None
    result = await skill.call(
        {**args, "dry_run": False, "plan_id": planned.data["plan_id"]}
    )
    images = save_images(name, result)
    if result.halt:
        print("HALTED. Look at the arm and the reason before doing anything else.")
    return SkillResult(
        {**result.data, "images": images},
        is_error=result.is_error,
        halt=result.halt,
        interrupted=result.interrupted,
    )


# ---------------------------------------------------------------- steps


@app.command
def preflight(requested_arm: ArmOption = None, serial: str | None = None) -> None:
    """Read-only checks before any motion. Nothing is powered or moved."""
    load_environment()
    checks: dict[str, bool] = {}
    checks["vision API key set"] = bool(os.environ.get("OPENAI_API_KEY"))
    checks[f"wrist calibration file {CALIBRATION.name}"] = CALIBRATION.is_file()
    for name, ok in checks.items():
        log("preflight", ok, check=name)
    _check_joint_signs(serial)
    asyncio.run(_station_checks(requested_arm))


def _check_joint_signs(serial: str | None) -> None:
    """After any `so101 setup`, joint_signs must not come out mirrored."""
    files = (
        [ARM_CONFIGS / serial / "setup.toml"]
        if serial
        else sorted(ARM_CONFIGS.glob("*/setup.toml"), key=lambda p: p.stat().st_mtime)
    )
    if not files or not files[-1].is_file():
        log("preflight", False, check="arm setup.toml", looked_in=str(ARM_CONFIGS))
        return
    path = files[-1]  # the given arm, else the most recently changed setup
    signs = tomllib.loads(path.read_text()).get("alignment", {}).get("joint_signs")
    log(
        "preflight",
        None if signs is not None else False,
        check="joint_signs",
        file=str(path),
        joint_signs=signs,
        note="this arm once came out [-1,1,1,1,-1]; the direction step verifies",
    )


async def _station_checks(requested_arm: str | None) -> None:
    try:
        async with StationClient() as station:
            arm = await station.resolve_arm_name(requested_arm)
            state = await station.arm(arm).state()
            log("preflight", True, check="station and arm", arm=arm, mode=state.mode)
            if state.active_trip:
                log("preflight", False, check="no active trip", trip=state.active_trip)
            tool = tool_pose_of(state)
            log(
                "preflight",
                tool is not None,
                check="tool pose reported",
                tool_mm=None
                if tool is None
                else [round(v * 1000) for v in tool.position_m],
            )
            snapshot = await station.camera_jpeg(CAMERA)
            lag = (
                None
                if snapshot.captured_at_unix_ns is None
                else time.time() - snapshot.captured_at_unix_ns / 1e9
            )
            log(
                "preflight",
                lag is not None and lag <= MAX_CAMERA_LAG_S,
                check="wrist camera fresh",
                lag_s=None if lag is None else round(lag, 3),
                limit_s=MAX_CAMERA_LAG_S,
            )
    except Exception as error:  # report, so the operator sees what to fix
        log(
            "preflight",
            False,
            check="station reachable",
            error=f"{type(error).__name__}: {error}",
        )


@app.command
def direction(requested_arm: ArmOption = None) -> None:
    """Push the unpowered arm to ITS left: tool Y must increase (+Y = robot's left)."""
    load_environment()
    asyncio.run(_direction(requested_arm))


async def _direction(requested_arm: str | None) -> None:
    async with StationClient() as station:
        arm = await station.resolve_arm_name(requested_arm)
        state = await station.arm(arm).state()
        if state.mode != ArmMode.disabled:
            print("The arm is powered. Support it; it must be torque-off to push.")
            if not await confirm("Turn torque off now?"):
                log("direction", None, note="skipped: arm powered")
                return
            await station.arm(arm).disable()
        print("Stand BEHIND the robot (looking where it looks).")
        await ask("Hold the arm near straight ahead, then press Enter... ")
        start = tool_pose_of(await station.arm(arm).state())
        start_pan = (await station.arm(arm).state()).measured_joints[0]
        print(
            f"Now slowly push the arm to the ROBOT'S LEFT for {DIRECTION_SECONDS:.0f} s."
        )
        deadline = time.time() + DIRECTION_SECONDS
        end = start
        while time.time() < deadline:
            state = await station.arm(arm).state()
            end = tool_pose_of(state)
            if end is not None:
                print(
                    f"\r  tool y = {end.position_m[1] * 1000:+6.0f} mm   "
                    f"pan = {np.degrees(state.measured_joints[0]):+6.1f} deg",
                    end="",
                    flush=True,
                )
            await asyncio.sleep(0.2)
        print()
        if start is None or end is None:
            log("direction", False, error="no tool pose reported")
            return
        moved_y = end.position_m[1] - start.position_m[1]
        pan_change = np.degrees(state.measured_joints[0] - start_pan)
        if abs(moved_y) < DIRECTION_MIN_MOVE_M:
            log("direction", None, note="arm barely moved; push further and rerun")
            return
        log(
            "direction",
            moved_y > 0,
            tool_y_change_mm=round(moved_y * 1000),
            pan_change_deg=round(float(pan_change), 1),
            meaning="robot's left reads +Y"
            if moved_y > 0
            else "MIRRORED: fix joint_signs",
        )


@app.command
def calibration() -> None:
    """Live wrist-calibration check: the drawn tool point must sit on the real one."""
    print("A window opens. Check the overlay sits on the gripper tip; Q to close.")
    code = subprocess.call(
        [sys.executable, "calibrate_wrist_camera.py", "check", "--camera", CAMERA],
        cwd=APP,
    )
    answer = input("Did the overlay match the real tool point? [y/n/skip] ").strip()
    log(
        "calibration",
        {"y": True, "n": False}.get(answer.lower()),
        exit_code=code,
        note="if not, recalibrate: calibrate_wrist_camera.py capture --camera wrist --board-on-screen --auto",
    )


@app.command
def sweep() -> None:
    """The pointing sweep, never run end to end: dry run, then live."""
    base = [sys.executable, "find_target.py", "--camera", CAMERA]
    print("DRY RUN: point at something; it plans the sweep without moving.")
    dry = subprocess.call([*base, "--dry-run"], cwd=APP)
    log("sweep", dry == 0, stage="dry run", exit_code=dry)
    if input("Run the live sweep now? [y/N] ").strip().lower() != "y":
        return
    live = subprocess.call(base, cwd=APP)
    found = input("Did it box the object you pointed at? [y/n] ").strip().lower()
    log("sweep", live == 0 and found == "y", stage="live", exit_code=live)


@app.command
def overview(
    requested_arm: ArmOption = None,
    degrees: Annotated[float, Parameter(help="Turn size for the test.")] = 30.0,
) -> None:
    """overview_n_turn to the robot's right, then left; you confirm each direction."""
    asyncio.run(_overview(requested_arm, degrees))


async def _overview(requested_arm: str | None, degrees: float) -> None:
    async with arm_session(requested_arm) as ctx:
        skill = OverviewNTurn(ctx)
        for side, sign in (("RIGHT", 1), ("LEFT", -1)):
            print(f"\n--- Turn {degrees:.0f} deg to the robot's {side} ---")
            result = await plan_then_run(
                skill, {"direction_deg": sign * degrees, "max_steps": 0}, "overview"
            )
            if result is None:
                continue
            if result.halt or result.is_error:
                log("overview", False, side=side, **result.data)
                if result.halt:
                    return
                continue
            right_way = await confirm(f"Did it turn to the robot's {side}?")
            view = await confirm(
                "Does the wrist image show a raised, slightly upward view?"
            )
            log(
                "overview",
                right_way and view,
                side=side,
                turned_right_way=right_way,
                raised_view=view,
                **result.data,
            )
            if not right_way:
                print("Wrong way: stop here; check joint_signs and the direction step.")
                return
    print("To tune the pose, edit point_and_pick/overview_pose.py and rerun.")


@app.command
def locate(
    label: Annotated[str, Parameter(help='What to find, e.g. "black water bottle".')],
    requested_arm: ArmOption = None,
) -> None:
    """Find a placed object; compare its table point with your ruler measurement."""
    asyncio.run(_locate(label, requested_arm))


async def _locate(label: str, requested_arm: str | None) -> None:
    async with arm_session(requested_arm) as ctx:
        skill = LocateSkill(ctx)
        while True:
            print(f"\nPlace the {label} where the wrist camera sees it.")
            await ask("Press Enter to look... ")
            result = await skill.call({"target": {"label": label}})
            images = save_images("locate", result)
            if result.is_error:
                log("locate", False, target=label, images=images, **result.data)
            else:
                point = result.data.get("table_point_mm")
                print(f"  Seen at {point} mm (x forward, y left, robot frame).")
                typed = await ask(
                    "Measured x,y in mm from the robot base (Enter to skip): "
                )
                error_mm = None
                if typed and point:
                    x, y = (float(v) for v in typed.replace(" ", "").split(","))
                    at = cast(list[float], point)
                    error_mm = round(float(np.hypot(at[0] - x, at[1] - y)))
                    print(f"  Error: {error_mm} mm")
                log(
                    "locate",
                    None if error_mm is None else error_mm <= 20,
                    target=label,
                    measured=typed or None,
                    error_mm=error_mm,
                    images=images,
                    **result.data,
                )
            if not await confirm("Try another position?"):
                return


@app.command
def hover(
    label: Annotated[
        str, Parameter(help='What to approach, e.g. "black water bottle".')
    ],
    requested_arm: ArmOption = None,
) -> None:
    """track_n_pick to the hover pose; repeat at near, far, left and right spots."""
    asyncio.run(_hover(label, requested_arm))


async def _hover(label: str, requested_arm: str | None) -> None:
    async with arm_session(requested_arm) as ctx:
        skill = TrackNPick(ctx)
        for spot in ("near", "far", "left", "right"):
            print(f"\n--- Place the {label} {spot.upper()} (in the wrist view) ---")
            if not await confirm("Ready?"):
                continue
            result = await plan_then_run(
                skill, {"target": {"label": label}}, f"hover-{spot}"
            )
            if result is None:
                continue
            log(
                "hover",
                result.data.get("stage_reached") == "hover_verified",
                spot=spot,
                target=label,
                **result.data,
            )
            if result.halt:
                return
            await ask("Press Enter when the area is clear for the next spot... ")


@app.command
def report() -> None:
    """Collect today's results into runs/sop/<date>/report.md."""
    path = RUNS / "log.jsonl"
    if not path.is_file():
        print(f"No results yet in {RUNS}")
        return
    entries = [json.loads(line) for line in path.read_text().splitlines() if line]
    lines = [f"# Point and Pick SOP results, {RUNS.name}", ""]
    for step in (
        "preflight",
        "direction",
        "calibration",
        "sweep",
        "overview",
        "locate",
        "hover",
    ):
        rows = [e for e in entries if e["step"] == step]
        if not rows:
            lines += [f"## {step}", "", "Not run.", ""]
            continue
        lines += [f"## {step}", ""]
        for entry in rows:
            mark = {True: "PASS", False: "FAIL", None: "note"}[entry["passed"]]
            details = {
                k: v for k, v in entry.items() if k not in ("step", "passed", "images")
            }
            lines.append(f"- **{mark}** `{json.dumps(details, default=str)}`")
        lines.append("")
    errors = [e["error_mm"] for e in entries if e.get("error_mm") is not None]
    if errors:
        lines += [
            "## locate accuracy",
            "",
            f"{len(errors)} measurements: mean {np.mean(errors):.0f} mm, "
            f"worst {max(errors)} mm (target: within 20 mm).",
            "",
        ]
    out = RUNS / "report.md"
    out.write_text("\n".join(lines))
    print(f"Wrote {out}. Send it (and the images beside it) back for the next stage.")


@app.command(name="all")
def run_all(
    label: Annotated[str, Parameter(help="Object for the locate and hover steps.")],
    requested_arm: ArmOption = None,
) -> None:
    """Every step in order, asking before each."""
    steps = [
        ("preflight", lambda: preflight(requested_arm)),
        ("direction", lambda: direction(requested_arm)),
        ("calibration", calibration),
        ("sweep", sweep),
        ("overview", lambda: overview(requested_arm)),
        ("locate", lambda: locate(label, requested_arm)),
        ("hover", lambda: hover(label, requested_arm)),
    ]
    for name, step in steps:
        answer = input(f"\n===== Step: {name}. Run it? [Y/n/q] ").strip().lower()
        if answer == "q":
            break
        if answer != "n":
            step()
    report()


if __name__ == "__main__":
    app()
