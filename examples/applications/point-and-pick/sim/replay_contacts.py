"""Replay a recorded move in MuJoCo and list what the arm touched, and when.

The station writes a controller trace in the sim's work directory
(traces/controller/*.jsonl): every 20 ms, the commanded and measured joints and
each joint's effort. This poses the same MuJoCo model at every recorded sample,
without physics, and lists each contact the arm makes (with the table, an
object or itself), grouped into episodes: first and last time, deepest
penetration, the joints at first touch. Beside that it reports the effort
peaks against the profile's effort limits and the largest following lag, the
two signals the station trips on when something pushes back.

Run it with the fixture's environment, after or during a sim run:

  uv run --project examples/mujoco_sim --no-sync python \\
      examples/applications/point-and-pick/sim/replay_contacts.py /tmp/point-and-pick-sim

  ... --last 20            only the last 20 s of the trace (the move that tripped)
  ... --objects start      objects where the scene file puts them (default: where
                           objects.json last saw them, which is after the move)
  ... --gripper 1.2        gripper opening to pose (radians; the trace has none)

Objects stay put during the replay, so a contact that pushed an object shows
up as a growing penetration rather than the object moving away.
"""

import contextlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parents[2] / "mujoco_sim"
sys.path.insert(0, str(FIXTURE))
sys.path.insert(0, str(HERE))

import cyclopts  # noqa: E402
from arm_config import ArmConfig, load_station_arms  # noqa: E402  # ty: ignore[missing-module-member] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from mujoco_runtime import mujoco  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run
from run_sim import OBJECTS_FILE, settings_for  # noqa: E402
from scene import build_scene, scene_name  # noqa: E402  # ty: ignore[import-not-found] - MuJoCo fixture module (examples/mujoco_sim), on sys.path when run

TOUCH_MM = 0.0
"""Only touching or overlapping geoms count (MuJoCo also reports near misses)."""
GAP_S = 1.0
"""A pair out of contact longer than this starts a new episode."""
EFFORT_NOTE_FRACTION = 0.7
"""Effort peaks above this share of a joint's limit are listed."""

command_line = cyclopts.App(help=__doc__)


@dataclass
class Episode:
    pair: tuple[str, str]
    start_s: float
    end_s: float
    deepest_mm: float
    joints_at_start: list[float]
    position_mm: list[float] = field(default_factory=list)
    tool_mm: list[float] = field(default_factory=list)


def load_arm(work: Path) -> dict[str, ArmConfig]:
    try:
        return load_station_arms(work)
    except FileNotFoundError:
        # The station removes its manifest when it stops; arm.json stays.
        return {"arm": ArmConfig.model_validate_json((work / "arm.json").read_bytes())}


def load_trace(work: Path, trace: Path | None) -> list[dict]:
    if trace is None:
        traces = sorted((work / "traces" / "controller").glob("*.jsonl"))
        if not traces:
            raise SystemExit(f"No controller trace under {work}/traces/controller")
        trace = max(traces, key=lambda path: path.stat().st_mtime)
    print(f"Trace: {trace}")
    samples = []
    for line in trace.read_text().splitlines():
        # The station may be writing the last line right now.
        with contextlib.suppress(json.JSONDecodeError):
            samples.append(json.loads(line))
    return samples


def place_objects(model: mujoco.MjModel, data: mujoco.MjData, objects: dict) -> None:
    for name, (x, y, z, *rest) in objects.items():
        yaw_deg = rest[0] if rest else 0.0  # older files have no yaw
        joint = model.body(name).jntadr[0]
        address = int(model.jnt_qposadr[joint])
        half = math.radians(yaw_deg) / 2
        data.qpos[address : address + 7] = [
            x / 1000,
            y / 1000,
            z / 1000,
            math.cos(half),
            0.0,
            0.0,
            math.sin(half),
        ]


def geom_label(model: mujoco.MjModel, geom: int, arm_prefix: str) -> str:
    body = model.body(model.geom_bodyid[geom]).name.removeprefix(arm_prefix)
    name = model.geom(geom).name.removeprefix(arm_prefix)
    if model.geom_bodyid[geom] == 0:
        return name or "world"
    return f"{body}/{name}" if name and name != body else body


@command_line.default
def main(
    work: Path = Path("/tmp/point-and-pick-sim"),
    *,
    trace: Path | None = None,
    last: float | None = None,
    start: float | None = None,
    end: float | None = None,
    objects: str = "seen",
    gripper: float | None = None,
    every: int = 1,
) -> None:
    """Replay a controller trace; list contacts, effort peaks and following lag.

    Args:
        work: The sim's work directory (SIM_WORK).
        trace: A controller trace; default the newest in the work directory.
        last: Only the last this many seconds of the trace.
        start: Only samples from this trace time (s).
        end: Only samples up to this trace time (s).
        objects: "seen" (objects.json), "start" (scene file) or a JSON path.
        gripper: Gripper opening to pose, radians (default: the start pose's).
        every: Replay every Nth sample.
    """
    configs = load_arm(work)
    (arm,) = configs
    config = configs[arm]
    model, data = build_scene(configs, settings_for(None))
    prefix = scene_name(arm, "")
    arm_bodies = {
        body for body in range(model.nbody) if model.body(body).name.startswith(prefix)
    }
    tool_body = scene_name(arm, config.tool_link)
    joint_addresses = [
        int(model.joint(scene_name(arm, name)).qposadr[0])
        for name in config.station.joint_names
    ]
    if objects != "start":
        path = work / OBJECTS_FILE if objects == "seen" else Path(objects)
        place_objects(model, data, json.loads(path.read_text()))
        print(f"Objects from {path}")
    if gripper is not None:
        address = int(model.joint(scene_name(arm, "gripper")).qposadr[0])
        data.qpos[address] = gripper

    samples = load_trace(work, trace)
    if last is not None:
        start = samples[-1]["seconds"] - last
    samples = [
        sample
        for sample in samples[::every]
        if (start is None or sample["seconds"] >= start)
        and (end is None or sample["seconds"] <= end)
    ]
    if not samples:
        raise SystemExit("No samples in that time range")
    print(
        f"Replaying {len(samples)} samples, "
        f"{samples[0]['seconds']:.2f}-{samples[-1]['seconds']:.2f} s"
    )

    open_episodes: dict[tuple[str, str], Episode] = {}
    episodes: list[Episode] = []
    limits = np.asarray(config.joint_effort_limits, dtype=float)
    effort_peak = np.zeros(len(limits))
    effort_peak_s = np.zeros(len(limits))
    lag_peak, lag_peak_s, lag_joint = 0.0, 0.0, 0
    for sample in samples:
        t = sample["seconds"]
        for address, angle in zip(joint_addresses, sample["positions"], strict=True):
            data.qpos[address] = angle
        mujoco.mj_forward(model, data)
        efforts = np.abs(np.asarray(sample["efforts"], dtype=float))
        higher = efforts > effort_peak
        effort_peak[higher], effort_peak_s[higher] = efforts[higher], t
        lag = np.abs(np.subtract(sample["command"], sample["positions"]))
        if lag.max() > lag_peak:
            lag_peak, lag_peak_s, lag_joint = float(lag.max()), t, int(lag.argmax())
        for contact in data.contact[: data.ncon]:
            if contact.dist * 1000 > TOUCH_MM:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if not {model.geom_bodyid[g1], model.geom_bodyid[g2]} & arm_bodies:
                continue
            first, second = sorted(
                (geom_label(model, g1, prefix), geom_label(model, g2, prefix))
            )
            pair = (first, second)
            depth = max(0.0, -contact.dist * 1000)
            episode = open_episodes.get(pair)
            if episode is None or t - episode.end_s > GAP_S:
                episode = Episode(
                    pair,
                    t,
                    t,
                    depth,
                    [round(a, 3) for a in sample["positions"]],
                    [round(v * 1000) for v in contact.pos],
                    [round(v * 1000) for v in data.body(tool_body).xpos],
                )
                open_episodes[pair] = episode
                episodes.append(episode)
            episode.end_s = t
            episode.deepest_mm = max(episode.deepest_mm, depth)

    names = config.station.joint_names
    print()
    if episodes:
        print(
            f"{'from s':>8} {'to s':>8} {'deepest mm':>10}  "
            "contact at (mm); tool point then (mm); joints then (rad)"
        )
        for e in episodes:
            print(
                f"{e.start_s:8.2f} {e.end_s:8.2f} {e.deepest_mm:10.1f}  "
                f"{e.pair[0]} <-> {e.pair[1]} at {e.position_mm}; "
                f"tool {e.tool_mm}; {e.joints_at_start}"
            )
    else:
        print("No contacts.")
    print("\nEffort peaks (share of the profile limit):")
    for name, peak, peak_s, limit in zip(
        names, effort_peak, effort_peak_s, limits, strict=True
    ):
        mark = "  <-- high" if peak >= EFFORT_NOTE_FRACTION * limit else ""
        print(
            f"  {name:14} {peak:7.1f} / {limit:5.1f} = {peak / limit:4.0%} at {peak_s:.2f} s{mark}"
        )
    print(
        f"Largest following lag: {math.degrees(lag_peak):.1f} deg on {names[lag_joint]} "
        f"at {lag_peak_s:.2f} s"
    )


if __name__ == "__main__":
    command_line()
