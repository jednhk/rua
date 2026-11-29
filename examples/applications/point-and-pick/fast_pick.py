"""Fast pick MVP: wrist camera only, one vision-model call, visual servo, fixed-height grasp.

    teach   One time. The arm goes to grasp height; you place the box between the
            open jaws (right jaw 0.5-1 cm right of the box's right edge); the arm
            lifts straight up and records where the box sits in the wrist image.
            Two small probe moves measure how pixels move per metre (no camera
            calibration needed).
    pick    Hover -> one vision call boxes the object (gripper opens meanwhile)
            -> servo until the box's right edge and centre sit on the taught pixels
            -> descend to the fixed grasp height -> optional fast check -> close
            -> lift straight up.

Run from this folder (station already running):
    uv run --with hebbian-rua==0.1.11 --with opencv-python-headless --with openai \
        python fast_pick.py teach
    uv run ... python fast_pick.py pick --dry-run     # vision + plan, no servo/grasp
    uv run ... python fast_pick.py pick

Ctrl+C stops the arm (it holds its pose; torque stays on).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import cv2
import numpy as np

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    ArmMode,
    GraspOrientation,
    NamedApproach,
    PoseDescription,
    ProjectedPose,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Lease

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from point_and_pick.wrist_camera import WristCameraCalibration

    from hebbian_rua.client.contract.station_api import ArmState

Vec = Sequence[float] | np.ndarray
"""A point or joint vector: a list or an array."""
Box = Sequence[float]
"""(x1, y1, x2, y2) in pixels."""
PoseOrientation = QuaternionOrientation | GraspOrientation
FeatureFn = Callable[[np.ndarray, Box], np.ndarray]


class ObjectSpec(TypedDict):
    """Per-object grasp settings (OBJECTS)."""

    label: str
    mid_z: float
    grasp_z: float
    open: float
    close_to: float
    grip: NotRequired[str]


_LAST_LOG: dict[str, float] = {}
"""When a rate-limited message was last logged, by key."""


def tool_of(state: ArmState) -> PoseDescription:
    """The arm's tool pose; the station reports none before the arm has a pose."""
    if state.tool is None:
        raise SystemExit("the station reports no tool pose yet; is the arm enabled?")
    return state.tool


def require_template(template: np.ndarray | None) -> np.ndarray:
    """The taught box template, or stop: nothing to track without it."""
    if template is None:
        raise SystemExit("no taught template: run `fast_pick.py teach` first")
    return template


HERE = Path(__file__).resolve().parent
TEACH_FILE = HERE / "fast_pick_teach.json"
LOG_DIR = HERE / "runs" / "fast_pick"

# Geometry (world frame, metres; table at z = 0, +x forward, +y robot's left).
START_XY = (0.20, 0.0)
HOVER_Z = 0.08  # low: the camera looks forward along the jaws, so higher pushes the box off the top
# of the frame; also keeps wrist flex (~100 deg) away from where the open jaw nears the forearm
GRASP_Z = 0.008  # model z; the real table sits ~11 mm below the model (camera calibration), so ~2 cm real
LIFT_Z = 0.30  # lift target; falls back lower if unreachable
PROBE_M = (
    -0.01,
    0.01,
)  # x, y probe moves; at 8 cm, 1 cm is ~100 px. -x moves the box up,
# away from the bottom edge where it sits when centred under the jaws

FAST = 1.0  # rad/s, free-space moves (hover, servo); profile ceiling is 2.5
SERVO = 1.0
CONTACT = 0.5  # rad/s, CLAUDE.md R3: descend and lift with the object never faster
OPEN = 0.5  # box holds at ~0.35; the jaw closes at ~0.37 of travel/s (10% torque cap)
# so opening to 1.0 cost ~3.5 s per close. 0.6 still clears the box with ~5 cm to spare
GRIPPER_FAST = 10.0  # rad/s, clamped to the gripper maximum by the station

SERVO_TOL_PX = 10
SERVO_GAIN = 0.7  # 0.85 overshot around the tolerance at hover (21 -> 9 -> 10 px)
SERVO_MAX_STEP_M = 0.03
SERVO_MAX_ITERS = 6
HELD_MIN_OPENING = 0.04
GRASP_SHIFT_Y = (
    -0.010
)  # robot's right (-y): the fixed right jaw landed on the box's right
# edge and flipped it (2026-11-29), so give it 1 cm more clearance than the teach placement
OBSERVE_AFTER_LOST_S = (
    1.5  # follow: box lost this long (no hand) -> go back to the observe pose
)
CLOSE_TARGET = (
    0.20  # close to just inside the box (held at ~0.35) instead of fully shut:
)
# reaching a target is fast; waiting for the station to call a stall took ~3.8 s
LOCAL_MATCH_MIN = 0.6  # template score needed to skip the vision model
REST_XYZ = (
    0.185,
    0.03,
    0.08,
)  # safe ready pose, off to one side of the box (the folded rest
# pose is a model self-collision the station cannot plan out of)
TEMPLATE_FILE = HERE / "fast_pick_template.jpg"
LAST_PICK_FILE = HERE / "fast_pick_last.json"

CAMERA = "wrist"
MODEL = os.environ.get("FAST_PICK_MODEL", "gpt-6-luna")
CHECK_BUDGET_S = 1.5


_LOG_START = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - _LOG_START:6.2f}s] {msg}", flush=True)


# ---------------------------------------------------------------- vision


async def frame(
    station: StationClient, size: tuple[int, int] | None = None
) -> np.ndarray:
    snap = await station.camera_jpeg(CAMERA)
    image = cv2.imdecode(np.frombuffer(snap.jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"couldn't decode a frame from camera {CAMERA!r}")
    if size is not None and (image.shape[1], image.shape[0]) != size:
        image = cv2.resize(image, size)
    return image


def jpeg_b64(image: np.ndarray, width: int = 768) -> str:
    scale = width / image.shape[1]
    small = cv2.resize(image, (width, int(image.shape[0] * scale)))
    return base64.b64encode(
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    ).decode()


BOX_PROMPT = """This is a top-down photo from a camera on a robot gripper.
Find the {label}. Reply in JSON only:
{{"found": true|false, "box_2d": [ymin, xmin, ymax, xmax]}}
box_2d is a tight box around the object, each value normalized to 0-1000 of the
image height or width. Ignore the gripper jaws themselves."""

CHECK_PROMPT = """Top-down photo from a camera on a robot gripper that is about to close.
Is the {label} between the two gripper jaws, so closing would grab it? Reply in JSON
only: {{"between_jaws": true|false}}"""


def _openai() -> AsyncOpenAI:
    from openai import AsyncOpenAI

    if "OPENAI_API_KEY" not in os.environ:
        for env in (
            HERE / ".env",
            HERE.parents[2] / ".env",
            HERE.parents[3] / "rua-hackathon-main" / ".env",
        ):
            if env.exists():
                for line in env.read_text().splitlines():
                    if line.startswith("OPENAI_API_KEY="):
                        os.environ["OPENAI_API_KEY"] = (
                            line.split("=", 1)[1].strip().strip("\"'")
                        )
    return AsyncOpenAI()


async def ask_json(prompt: str, image: np.ndarray) -> dict:
    response = await _openai().responses.create(
        model=MODEL,
        input=[  # ty: ignore[invalid-argument-type] - plain dicts for the SDK\'s message TypedDicts
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{jpeg_b64(image)}",
                    },
                ],
            }
        ],
    )
    text = (
        response.output_text.strip().removeprefix("```json").removesuffix("```").strip()
    )
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


async def detect_box(image: np.ndarray, label: str) -> tuple[int, int, int, int]:
    answer = await ask_json(BOX_PROMPT.format(label=label), image)
    if not answer.get("found"):
        raise SystemExit(f"Vision model did not find the {label}")
    ymin, xmin, ymax, xmax = answer["box_2d"]
    h, w = image.shape[:2]
    box = (
        int(xmin * w / 1000),
        int(ymin * h / 1000),
        int(xmax * w / 1000),
        int(ymax * h / 1000),
    )
    if finger_overlap(box, w, h) > 0.35:
        raise SystemExit(
            f"vision model boxed the gripper finger {box}, not the {label}"
        )
    return box


class Tracker:
    """Template match near the last box: a few ms per frame; height is constant so scale is too."""

    def __init__(self, image: np.ndarray, box: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = box
        self.template = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        self.box = box

    def update(
        self, image: np.ndarray, search: float = 10.0
    ) -> tuple[tuple[int, int, int, int], float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = self.box
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        sx1, sy1 = max(0, int(cx - search * bw)), max(0, int(cy - search * bh))
        sx2, sy2 = (
            min(gray.shape[1], int(cx + search * bw)),
            min(gray.shape[0], int(cy + search * bh)),
        )
        region = gray[sy1:sy2, sx1:sx2]
        if region.shape[0] < bh or region.shape[1] < bw:
            return self.box, 0.0
        scores = cv2.matchTemplate(region, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (mx, my) = cv2.minMaxLoc(scores)
        self.box = (sx1 + mx, sy1 + my, sx1 + mx + bw, sy1 + my + bh)
        return self.box, float(score)


LIVE_VIEW = HERE / "runs" / "fast_pick" / "live_view.jpg"


def publish_view(
    image: np.ndarray,
    box: Box | None = None,
    score: float | None = None,
    status: str = "",
    hand: bool = False,
    extra: str = "",
) -> None:
    """Annotated frame for live_view.py (written atomically; ~5 ms)."""
    view = image.copy()
    h, w = view.shape[:2]
    cv2.drawMarker(view, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_CROSS, 30, 2)
    if box is not None:
        colour = (0, 220, 0) if score is None or score >= 0.5 else (0, 0, 255)
        cv2.rectangle(
            view, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), colour, 3
        )
        cv2.circle(
            view,
            (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)),
            6,
            colour,
            -1,
        )
    lines = [
        status,
        f"match {score:.2f}" if score is not None else "",
        "HAND" if hand else "",
        extra,
    ]
    for i, text in enumerate(t for t in lines if t):
        cv2.putText(
            view, text, (15, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5
        )
        cv2.putText(
            view,
            text,
            (15, 40 + 36 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
    LIVE_VIEW.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIVE_VIEW.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), view, [cv2.IMWRITE_JPEG_QUALITY, 70])
    tmp.replace(LIVE_VIEW)


def taught_template(taught: dict) -> np.ndarray | None:
    """The box's appearance at hover, cropped at teach (rebuilt from the teach image if needed)."""
    if TEMPLATE_FILE.exists():
        return cv2.imread(str(TEMPLATE_FILE), cv2.IMREAD_GRAYSCALE)
    image = cv2.imread(str(LOG_DIR / "teach_hover.jpg"))
    if image is None:
        return None
    (x2, yc), (w, h) = taught["target_feature_px"], taught["box_size_px"]
    x1, y1 = int(x2 - w), int(yc - h / 2)
    crop = cv2.cvtColor(image[y1 : y1 + int(h), x1 : int(x2)], cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(TEMPLATE_FILE), crop)
    return crop


FINGER_REGION = (
    630,
    460,
    990,
    720,
)  # the soft jaw, always in view (pixels at 1280x720); the
# 15 cm tracker once locked onto it instead of the box


def finger_region(width: int, height: int) -> tuple[float, float, float, float]:
    sx, sy = width / 1280, height / 720
    x1, y1, x2, y2 = FINGER_REGION
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def finger_overlap(box: Box, width: int = 1280, height: int = 720) -> float:
    fx1, fy1, fx2, fy2 = finger_region(width, height)
    ix = max(0.0, min(box[2], fx2) - max(box[0], fx1))
    iy = max(0.0, min(box[3], fy2) - max(box[1], fy1))
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    return ix * iy / area


def _mask_finger(
    scores: np.ndarray, w: int, h: int, width: int, height: int
) -> np.ndarray:
    """Knock out match positions whose box would be mostly the gripper finger."""
    fx1, fy1, fx2, fy2 = finger_region(width, height)
    xs = np.arange(scores.shape[1])[None, :]
    ys = np.arange(scores.shape[0])[:, None]
    ix = np.clip(np.minimum(xs + w, fx2) - np.maximum(xs, fx1), 0, None)
    iy = np.clip(np.minimum(ys + h, fy2) - np.maximum(ys, fy1), 0, None)
    scores = scores.copy()
    scores[(ix * iy) / (w * h) > 0.35] = -1.0
    return scores


def match_template(
    image: np.ndarray, template: np.ndarray
) -> tuple[tuple[int, int, int, int], float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = template.shape
    scores = _mask_finger(
        cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED),
        w,
        h,
        gray.shape[1],
        gray.shape[0],
    )
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    return (x, y, x + w, y + h), float(score)


def feature(box: tuple[int, int, int, int]) -> np.ndarray:
    """The pixel the servo drives: the box's right edge (x) at its vertical centre (y)."""
    _x1, y1, x2, y2 = box
    return np.array([x2, (y1 + y2) / 2], float)


# ---------------------------------------------------------------- motion


async def move(
    lease: Lease, arm: str, xyz: Vec, orientation: PoseOrientation, speed: float
) -> None:
    result = await lease.arm(arm).move_to_pose(
        list(map(float, xyz)), orientation, max_joint_speed=speed
    )
    if not result.completed:
        raise SystemExit(
            f"Move to {np.round(xyz, 3)} failed: {result.outcome} {result.detail}"
        )
    if (
        result.was_limited
    ):  # the plan stopped short of the target: fine if only by a hair
        limited = getattr(getattr(result.record, "command", None), "pose_limited", None)
        shortfall = getattr(limited, "position_shortfall_meters", None)
        if shortfall is None or shortfall > 0.003:
            raise SystemExit(
                f"Move to {np.round(xyz, 3)} stopped short: {result.detail} ({limited or 'path limited'})"
            )


def ik_pose(preview: object, tolerance_m: float) -> ProjectedPose | None:
    """The solved pose if the station hit the target exactly or within tolerance_m; else None.
    An exact answer carries no position_error_meters, so check within_tolerance first."""
    outcome = getattr(preview, "outcome", None)
    pose = getattr(outcome, "pose", None)
    if pose is None:
        return None
    if getattr(outcome, "within_tolerance", False):
        return pose
    return (
        pose if getattr(pose, "position_error_meters", 1.0) < tolerance_m else None
    )  # on the pose, not the outcome


async def descend(lease: Lease, arm: str, xyz: Vec, orient: PoseOrientation) -> None:
    """Descend to grasp height; a plan that stops a few mm short ("limited") is fine here."""
    result = await lease.arm(arm).move_to_pose(
        [float(v) for v in xyz], orient, max_joint_speed=CONTACT
    )
    if not result.completed:
        raise SystemExit(f"descend: {result.outcome} {result.detail}")
    limited = (
        getattr(getattr(result.record, "command", None), "pose_limited", None)
        if result.was_limited
        else None
    )
    shortfall = getattr(limited, "position_shortfall_meters", 0.0) or 0.0
    if shortfall > 0.005:
        raise SystemExit(
            f"descend stopped {shortfall * 1000:.1f} mm short: {result.detail}"
        )


async def tool_xyz(station: StationClient, arm: str) -> np.ndarray:
    tool = (await station.arm(arm).state()).tool
    if tool is None:
        raise SystemExit("No tool pose; is the arm enabled?")
    return np.array(tool.position, float)


async def setup(station: StationClient, lease: Lease, arm: str) -> None:
    state = await station.arm(arm).state()
    if state.active_trip or state.fault:
        raise SystemExit(f"Arm tripped or faulted: {state.active_trip or state.fault}")
    if state.mode != ArmMode.holding:
        # Enable holds the measured pose and refuses while a joint is still moving
        # (an unpowered wrist droops); give it a moment to settle and retry.
        for attempt in range(4):
            enabled = await station.arm(arm).enable()
            if enabled.completed:
                return
            log(f"enable attempt {attempt + 1}: {enabled.detail}")
            if "Moved during enable" not in (enabled.detail or ""):
                break
            await asyncio.sleep(1.0)
        raise SystemExit(
            f"Could not enable: {enabled.outcome} {enabled.detail}. Rest the arm in a still "
            "pose (gripper on the table or held steady), hands off, then rerun."
        )


async def open_gripper(station: StationClient, lease: Lease, arm: str) -> None:
    """Open and confirm. After a stall the station latches the gripper and ignores goals on
    the same side until stop() (HANDOFF.md), so clear it first and check the result."""
    opening = 0.0
    for attempt in range(2):
        await station.arm(arm).stop()
        await lease.arm(arm).set_gripper(OPEN, max_joint_speed=GRIPPER_FAST)
        opening = (await station.arm(arm).state()).gripper_opening or 0.0
        if opening > OPEN - 0.25:
            return
        log(f"gripper only opened to {opening:.2f} (attempt {attempt + 1})")
    raise SystemExit(f"gripper would not open (opening {opening:.2f}); not continuing")


# jaw_yaw 90 deg: jaws close left-right (fixed jaw on the right) with wrist roll near its rest
# angle; 0 deg closed front-back and needed a ~95 deg wrist twist.
DOWN = GraspOrientation(approach=NamedApproach.down, jaw_yaw_radians=math.pi / 2)


# ---------------------------------------------------------------- teach


async def teach(args: argparse.Namespace) -> None:
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick teach") as lease:
            await setup(station, lease, arm)
            hover = np.array([*START_XY, HOVER_Z])
            log("moving to hover (jaws down)")
            await move(lease, arm, hover, DOWN, SERVO)
            quat = tool_of(await station.arm(arm).state()).quaternion
            orient = QuaternionOrientation(quaternion=quat)
            await open_gripper(station, lease, arm)
            log("descending to grasp height")
            await move(lease, arm, [*START_XY, GRASP_Z], orient, CONTACT)
            prompt = (
                "\nPlace the box between the open jaws: right jaw 0.5-1 cm right of the box's\n"
                "right edge, centred front-to-back. Take your hand away, then "
            )
            go_file = os.environ.get("FAST_PICK_GO_FILE")
            if go_file:  # run from a background shell: continue when this file appears
                log(prompt + f"create {go_file}")
                while not Path(go_file).exists():
                    await asyncio.sleep(0.2)
                Path(go_file).unlink()
            else:
                await asyncio.to_thread(input, prompt + "press Enter. ")
            log("lifting straight up to hover")
            await move(lease, arm, hover, orient, SERVO)
            image = await frame(station)
            size = (image.shape[1], image.shape[0])
            box = await detect_box(image, args.label)
            log(f"box at hover: {box}")
            h, w = image.shape[:2]
            if min(box[0], box[1]) <= 2 or box[2] >= w - 3 or box[3] >= h - 3:
                cv2.imwrite(str(HERE / "fast_pick_clipped.jpg"), image)
                raise SystemExit(
                    f"box touches the image edge at hover {HOVER_Z} m (saved fast_pick_clipped.jpg); lower HOVER_Z"
                )
            tracker = Tracker(image, box)
            base = feature(box)

            jacobian = np.zeros((2, 2))  # pixels per metre: columns = world x, y
            for axis in (0, 1):
                probe = hover.copy()
                probe[axis] += PROBE_M[axis]
                await move(lease, arm, probe, orient, SERVO)
                moved, score = tracker.update(await frame(station, size))
                if score < 0.5:
                    raise SystemExit(
                        f"lost the box during the probe (score {score:.2f})"
                    )
                jacobian[:, axis] = (feature(moved) - base) / PROBE_M[axis]
                await move(lease, arm, hover, orient, SERVO)
                tracker.update(await frame(station, size))
            log(f"pixels per metre (x, y columns):\n{np.round(jacobian)}")
            if abs(np.linalg.det(jacobian)) < 1e3:
                raise SystemExit(
                    "probe moves barely moved the box in the image; check the camera"
                )

            LOG_DIR.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(LOG_DIR / "teach_hover.jpg"), image)
            cv2.imwrite(
                str(TEMPLATE_FILE),
                cv2.cvtColor(
                    image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
                ),
            )
            TEACH_FILE.write_text(
                json.dumps(
                    {
                        "image_size": size,
                        "target_feature_px": base.tolist(),
                        "box_size_px": [box[2] - box[0], box[3] - box[1]],
                        "jacobian_px_per_m": jacobian.tolist(),
                        "quaternion": list(quat),
                        "hover_z": HOVER_Z,
                        "grasp_z": GRASP_Z,
                        "label": args.label,
                    },
                    indent=2,
                )
            )
            log(
                f"saved {TEACH_FILE.name}; take the box out from under the arm before a pick"
            )


# ---------------------------------------------------------------- pick


async def pick(args: argparse.Namespace) -> None:  # noqa: C901 - one linear pick script: each stage checks and bails
    taught = json.loads(TEACH_FILE.read_text())
    size = tuple(taught["image_size"])
    target = np.array(taught["target_feature_px"])
    j_inv = np.linalg.inv(np.array(taught["jacobian_px_per_m"]))
    orient = QuaternionOrientation(quaternion=taught["quaternion"])
    timings: dict[str, float] = {}

    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick") as lease:
            await setup(station, lease, arm)
            start = time.perf_counter()
            xyz = await tool_xyz(station, arm)
            if abs(xyz[2] - HOVER_Z) > 0.01:
                log("moving to hover")
                await move(
                    lease,
                    arm,
                    [*xyz[:2], HOVER_Z]
                    if 0.12 < np.hypot(*xyz[:2]) < 0.32
                    else [*START_XY, HOVER_Z],
                    orient,
                    FAST,
                )
                xyz = await tool_xyz(station, arm)

            t = time.perf_counter()
            image = await frame(station, size)
            open_task = None
            if not args.dry_run:  # open at full speed while the model looks
                open_task = asyncio.create_task(open_gripper(station, lease, arm))
            template = None if args.model else taught_template(taught)
            box, score = (
                match_template(image, template) if template is not None else (None, 0.0)
            )
            source = f"local match {score:.2f}"
            if score < LOCAL_MATCH_MIN:
                box = await detect_box(image, args.label)
                source = "vision model" + (
                    f" (local match only {score:.2f})" if template is not None else ""
                )
            timings["vision"] = time.perf_counter() - t
            if box is None:
                raise SystemExit("no box found; not moving")
            log(f"box {box} from {source} in {timings['vision']:.2f}s")
            tracker = Tracker(image, box)
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            marked = image.copy()
            cv2.rectangle(marked, box[:2], box[2:], (0, 255, 0), 2)
            cv2.circle(marked, tuple(int(v) for v in target), 6, (0, 0, 255), -1)
            cv2.imwrite(str(LOG_DIR / "pick_vision.jpg"), marked)

            error = target - feature(box)
            step = np.clip(
                SERVO_GAIN * (j_inv @ error), -SERVO_MAX_STEP_M, SERVO_MAX_STEP_M
            )
            log(
                f"pixel error {np.round(error)} -> first step {np.round(step * 1000)} mm"
            )
            goal_xy = xyz[:2] + j_inv @ error  # full (gain 1) estimate of the grasp XY
            print("\n  plan                         target (mm)            speed")
            plan = [
                ("servo to above box", [*goal_xy, HOVER_Z], SERVO),
                (
                    "descend to grasp height",
                    [goal_xy[0], goal_xy[1] + GRASP_SHIFT_Y, GRASP_Z],
                    CONTACT,
                ),
                ("lift (gripper may tilt)", [*goal_xy, LIFT_Z], CONTACT),
            ]
            for name, pose, speed in plan:
                preview = await station.arm(arm).preview_pose(
                    list(map(float, pose)), None if name.startswith("lift") else orient
                )
                outcome = getattr(preview, "outcome", None)
                ok = getattr(outcome, "within_tolerance", False)
                print(
                    f"  {name:28} {np.round(np.array(pose) * 1000).astype(int)!s:22} {speed} rad/s  "
                    f"{'ok' if ok else 'NOT OK: ' + str(getattr(outcome, 'reason', preview))}"
                )
                if not ok and not name.startswith("lift"):
                    raise SystemExit(f"preview failed for '{name}'; not moving")
            print()
            if args.dry_run:
                log("dry run: stopping before any servo or grasp motion")
                return
            if open_task is not None:
                await open_task

            t = time.perf_counter()
            for i in range(SERVO_MAX_ITERS):
                if np.max(np.abs(error)) <= SERVO_TOL_PX:
                    break
                xyz = xyz + np.array([*step, 0.0])
                await move(lease, arm, xyz, orient, SERVO)
                box, score = tracker.update(await frame(station, size))
                if score < 0.5:
                    raise SystemExit(
                        f"tracker lost the box (score {score:.2f}); rerun pick"
                    )
                error = target - feature(box)
                step = np.clip(
                    SERVO_GAIN * (j_inv @ error), -SERVO_MAX_STEP_M, SERVO_MAX_STEP_M
                )
                log(f"servo {i + 1}: error {np.round(error)} px (match {score:.2f})")
            else:
                raise SystemExit("servo did not converge; not descending")
            timings["servo"] = time.perf_counter() - t

            t = time.perf_counter()
            await descend(lease, arm, [xyz[0], xyz[1] + GRASP_SHIFT_Y, GRASP_Z], orient)
            timings["descend"] = time.perf_counter() - t

            if args.check:
                t = time.perf_counter()
                try:
                    answer = await asyncio.wait_for(
                        ask_json(
                            CHECK_PROMPT.format(label=args.label),
                            await frame(station, size),
                        ),
                        CHECK_BUDGET_S,
                    )
                    timings["check"] = time.perf_counter() - t
                    log(f"check {answer} in {timings['check']:.2f}s")
                    if answer.get("between_jaws") is False:
                        await move(lease, arm, [*xyz[:2], HOVER_Z], orient, FAST)
                        raise SystemExit(
                            "check says the box is not between the jaws; backed off"
                        )
                except TimeoutError:
                    log(f"check skipped: model slower than {CHECK_BUDGET_S}s")

            t = time.perf_counter()
            opening = await close_on_object(station, lease, arm)
            timings["close"] = time.perf_counter() - t
            log(f"closed: opening {opening}")
            if opening is None:  # reached the target: nothing between the jaws
                await lease.arm(arm).set_gripper(OPEN, max_joint_speed=GRIPPER_FAST)
                await move(lease, arm, [*xyz[:2], HOVER_Z], orient, FAST)
                raise SystemExit("closed on nothing; reopened and backed off")

            t = time.perf_counter()
            # Jaws-down tops out near 0.14 m, so let the solver tilt the gripper for the lift.
            for z in (LIFT_Z, 0.25, 0.20):
                lift = [*map(float, xyz[:2]), z]
                preview = await station.arm(arm).preview_pose(lift)
                pose = getattr(getattr(preview, "outcome", None), "pose", None)
                if pose is None or not getattr(
                    getattr(preview, "outcome", None), "within_tolerance", False
                ):
                    log(f"lift to {z} m not reachable; trying lower")
                    continue
                result = await lease.arm(arm).move_to_pose(
                    lift,
                    QuaternionOrientation(quaternion=pose.quaternion),
                    max_joint_speed=CONTACT,
                )
                if result.completed and not result.was_limited:
                    break
                log(f"lift to {z} m: {result.outcome} {result.detail}; trying lower")
            timings["lift"] = time.perf_counter() - t
            LAST_PICK_FILE.write_text(json.dumps({"xy": [float(v) for v in xyz[:2]]}))
            timings["total"] = time.perf_counter() - start
            held = (await station.arm(arm).state()).gripper_opening
            log(
                f"lifted, gripper opening {held}; timings "
                + ", ".join(f"{k} {v:.2f}s" for k, v in timings.items())
            )


async def lift_up(station: StationClient, lease: Lease, arm: str, xy: Vec) -> None:
    for z in (LIFT_Z, 0.25, 0.20):
        lift = [*map(float, xy), z]
        preview = await station.arm(arm).preview_pose(lift)
        pose = getattr(getattr(preview, "outcome", None), "pose", None)
        if pose is None or not getattr(
            getattr(preview, "outcome", None), "within_tolerance", False
        ):
            continue
        result = await lease.arm(arm).move_to_pose(
            lift,
            QuaternionOrientation(quaternion=pose.quaternion),
            max_joint_speed=CONTACT,
        )
        if result.completed:
            return
    raise SystemExit("could not lift to 20-30 cm")


async def grab(args: argparse.Namespace) -> None:
    """Close on whatever is between the jaws here and lift."""
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick grab") as lease:
            await setup(station, lease, arm)
            xyz = await tool_xyz(station, arm)
            t0 = time.perf_counter()
            held = await close_on_object(station, lease, arm)
            if held is None:
                await open_gripper(station, lease, arm)
                raise SystemExit("closed on nothing; reopened")
            log(
                f"holding (opening {held:.2f}) after {time.perf_counter() - t0:.2f}s; lifting"
            )
            await lift_up(station, lease, arm, xyz[:2])
            LAST_PICK_FILE.write_text(json.dumps({"xy": [float(v) for v in xyz[:2]]}))
            log("lifted")


async def place(args: argparse.Namespace) -> None:
    """Set the held box back down where it was picked, release, and lift clear."""
    taught = json.loads(TEACH_FILE.read_text())
    orient = QuaternionOrientation(quaternion=taught["quaternion"])
    xy = (
        json.loads(LAST_PICK_FILE.read_text())["xy"]
        if LAST_PICK_FILE.exists()
        else list(START_XY)
    )
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick place") as lease:
            await setup(station, lease, arm)
            log(f"carrying to above {np.round(np.array(xy) * 1000)} mm")
            await move(lease, arm, [*xy, HOVER_Z], orient, CONTACT)
            log("lowering onto the table")
            await move(lease, arm, [*xy, GRASP_Z], orient, CONTACT)
            await open_gripper(station, lease, arm)
            log("released; lifting clear")
            await move(lease, arm, [*xy, HOVER_Z], orient, CONTACT)


async def rest(args: argparse.Namespace) -> None:
    taught = json.loads(TEACH_FILE.read_text())
    orient = QuaternionOrientation(quaternion=taught["quaternion"])
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick rest") as lease:
            await setup(station, lease, arm)
            log(f"moving to ready pose {np.round(np.array(REST_XYZ) * 1000)} mm")
            result = await lease.arm(arm).move_to_pose(
                list(REST_XYZ), orient, max_joint_speed=FAST
            )
            if (
                not result.completed
            ):  # a few mm short (limited) is fine for a ready pose
                raise SystemExit(f"ready pose: {result.outcome} {result.detail}")


# ---------------------------------------------------------------- follow


FOLLOW_STEP_M = 0.02  # per servo step while following
HAND_CLEAR_S = 1.0  # no hand in view this long before picking
BOX_STILL_S = 1.0  # box feature moved < BOX_STILL_PX over this long
BOX_STILL_PX = 6
LOST_MODEL_AFTER_S = 3.0  # box lost (and no hand) this long: ask the vision model once
WORKSPACE = ((0.14, 0.26), (-0.12, 0.12))  # x, y limits for hover while following


def _save_close_trace(history: list[tuple[float, float]]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = history[0][0] if history else 0.0
    (LOG_DIR / "close_trace.json").write_text(
        json.dumps([[round(t - t0, 3), round(o, 4)] for t, o in history])
    )


async def close_on_object(
    station: StationClient, lease: Lease, arm: str
) -> float | None:
    """Close toward CLOSE_TARGET; return the opening as soon as the jaws stop on the object
    (the station takes ~3.5 s to call that a stall), or None if they reach the target empty."""
    task = asyncio.create_task(
        lease.arm(arm).set_gripper(CLOSE_TARGET, max_joint_speed=GRIPPER_FAST)
    )
    history: list[tuple[float, float]] = []
    start = (await station.arm(arm).state()).gripper_opening or 0.0
    moving = (
        False  # don't call it "stopped" before the jaws have actually started closing
    )
    deadline = time.perf_counter() + 6.0
    while True:
        await asyncio.sleep(0.05)
        opening = (await station.arm(arm).state()).gripper_opening or 0.0
        now = time.perf_counter()
        history.append((now, opening))
        if opening < max(CLOSE_TARGET, 0.0) + 0.04:
            await task
            _save_close_trace(history)
            return None
        if not moving:
            moving = opening < start - 0.05
            if not moving and now > deadline:
                raise SystemExit(
                    f"gripper never started closing (opening {opening:.2f})"
                )
            if not moving:
                continue
        recent = [o for t, o in history if now - t <= 0.2]
        # soft TPU jaws keep compressing slowly after contact, so "stopped" = slow, not zero
        if len(history) > 4 and max(recent) - min(recent) < 0.012:
            _save_close_trace(history)
            return opening  # stopped on the object; the grip command keeps squeezing
        if task.done():
            _save_close_trace(history)
            return opening


async def follow(args: argparse.Namespace) -> None:  # noqa: C901 - a real-time control loop kept in one place
    from point_and_pick.hand_detector import HandDetector

    taught = json.loads(TEACH_FILE.read_text())
    size = tuple(taught["image_size"])
    target = np.array(taught["target_feature_px"])
    j_inv = np.linalg.inv(np.array(taught["jacobian_px_per_m"]))
    orient = QuaternionOrientation(quaternion=taught["quaternion"])
    template = require_template(taught_template(taught))
    hands = HandDetector()
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick follow") as lease:
            await setup(station, lease, arm)
            await open_gripper(station, lease, arm)
            xyz = await tool_xyz(station, arm)
            if abs(xyz[2] - HOVER_Z) > 0.01:
                await move(lease, arm, [*xyz[:2], HOVER_Z], orient, FAST)
                xyz = await tool_xyz(station, arm)
            log("following: move the box; the arm waits while your hand is in view")
            last_hand = time.perf_counter()
            last_seen = time.perf_counter()
            armed = (
                args.immediate
            )  # pick only after the box has been moved at least once
            observing = False
            first_feat = None
            previous_small = None
            arm_moved_at = 0.0
            xyz[2] = HOVER_Z
            track: list[tuple[float, np.ndarray]] = []
            state = ""
            while True:
                image = await frame(station, size)
                now = time.perf_counter()
                hand = hands.find(image, now)
                # Motion anywhere in view (a hand MediaPipe misses from above) also counts as
                # "not clear"; ignore it just after the arm itself moved.
                small = cv2.GaussianBlur(
                    cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2GRAY),
                    (5, 5),
                    0,
                )
                if (
                    previous_small is not None
                    and now - arm_moved_at > 0.4
                    and float(np.mean(cv2.absdiff(small, previous_small))) > 3.0
                ):
                    last_hand = now
                previous_small = small
                if hand is not None:
                    last_hand = now
                    if not armed:
                        log("hand seen: will pick once it is clear")
                    armed = True
                feat = np.zeros(2)  # set below whenever the box is seen (score >= 0.5)
                box, score = match_template(image, template)
                if score >= 0.5:
                    last_seen = now
                    observing = False
                    feat = feature(box)
                    track = [(t, f) for t, f in track if now - t <= BOX_STILL_S] + [
                        (now, feat)
                    ]
                    if first_feat is None:
                        first_feat = feat
                    if not armed and np.max(np.abs(feat - first_feat)) > 40:
                        log("box moved: will pick once your hand is clear")
                        armed = True
                elif (
                    hand is None
                    and now - last_hand > 0.5
                    and now - last_seen > OBSERVE_AFTER_LOST_S
                    and not observing
                ):
                    log("box lost: going back to the observe pose to look")
                    result = await lease.arm(arm).move_to_pose(
                        [*START_XY, HOVER_Z], orient, max_joint_speed=FAST
                    )
                    if not result.completed:
                        raise SystemExit(
                            f"observe pose: {result.outcome} {result.detail}"
                        )
                    xyz = np.array([*START_XY, HOVER_Z])
                    arm_moved_at = time.perf_counter()
                    previous_small = None
                    observing = True
                    last_seen = (
                        time.perf_counter()
                    )  # give the local match a moment here first
                    continue
                elif (
                    hand is None and observing and now - last_seen > LOST_MODEL_AFTER_S
                ):
                    log("box lost; asking the vision model once")
                    try:
                        found = await detect_box(image, args.label)
                    except SystemExit:
                        last_seen = now
                        continue
                    template = cv2.cvtColor(
                        image[found[1] : found[3], found[0] : found[2]],
                        cv2.COLOR_BGR2GRAY,
                    )
                    last_seen = now
                    observing = False
                    if not armed:
                        log(
                            "box re-found after being moved: will pick once your hand is clear"
                        )
                    armed = True
                    continue
                hand_clear = now - last_hand >= HAND_CLEAR_S
                status = (
                    "hand in view: holding"
                    if hand is not None
                    else ("box lost" if score < 0.5 else "tracking")
                )
                if status != state:
                    log(status)
                    state = status
                if hand is not None or score < 0.5:
                    await asyncio.sleep(0.03)
                    continue
                error = target - feat
                if np.max(np.abs(error)) > SERVO_TOL_PX:
                    step = np.clip(
                        SERVO_GAIN * (j_inv @ error), -FOLLOW_STEP_M, FOLLOW_STEP_M
                    )
                    goal = xyz + np.array([*step, 0.0])
                    goal[0] = np.clip(goal[0], *WORKSPACE[0])
                    goal[1] = np.clip(goal[1], *WORKSPACE[1])
                    if np.allclose(goal, xyz):
                        log("box is outside the follow area; waiting")
                        await asyncio.sleep(0.5)
                        continue
                    result = await lease.arm(arm).move_to_pose(
                        [float(v) for v in goal], orient, max_joint_speed=SERVO
                    )
                    if (
                        not result.completed
                    ):  # limited (a few mm short) is fine while following
                        raise SystemExit(
                            f"follow step: {result.outcome} {result.detail}"
                        )
                    xyz = goal
                    arm_moved_at = time.perf_counter()
                    previous_small = None
                    track = []
                    continue
                still = (
                    len(track) > 3
                    and now - track[0][0] >= BOX_STILL_S * 0.9
                    and max(np.max(np.abs(f - track[-1][1])) for _, f in track)
                    < BOX_STILL_PX
                )
                if not (armed and hand_clear and still):
                    await asyncio.sleep(0.03)
                    continue
                log("locked on, hand clear, box still: picking")
                t0 = time.perf_counter()
                await descend(
                    lease, arm, [xyz[0], xyz[1] + GRASP_SHIFT_Y, GRASP_Z], orient
                )
                held = await close_on_object(station, lease, arm)
                if held is None:
                    log("closed on nothing; reopening and following again")
                    await open_gripper(station, lease, arm)
                    await move(lease, arm, [*xyz[:2], HOVER_Z], orient, CONTACT)
                    track = []
                    continue
                log(
                    f"holding (opening {held:.2f}) after {time.perf_counter() - t0:.2f}s; lifting"
                )
                for z in (LIFT_Z, 0.25, 0.20):
                    lift = [*map(float, xyz[:2]), z]
                    preview = await station.arm(arm).preview_pose(lift)
                    pose = getattr(getattr(preview, "outcome", None), "pose", None)
                    if pose is None or not getattr(
                        getattr(preview, "outcome", None), "within_tolerance", False
                    ):
                        continue
                    result = await lease.arm(arm).move_to_pose(
                        lift,
                        QuaternionOrientation(quaternion=pose.quaternion),
                        max_joint_speed=CONTACT,
                    )
                    if result.completed and not result.was_limited:
                        break
                LAST_PICK_FILE.write_text(
                    json.dumps({"xy": [float(v) for v in xyz[:2]]})
                )
                log(
                    f"picked and lifted in {time.perf_counter() - t0:.2f}s from lock-on"
                )
                return


# ---------------------------------------------------------------- PD follow (joint streaming)


PD_KP = 1.6  # 1/s: metres per second per metre of (pixel-derived) position error
PD_KD = 0.25  # s
PD_MAX_SPEED_M_S = 0.08
PD_MAX_LEAD_M = 0.03  # setpoint may lead the measured tool by at most this much
PD_STREAM_JOINT_SPEED = 1.0  # rad/s, fixed for the stream
PD_LOCK_PX = 8
PD_LOCK_S = 0.5
PD_MAX_IK_JUMP_RAD = 0.35


def refine_right_edge(gray: np.ndarray, box: Box) -> float:
    """The box's actual right edge: strongest vertical edge near the matched box's right side,
    so the target follows the real edge even if the template match is a few px off."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    # rows 15-60% of the box: the gripper finger shows near the bottom of the frame;
    # columns +-8% of the width: wider windows caught the finger and the mat's print
    r1, r2 = int(y1 + 0.15 * h), int(y1 + 0.6 * h)
    c1, c2 = max(0, int(x2 - 0.08 * w)), min(gray.shape[1], int(x2 + 0.08 * w))
    if r2 - r1 < 5 or c2 - c1 < 5:
        return float(x2)
    band = cv2.GaussianBlur(gray[r1:r2, c1:c2], (5, 5), 0).astype(np.float32)
    profile = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    return float(c1 + int(np.argmax(profile)))


def inner_left_edge(gray: np.ndarray, box: Box) -> float:
    """For hollow objects (tape rolls): the left wall's inner edge, i.e. the hole's left side.
    Strongest vertical edge between 8% and 50% of the width, in rows around the centre."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    yc = (y1 + y2) / 2
    r1, r2 = int(yc - 0.12 * h), int(yc + 0.12 * h)
    c1, c2 = int(x1 + 0.08 * w), int(x1 + 0.5 * w)
    if r2 - r1 < 4 or c2 - c1 < 6:
        return float(x1 + 0.23 * w)
    band = cv2.GaussianBlur(gray[r1:r2, c1:c2], (5, 5), 0).astype(np.float32)
    profile = np.abs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    return float(c1 + int(np.argmax(profile)))


def wall_feature(gray: np.ndarray, box: Box) -> np.ndarray:
    """Grip the left wall of a hollow object: put its LEFT outer edge where the box's right edge
    goes, so the fixed right jaw lands ~1 cm right of the left edge, inside the hole (user, 2026-11-29)."""
    return np.array([float(box[0]), (box[1] + box[3]) / 2], float)


def pd_feature(gray: np.ndarray, box: Box) -> np.ndarray:
    return np.array([refine_right_edge(gray, box), (box[1] + box[3]) / 2], float)


async def grasp_and_lift(
    station: StationClient,
    lease: Lease,
    arm: str,
    xyz: Vec,
    orient: PoseOrientation,
    thin_wall: bool = False,
) -> bool:
    t0 = time.perf_counter()
    await descend(lease, arm, [xyz[0], xyz[1] + GRASP_SHIFT_Y, GRASP_Z], orient)
    t_desc = time.perf_counter() - t0
    if (
        thin_wall
    ):  # a thin wall lets the jaws close to ~0, indistinguishable from empty: trust it
        await lease.arm(arm).set_gripper(0.0, max_joint_speed=GRIPPER_FAST)
        held = (await station.arm(arm).state()).gripper_opening or 0.0
    else:
        held = await close_on_object(station, lease, arm)
    t_close = time.perf_counter() - t0 - t_desc
    if held is None:
        log("closed on nothing; reopening")
        await open_gripper(station, lease, arm)
        await move(lease, arm, [xyz[0], xyz[1], HOVER_Z], orient, CONTACT)
        return False
    await lift_up(station, lease, arm, xyz[:2])
    LAST_PICK_FILE.write_text(json.dumps({"xy": [float(v) for v in xyz[:2]]}))
    log(
        f"picked: descend {t_desc:.2f}s, close {t_close:.2f}s (opening {held:.2f}), "
        f"lift {time.perf_counter() - t0 - t_desc - t_close:.2f}s"
    )
    return True


OBSERVE_CANDIDATES = [  # back and up, camera tilted forward for a wide view of the table
    ((0.13, 0.0, 0.16), 35),
    ((0.14, 0.0, 0.14), 30),
    ((0.15, 0.0, 0.12), 25),
    ((0.16, 0.0, 0.10), 15),
]
BOX_CENTRE_Z = (
    0.015  # model z of the box's middle (the real table sits ~11 mm below z = 0)
)
_observe_cache: dict = {}


def multiscale_match(
    image: np.ndarray,
    template: np.ndarray,
    scales: tuple[float, ...] = (1.0, 0.85, 0.7, 0.6, 0.5, 0.42, 0.35),
) -> tuple[tuple[int, int, int, int], float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    best = ((0, 0, 0, 0), -1.0)
    for sc in scales:
        t = cv2.resize(template, None, fx=sc, fy=sc)
        if (
            t.shape[0] >= gray.shape[0]
            or t.shape[1] >= gray.shape[1]
            or min(t.shape) < 20
        ):
            continue
        scores = _mask_finger(
            cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED),
            t.shape[1],
            t.shape[0],
            gray.shape[1],
            gray.shape[0],
        )
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score > best[1]:
            best = ((x, y, x + t.shape[1], y + t.shape[0]), float(score))
    return best


def table_point(
    calibration: WristCameraCalibration,
    state: ArmState,
    pixel: tuple[float, float],
    z: float,
) -> np.ndarray | None:
    from point_and_pick.station_frames import tool_pose_of

    tool = tool_pose_of(state)
    if tool is None:
        return None
    origin, direction = calibration.pixel_ray_in_world(tool, pixel)
    if direction[2] >= -1e-3:
        return None
    t = (z - origin[2]) / direction[2]
    return origin + t * direction


async def observe_and_relocate(
    station: StationClient,
    lease: Lease,
    arm: str,
    args: argparse.Namespace,
    template: np.ndarray,
    taught: dict,
    orient: PoseOrientation,
) -> np.ndarray:
    """Back and up to a wide view, find the box, move above it and return its template."""
    from point_and_pick.wrist_camera import WristCameraCalibration

    calibration = _observe_cache.get("calibration") or WristCameraCalibration.load(
        HERE / "calibration/wrist_camera.json"
    )
    _observe_cache["calibration"] = calibration
    if (
        "offset" not in _observe_cache
    ):  # where the box centre sits relative to the tool at the taught hover
        (x2, yc), (w, _h) = taught["target_feature_px"], taught["box_size_px"]
        from point_and_pick.station_frames import ToolPose

        if importlib.util.find_spec("scipy") is None:  # fail early, before any motion
            raise SystemExit("scipy is required for this step: pip install scipy")

        q = taught["quaternion"]
        tool = ToolPose(
            position_m=(START_XY[0], START_XY[1], HOVER_Z), quaternion_xyzw=tuple(q)
        )
        origin, direction = calibration.pixel_ray_in_world(tool, (x2 - w / 2, yc))
        point = origin + (BOX_CENTRE_Z - origin[2]) / direction[2] * direction
        _observe_cache["offset"] = point[:2] - np.array(START_XY)
    if "pose" not in _observe_cache:
        for (x, y, z), tilt in OBSERVE_CANDIDATES:
            a = math.radians(tilt)
            orientation = GraspOrientation(
                approach=ApproachDirection([math.sin(a), 0.0, -math.cos(a)]),
                jaw_yaw_radians=math.pi / 2,
            )
            preview = await station.arm(arm).preview_pose([x, y, z], orientation)
            if getattr(getattr(preview, "outcome", None), "within_tolerance", False):
                _observe_cache["pose"] = ([x, y, z], orientation)
                break
        else:
            _observe_cache["pose"] = ([*START_XY, HOVER_Z], orient)
    position, orientation = _observe_cache["pose"]
    t0 = time.perf_counter()
    result = await lease.arm(arm).move_to_pose(
        position, orientation, max_joint_speed=FAST
    )
    if not result.completed:
        raise SystemExit(f"observe pose: {result.outcome} {result.detail}")
    for attempt in range(40):
        image = await frame(station)
        await asyncio.sleep(0.15)
        second = await frame(station)
        diff = float(
            np.mean(
                cv2.absdiff(
                    cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160, 90)),
                    cv2.resize(cv2.cvtColor(second, cv2.COLOR_BGR2GRAY), (160, 90)),
                )
            )
        )
        if diff > 3.0:  # something (a hand) is moving: don't drop toward it yet
            if attempt % 5 == 0:
                log("motion in the wide view: waiting before dropping to the box")
            continue
        image = second
        state = await station.arm(arm).state()
        box, score = multiscale_match(image, template)
        source = f"local match {score:.2f}"
        if score < LOCAL_MATCH_MIN:
            try:
                box = await detect_box(image, args.label)
                source = "vision model"
            except SystemExit:
                log("no box in the wide view yet; looking again")
                await asyncio.sleep(0.5)
                continue
        centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        point = table_point(calibration, state, centre, BOX_CENTRE_Z)
        if point is None:
            continue
        hover_xy = point[:2] - _observe_cache["offset"]
        hover_xy = np.clip(
            hover_xy,
            [WORKSPACE[0][0], WORKSPACE[1][0]],
            [WORKSPACE[0][1], WORKSPACE[1][1]],
        )
        log(
            f"found the box from the wide view ({source}) at {np.round(point[:2] * 1000)} mm "
            f"in {time.perf_counter() - t0:.2f}s; dropping to hover"
        )
        await move(lease, arm, [*hover_xy, HOVER_Z], orient, FAST)
        if (
            score < LOCAL_MATCH_MIN
        ):  # re-learn its look at hover scale for the PD tracker
            image = await frame(station)
            try:
                found = await detect_box(image, args.label)
                template = cv2.cvtColor(
                    image[found[1] : found[3], found[0] : found[2]], cv2.COLOR_BGR2GRAY
                )
            except SystemExit:
                pass
        return template
    raise SystemExit("could not find the box from the wide view")


async def follow_pd(args: argparse.Namespace) -> None:  # noqa: C901 - a real-time control loop kept in one place
    from point_and_pick.hand_detector import HandDetector
    from point_and_pick.joint_stream import JointStream, StreamEnded

    taught = json.loads(TEACH_FILE.read_text())
    size = tuple(taught["image_size"])
    j_inv = np.linalg.inv(np.array(taught["jacobian_px_per_m"]))
    orient = QuaternionOrientation(quaternion=taught["quaternion"])
    template = require_template(taught_template(taught))
    teach_img = cv2.imread(str(LOG_DIR / "teach_hover.jpg"), cv2.IMREAD_GRAYSCALE)
    if teach_img is None:
        raise SystemExit("teach image missing: run `fast_pick.py teach` first")
    (tx2, tyc), (tw, th) = taught["target_feature_px"], taught["box_size_px"]
    target = pd_feature(
        teach_img, (int(tx2 - tw), int(tyc - th / 2), int(tx2), int(tyc + th / 2))
    )
    log(
        f"target: right edge x {target[0]:.0f} px (teach box said {tx2:.0f}), centre y {target[1]:.0f}"
    )
    hands = HandDetector()

    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick PD follow") as lease:
            await setup(station, lease, arm)
            await open_gripper(station, lease, arm)
            xyz = await tool_xyz(station, arm)
            if abs(xyz[2] - HOVER_Z) > 0.01 or not (
                WORKSPACE[0][0] <= xyz[0] <= WORKSPACE[0][1]
            ):
                await move(lease, arm, [*START_XY, HOVER_Z], orient, FAST)
            armed = args.immediate
            first_feat = None
            while True:  # one stream per approach; leave it to grasp
                joints = list((await station.arm(arm).state()).measured_joints[:5])
                setpoint = (await tool_xyz(station, arm)).copy()
                setpoint[2] = HOVER_Z
                last_err, d_filt, last_t = None, np.zeros(2), None
                lock_since, last_hand = None, time.perf_counter()
                previous_small, frame_i = None, 0
                lost_logged = False
                log(
                    "PD following: move the box; holding while a hand or motion is in view"
                )
                try:
                    async with JointStream(
                        station, lease, arm, joints, PD_STREAM_JOINT_SPEED
                    ) as stream:
                        while True:
                            image = await frame(station, size)
                            now = time.perf_counter()
                            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                            frame_i += 1
                            if frame_i % 3 == 0 and hands.find(image, now) is not None:
                                last_hand = now
                                if not armed:
                                    log("hand seen: will pick once clear")
                                armed = True
                            small = cv2.GaussianBlur(
                                cv2.resize(gray, (160, 90)), (5, 5), 0
                            )
                            box, score = match_template(image, template)
                            moving_arm = (
                                d_filt is not None
                                and np.linalg.norm(
                                    PD_KP
                                    * (
                                        j_inv
                                        @ (
                                            last_err
                                            if last_err is not None
                                            else np.zeros(2)
                                        )
                                    )
                                )
                                > 0.01
                            )
                            if (
                                previous_small is not None
                                and not moving_arm
                                and float(np.mean(cv2.absdiff(small, previous_small)))
                                > 3.0
                            ):
                                last_hand = now
                            previous_small = small
                            hand_clear = now - last_hand >= HAND_CLEAR_S
                            if score < 0.5:
                                # two missed frames in a row = lost: go look from a wide view at once
                                if lost_logged:
                                    break
                                lost_logged = True
                                stream.set_goal(joints)
                                continue
                            lost_logged = False
                            feat = pd_feature(gray, box)
                            if first_feat is None:
                                first_feat = feat
                            if not armed and np.max(np.abs(feat - first_feat)) > 40:
                                log("box moved: will pick once clear")
                                armed = True
                            err = target - feat
                            if (
                                now - last_hand < 0.3
                            ):  # hand or motion: hold position, keep the stream alive
                                stream.set_goal(joints)
                                last_err, last_t = err, now
                                await asyncio.sleep(0.02)
                                continue
                            dt = (
                                0.05
                                if last_t is None
                                else max(0.01, min(0.2, now - last_t))
                            )
                            if last_err is not None:
                                d_filt += (dt / (0.1 + dt)) * (
                                    (err - last_err) / dt - d_filt
                                )
                            last_err, last_t = err, now
                            # pixels -> metres; the sign matches the step servo (move = J^-1 err)
                            v = PD_KP * (j_inv @ err) + PD_KD * (j_inv @ d_filt)
                            speed = np.linalg.norm(v)
                            if speed > PD_MAX_SPEED_M_S:
                                v *= PD_MAX_SPEED_M_S / speed
                            measured = await tool_xyz(station, arm)
                            setpoint[:2] += v * dt
                            lead = setpoint[:2] - measured[:2]
                            if np.linalg.norm(lead) > PD_MAX_LEAD_M:
                                setpoint[:2] = measured[
                                    :2
                                ] + lead * PD_MAX_LEAD_M / np.linalg.norm(lead)
                            setpoint[0] = np.clip(setpoint[0], *WORKSPACE[0])
                            setpoint[1] = np.clip(setpoint[1], *WORKSPACE[1])
                            preview = await station.arm(arm).preview_pose(
                                [float(c) for c in setpoint], orient
                            )
                            pose = ik_pose(preview, 0.003)
                            if pose is not None:
                                candidate = list(pose.joints[:5])
                                if (
                                    max(
                                        abs(a - b)
                                        for a, b in zip(candidate, joints, strict=True)
                                    )
                                    < PD_MAX_IK_JUMP_RAD
                                ):
                                    joints = candidate
                                    stream.set_goal(joints)
                            if np.max(np.abs(err)) <= PD_LOCK_PX:
                                lock_since = lock_since or now
                            else:
                                lock_since = None
                            if (
                                armed
                                and hand_clear
                                and lock_since
                                and now - lock_since >= PD_LOCK_S
                            ):
                                log(
                                    f"locked {PD_LOCK_S}s at error {np.round(err)} px: grasping"
                                )
                                break
                            await asyncio.sleep(0.005)
                except StreamEnded as error:
                    log(f"stream ended: {error}; restarting")
                    continue
                if score < 0.5:  # left the stream because the box is lost
                    log("box lost: backing up to look")
                    template = await observe_and_relocate(
                        station, lease, arm, args, template, taught, orient
                    )
                    armed = True
                    first_feat = None
                    continue
                xyz = await tool_xyz(station, arm)
                if await grasp_and_lift(station, lease, arm, xyz, orient):
                    return


# ---------------------------------------------------------------- continuous follow at 15 cm


TRACK_Z = 0.15
TRACK_TILT_DEG = (
    30  # forward tilt in the arm's radial plane: reaches the most of the area at 15 cm
)
PAN_AXIS_X = 0.0388  # shoulder pan axis, metres in front of the base origin
TRACK_KP = 3.0  # 1/s on the world position error
TRACK_KD = 0.6  # feed-forward gain on the box's own velocity
TRACK_MAX_SPEED = 0.15  # m/s
TRACK_MAX_LEAD = 0.04  # m, setpoint ahead of the measured tool
TRACK_STILL_S = 1.0
TRACK_STILL_M = 0.006


def track_orientation(x: float, y: float) -> GraspOrientation:
    az = math.atan2(y, x - PAN_AXIS_X)
    a = math.radians(TRACK_TILT_DEG)
    return GraspOrientation(
        approach=ApproachDirection(
            [math.cos(az) * math.sin(a), math.sin(az) * math.sin(a), -math.cos(a)]
        ),
        jaw_yaw_radians=az + math.pi / 2,
    )


async def hover_pick(
    station: StationClient,
    lease: Lease,
    arm: str,
    args: argparse.Namespace,
    taught: dict,
    template: np.ndarray,
    orient: PoseOrientation,
    xy: Vec,
    feature_fn: FeatureFn | None = None,
) -> bool:
    """From 15 cm: drop to the 8 cm hover over xy, lock on with the step servo, grasp, lift."""
    size = tuple(taught["image_size"])
    target = np.array(taught["target_feature_px"])
    j_inv = np.linalg.inv(np.array(taught["jacobian_px_per_m"]))
    xyz = np.array([*xy, HOVER_Z])
    await move(lease, arm, xyz, orient, FAST)
    for i in range(SERVO_MAX_ITERS):
        image = await frame(station, size)
        box, score = match_template(image, template)
        if score < LOCAL_MATCH_MIN:
            box = await detect_box(image, args.label)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        err = target - (feature_fn(gray, box) if feature_fn else feature(box))
        if feature_fn and i == 0:
            view = image.copy()
            cv2.line(
                view,
                (int(target[0] - err[0]), 0),
                (int(target[0] - err[0]), view.shape[0]),
                (0, 0, 255),
                2,
            )
            publish_view(view, box, score, "WALL GRIP: red = hole's left edge")
        if np.max(np.abs(err)) <= SERVO_TOL_PX:
            break
        step = np.clip(SERVO_GAIN * (j_inv @ err), -SERVO_MAX_STEP_M, SERVO_MAX_STEP_M)
        xyz = xyz + np.array([*step, 0.0])
        await move(lease, arm, xyz, orient, SERVO)
        log(f"hover servo {i + 1}: error {np.round(err)} px")
    else:
        raise SystemExit(
            f"hover lock-on did not converge (last error {np.round(err)} px)"
        )
    return await grasp_and_lift(station, lease, arm, xyz, orient)


async def track(args: argparse.Namespace) -> None:  # noqa: C901 - a real-time control loop kept in one place
    from point_and_pick.hand_detector import HandDetector
    from point_and_pick.joint_stream import JointStream, StreamEnded
    from point_and_pick.station_frames import ToolPose
    from point_and_pick.wrist_camera import WristCameraCalibration

    taught = json.loads(TEACH_FILE.read_text())
    orient_down = QuaternionOrientation(quaternion=taught["quaternion"])
    hover_template = require_template(taught_template(taught))
    calibration = WristCameraCalibration.load(HERE / "calibration/wrist_camera.json")
    hands = HandDetector()

    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick track") as lease:
            await setup(station, lease, arm)
            await open_gripper(station, lease, arm)
            # Reference: where the image centre lands on the table relative to the tool, at pan 0.
            ref = [0.20, 0.0, TRACK_Z]
            preview = await station.arm(arm).preview_pose(
                ref, track_orientation(*ref[:2])
            )
            if not getattr(
                getattr(preview, "outcome", None), "within_tolerance", False
            ):
                raise SystemExit("15 cm tracking pose not reachable")
            solved = ik_pose(preview, 1.0)
            if solved is None:
                raise SystemExit("15 cm tracking pose not reachable")
            qx, qy, qz, qw = (float(v) for v in solved.quaternion)
            tool = ToolPose(
                position_m=(float(ref[0]), float(ref[1]), float(ref[2])),
                quaternion_xyzw=(qx, qy, qz, qw),
            )
            w, h = (
                calibration.intrinsics.image_width,
                calibration.intrinsics.image_height,
            )
            origin, direction = calibration.pixel_ray_in_world(tool, (w / 2, h / 2))
            centre = origin + (BOX_CENTRE_Z - origin[2]) / direction[2] * direction
            offset0 = (
                np.array(ref[:2]) - centre[:2]
            )  # tool minus image-centre table point, at pan 0
            log(
                f"at 15 cm the camera centre looks {np.round(-offset0 * 1000)} mm ahead of the tool"
            )

            await move(lease, arm, ref, track_orientation(*ref[:2]), FAST)
            for attempt in range(
                5
            ):  # one model call (retried if it misses): learn its look from up here
                image = await frame(station)
                try:
                    box = await detect_box(image, args.label)
                    if finger_overlap(box) > 0.05 and attempt < 4:
                        log(
                            f"first box {box} touches the gripper finger ({finger_overlap(box):.2f}); looking again"
                        )
                        await asyncio.sleep(0.4)
                        continue
                    break
                except SystemExit as miss:
                    log(f"{miss}; looking again")
                    await asyncio.sleep(0.5)
            else:
                raise SystemExit("could not find the box from 15 cm")
            log(f"learned the box at {box} (finger overlap {finger_overlap(box):.2f})")
            template = cv2.cvtColor(
                image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
            )
            log(
                "tracking from 15 cm: move the box around; it picks when your hand is clear and the box is still"
            )

            while True:
                state = await station.arm(arm).state()
                joints = list(state.measured_joints[:5])
                setpoint = np.array(tool_of(state).position[:2])
                box_hist: list[tuple[float, np.ndarray]] = []
                vel = np.zeros(2)
                last_hand, lost = time.perf_counter(), 0
                pick_xy = None
                first_xy = None
                armed = args.immediate
                try:
                    async with JointStream(
                        station, lease, arm, joints, PD_STREAM_JOINT_SPEED
                    ) as stream:
                        frame_i = 0
                        while True:
                            image = await frame(station)
                            state = await station.arm(arm).state()
                            now = time.perf_counter()
                            frame_i += 1
                            if frame_i % 3 == 0 and hands.find(image, now) is not None:
                                last_hand = now
                                armed = True
                            b, score = match_template(image, template)
                            publish_view(
                                image,
                                b,
                                score,
                                "TRACKING 15cm" if score >= 0.5 else "BOX LOST",
                                now - last_hand < 0.3,
                                f"box {np.round(box_hist[-1][1] * 1000).astype(int)} mm"
                                if box_hist
                                else "",
                            )
                            if score < 0.5:
                                lost += 1
                                if lost >= 15:  # ~0.6 s: re-learn from the model once
                                    try:
                                        b = await detect_box(image, args.label)
                                        template = cv2.cvtColor(
                                            image[b[1] : b[3], b[0] : b[2]],
                                            cv2.COLOR_BGR2GRAY,
                                        )
                                    except SystemExit:
                                        pass
                                    lost = 0
                                continue
                            lost = 0
                            if (
                                score > 0.85
                                and frame_i % 20 == 0
                                and finger_overlap(b) < 0.02
                            ):
                                # keep the template current (lighting, slight turns) from clean, confident views
                                template = cv2.cvtColor(
                                    image[b[1] : b[3], b[0] : b[2]], cv2.COLOR_BGR2GRAY
                                )
                            pix = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                            point = table_point(calibration, state, pix, BOX_CENTRE_Z)
                            if point is None:
                                continue
                            box_xy = point[:2]
                            first_xy = box_xy if first_xy is None else first_xy
                            if not armed and np.linalg.norm(box_xy - first_xy) > 0.03:
                                armed = True
                                log(
                                    "box moved: will pick once it is still and your hand is clear"
                                )
                            if box_hist:
                                dt = max(0.01, now - box_hist[-1][0])
                                vel += (dt / (0.15 + dt)) * (
                                    (box_xy - box_hist[-1][1]) / dt - vel
                                )
                            box_hist = [
                                (t, q) for t, q in box_hist if now - t <= TRACK_STILL_S
                            ] + [(now, box_xy)]
                            measured = np.array(tool_of(state).position[:2])
                            az = math.atan2(measured[1], measured[0] - PAN_AXIS_X)
                            rot = np.array(
                                [
                                    [math.cos(az), -math.sin(az)],
                                    [math.sin(az), math.cos(az)],
                                ]
                            )
                            desired = box_xy + rot @ offset0
                            dt = 0.05
                            v = TRACK_KP * (desired - setpoint) + TRACK_KD * vel
                            sp = np.linalg.norm(v)
                            if sp > TRACK_MAX_SPEED:
                                v *= TRACK_MAX_SPEED / sp
                            setpoint = setpoint + v * dt
                            lead = setpoint - measured
                            if np.linalg.norm(lead) > TRACK_MAX_LEAD:
                                setpoint = (
                                    measured
                                    + lead * TRACK_MAX_LEAD / np.linalg.norm(lead)
                                )
                            setpoint = np.clip(setpoint, [0.12, -0.15], [0.28, 0.15])
                            goal = [float(setpoint[0]), float(setpoint[1]), TRACK_Z]
                            pv = await station.arm(arm).preview_pose(
                                goal, track_orientation(*goal[:2])
                            )
                            pose = ik_pose(pv, 0.005)
                            if pose is not None:
                                cand = list(pose.joints[:5])
                                if (
                                    max(
                                        abs(a - c)
                                        for a, c in zip(cand, joints, strict=True)
                                    )
                                    < PD_MAX_IK_JUMP_RAD
                                ):
                                    joints = cand
                                    stream.set_goal(joints)
                            still = (
                                len(box_hist) > 5
                                and now - box_hist[0][0] >= TRACK_STILL_S * 0.9
                                and max(np.linalg.norm(q - box_xy) for _, q in box_hist)
                                < TRACK_STILL_M
                            )
                            if armed and still and now - last_hand >= HAND_CLEAR_S:
                                candidate = box_xy - _hover_offset(calibration, taught)
                                ok = True
                                for z in (HOVER_Z, GRASP_Z):
                                    pv = await station.arm(arm).preview_pose(
                                        [
                                            float(candidate[0]),
                                            float(candidate[1])
                                            + (GRASP_SHIFT_Y if z == GRASP_Z else 0.0),
                                            z,
                                        ],
                                        orient_down,
                                    )
                                    out = getattr(pv, "outcome", None)
                                    near = getattr(
                                        out, "position_error_meters", 1.0
                                    ) < (0.003 if z == HOVER_Z else 0.005)
                                    ok = ok and (
                                        getattr(out, "within_tolerance", False) or near
                                    )  # same allowance as the moves
                                if not ok:
                                    if now - _LAST_LOG.get("track", 0.0) > 3.0:
                                        log(
                                            f"box at {np.round(box_xy * 1000)} mm is outside jaws-down reach: move it closer "
                                            "(about 16-24 cm forward, within 9 cm of centre)"
                                        )
                                        _LAST_LOG["track"] = now
                                    continue
                                pick_xy = candidate
                                log(
                                    f"box still at {np.round(box_xy * 1000)} mm, hand clear: going down"
                                )
                                break
                except StreamEnded as error:
                    log(f"stream ended ({error}); restarting")
                    continue
                if pick_xy is not None:
                    try:
                        if await hover_pick(
                            station,
                            lease,
                            arm,
                            args,
                            taught,
                            hover_template,
                            orient_down,
                            pick_xy,
                        ):
                            return
                    except (
                        SystemExit
                    ) as problem:  # keep tracking rather than exit on one bad attempt
                        log(f"pick attempt stopped: {problem}; back to tracking")
                        await station.arm(arm).stop()
                    await move(
                        lease,
                        arm,
                        [0.20, 0.0, TRACK_Z],
                        track_orientation(0.20, 0.0),
                        FAST,
                    )


def _hover_offset(calibration: WristCameraCalibration, taught: dict) -> np.ndarray:
    """Box centre minus tool xy at the taught 8 cm hover (from the teach image)."""
    from point_and_pick.station_frames import ToolPose

    (x2, yc), (w, _h) = taught["target_feature_px"], taught["box_size_px"]
    tool = ToolPose(
        position_m=(START_XY[0], START_XY[1], HOVER_Z),
        quaternion_xyzw=tuple(taught["quaternion"]),
    )
    origin, direction = calibration.pixel_ray_in_world(tool, (x2 - w / 2, yc))
    point = origin + (BOX_CENTRE_Z - origin[2]) / direction[2] * direction
    return point[:2] - np.array(START_XY)


# ---------------------------------------------------------------- multi-object task (commands from a file)


CMD_FILE = HERE / "runs" / "fast_pick" / "cmd.txt"
OBJECTS: dict[str, ObjectSpec] = {  # per-object grasp settings
    "box": {
        "label": "black and white box",
        "mid_z": 0.014,
        "grasp_z": 0.008,
        "open": 0.5,
        "close_to": 0.20,
    },
    "tape": {
        "label": "round roll of tape",
        "mid_z": 0.0,
        "grasp_z": -0.002,
        "open": 0.6,
        "close_to": 0.0,
        "grip": "wall",
    },  # hollow: pinch the left wall, fixed jaw inside the hole; 2 cm tall: grip low
}
POINT_Z = (
    0.039  # model z: fingertips ~5 cm above the real table (it sits ~11 mm below z = 0)
)
DROP_Z = 0.059  # model z: ~7 cm above the real table
PALM_Z = 0.01  # model z of a palm resting on the table

SCENE_PROMPT = """Top-down photo from a camera on a robot arm. Find these objects on the table:
- "box": a small black and white cardboard box
- "tape": a round roll of tape
Ignore the robot's own gripper finger at the bottom of the image. Reply in JSON only:
{"objects": [{"name": "box" or "tape", "box_2d": [ymin, xmin, ymax, xmax]}]}
box_2d is normalized 0-1000 of the image height/width. Leave out objects you cannot see."""


def skin_hand(
    image: np.ndarray,
) -> tuple[tuple[float, float], tuple[int, int, int, int]] | None:
    """Fallback hand finder (MediaPipe misses hands from above): largest skin blob outside the finger."""
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycc, (0, 138, 80), (255, 175, 128))
    fx1, fy1, fx2, fy2 = (int(v) for v in finger_region(image.shape[1], image.shape[0]))
    mask[fy1:fy2, fx1:fx2] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 12000:
        return None
    m = cv2.moments(c)
    x, y, w, h = cv2.boundingRect(c)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"]), (int(x), int(y), int(w), int(h))


HOVER_PD_KP = 1.8
HOVER_PD_KD = 0.2
HOVER_PD_MAX_SPEED = 0.06  # m/s
HOVER_LOCK_PX = 10
HOVER_LOCK_S = 0.3


async def pd_lock(  # noqa: C901 - a real-time control loop kept in one place
    station: StationClient,
    lease: Lease,
    arm: str,
    taught: dict,
    template: np.ndarray,
    orient: PoseOrientation,
    xy: Vec,
    feature_fn: FeatureFn | None = None,
) -> np.ndarray:
    """Lock the jaws onto the object at hover with a streamed PD loop (local tracker, no model).
    Returns the measured tool position once the pixel error stays under HOVER_LOCK_PX."""
    from point_and_pick.joint_stream import JointStream

    size = tuple(taught["image_size"])
    target = np.array(taught["target_feature_px"])
    j_inv = np.linalg.inv(np.array(taught["jacobian_px_per_m"]))
    await move(lease, arm, [*xy, HOVER_Z], orient, FAST)
    image = await frame(station, size)
    box, score = match_template(image, template)
    if score < 0.45:
        raise SystemExit(f"tracker can't find it at hover (match {score:.2f})")
    state = await station.arm(arm).state()
    joints = list(state.measured_joints[:5])
    setpoint = np.array(tool_of(state).position[:2])
    last_err, d_filt, last_t, lock_since = None, np.zeros(2), None, None
    start_err = None
    last_feat, bad_streak = None, 0
    t0 = time.perf_counter()
    async with JointStream(
        station, lease, arm, joints, PD_STREAM_JOINT_SPEED
    ) as stream:
        while time.perf_counter() - t0 < 8.0:
            image = await frame(station, size)
            now = time.perf_counter()
            box, score = match_template(
                image, template
            )  # finger-masked; the old Tracker chased the finger
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            feat = feature_fn(gray, box) if feature_fn else feature(box)
            # Outlier frames (weak match, or a jump no real motion could make in one frame) are skipped;
            # one such frame once tripped the divergence guard while the loop was converging.
            if score < 0.5 or (
                last_feat is not None and np.max(np.abs(feat - last_feat)) > 80
            ):
                bad_streak += 1
                if bad_streak > 15:
                    raise SystemExit(f"PD lock lost the object (match {score:.2f})")
                stream.set_goal(joints)
                continue
            bad_streak = 0
            last_feat = feat
            if (
                score > 0.75 and finger_overlap(box) < 0.15
            ):  # adapt: the view changes as the object slides
                template = gray[box[1] : box[3], box[0] : box[2]].copy()
            err = target - feat
            start_err = np.linalg.norm(err) if start_err is None else start_err
            if (
                np.linalg.norm(err) > start_err + 120
            ):  # diverging on a good match: wrong direction
                raise SystemExit(
                    f"PD lock diverging (error {np.round(err)} px from {start_err:.0f}); stopping"
                )
            publish_view(
                image, box, score, f"PD LOCK err {np.round(err).astype(int)} px"
            )
            dt = 0.05 if last_t is None else max(0.01, min(0.2, now - last_t))
            if last_err is not None:
                d_filt += (dt / (0.08 + dt)) * ((err - last_err) / dt - d_filt)
            last_err, last_t = err, now
            v = HOVER_PD_KP * (j_inv @ err) + HOVER_PD_KD * (j_inv @ d_filt)
            sp = np.linalg.norm(v)
            if sp > HOVER_PD_MAX_SPEED:
                v *= HOVER_PD_MAX_SPEED / sp
            measured = np.array(tool_of(await station.arm(arm).state()).position[:2])
            setpoint = setpoint + v * dt
            if now - _LAST_LOG.get("pd_dbg", 0.0) > 0.25:
                log(
                    f"PD dbg: err {np.round(err).astype(int)} px  v {np.round(v * 1000).astype(int)} mm/s  "
                    f"setpoint {np.round(setpoint * 1000).astype(int)}  measured {np.round(measured * 1000).astype(int)} mm  match {score:.2f}"
                )
                _LAST_LOG["pd_dbg"] = now
            lead = setpoint - measured
            if np.linalg.norm(lead) > 0.02:
                setpoint = measured + lead * 0.02 / np.linalg.norm(lead)
            pv = await station.arm(arm).preview_pose(
                [float(setpoint[0]), float(setpoint[1]), HOVER_Z], orient
            )
            pose = ik_pose(
                pv, 0.008
            )  # closed loop: a few mm short is corrected next frame
            ik_err = (
                getattr(
                    getattr(getattr(pv, "outcome", None), "pose", None),
                    "position_error_meters",
                    0.0,
                )
                or 0.0
            )
            if pose is not None:
                cand = list(pose.joints[:5])
                if (
                    max(abs(a - c) for a, c in zip(cand, joints, strict=True))
                    < PD_MAX_IK_JUMP_RAD
                ):
                    joints = cand
                    stream.set_goal(joints)
                elif now - _LAST_LOG.get("pd_warned", 0.0) > 1:
                    log("PD: IK jump too large; holding")
                    _LAST_LOG["pd_warned"] = now
            elif now - _LAST_LOG.get("pd_warned", 0.0) > 1:
                log(
                    f"PD: no IK for {np.round(setpoint * 1000)} mm (error {ik_err * 1000:.1f} mm)"
                )
                _LAST_LOG["pd_warned"] = now
            if np.max(np.abs(err)) <= HOVER_LOCK_PX:
                lock_since = lock_since or now
                if now - lock_since >= HOVER_LOCK_S:
                    log(f"PD locked in {now - t0:.2f}s (error {np.round(err)} px)")
                    break
            else:
                lock_since = None
        else:
            raise SystemExit(
                f"PD lock timed out (error {np.round(last_err) if last_err is not None else '?'} px)"
            )
    await asyncio.sleep(0.15)  # the stream's stop settles
    return await tool_xyz(station, arm)


class Task:
    def __init__(
        self, station: StationClient, lease: Lease, arm: str, args: argparse.Namespace
    ) -> None:
        from point_and_pick.hand_detector import HandDetector
        from point_and_pick.wrist_camera import WristCameraCalibration

        self.station, self.lease, self.arm, self.args = station, lease, arm, args
        self.taught = json.loads(TEACH_FILE.read_text())
        self.orient_down = QuaternionOrientation(quaternion=self.taught["quaternion"])
        self.calibration = WristCameraCalibration.load(
            HERE / "calibration/wrist_camera.json"
        )
        self.hands = HandDetector()
        self.objects: dict[
            str, dict
        ] = {}  # name -> {"xy", "template"(observe view), "hover_template"}
        self.hover_offset = _hover_offset(self.calibration, self.taught)

    async def observe_pose(self) -> None:
        await move(
            self.lease,
            self.arm,
            [0.20, 0.0, TRACK_Z],
            track_orientation(0.20, 0.0),
            FAST,
        )

    async def world_of(self, pixel: tuple[float, float], z: float) -> np.ndarray | None:
        state = await self.station.arm(self.arm).state()
        return table_point(self.calibration, state, pixel, z)

    async def start(self) -> None:
        await self.observe_pose()
        image = await frame(self.station)
        answer = await ask_json(SCENE_PROMPT, image)
        h, w = image.shape[:2]
        view = image.copy()
        for obj in answer.get("objects", []):
            name = obj.get("name")
            if name not in OBJECTS:
                continue
            ymin, xmin, ymax, xmax = obj["box_2d"]
            box = (
                int(xmin * w / 1000),
                int(ymin * h / 1000),
                int(xmax * w / 1000),
                int(ymax * h / 1000),
            )
            if finger_overlap(box, w, h) > 0.35:
                continue
            point = await self.world_of(
                ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), OBJECTS[name]["mid_z"]
            )
            if point is None:
                continue  # its line of sight doesn't meet the table
            template = cv2.cvtColor(
                image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
            )
            self.objects[name] = {
                "xy": point[:2],
                "template": template,
                "hover_template": None,
            }
            cv2.rectangle(view, box[:2], box[2:], (0, 220, 0), 3)
            cv2.putText(
                view,
                f"{name} {np.round(point[:2] * 1000).astype(int)}",
                (box[0], max(30, box[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 220, 0),
                3,
            )
            log(f"{name}: at {np.round(point[:2] * 1000)} mm (image box {box})")
        publish_view(
            view,
            status="SCENE: " + ", ".join(self.objects)
            if self.objects
            else "SCENE: nothing found",
        )
        if self.objects.get("box") and self.objects["box"]["hover_template"] is None:
            self.objects["box"]["hover_template"] = taught_template(self.taught)

    async def refresh(self, name: str) -> np.ndarray:
        """Fresh position of an object from the observe pose (local match, model as fallback)."""
        await self.observe_pose()
        image = await frame(self.station)
        obj = self.objects.get(name)
        box, score = match_template(image, obj["template"]) if obj else (None, 0.0)
        if score < LOCAL_MATCH_MIN:
            box = await detect_box(image, OBJECTS[name]["label"])
            score = 1.0
            template = cv2.cvtColor(
                image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
            )
            obj = self.objects.setdefault(name, {"hover_template": None})
            obj["template"] = template
        if box is None or obj is None:
            raise SystemExit(f"can't find the {name}")
        publish_view(image, box, score, f"{name.upper()} located")
        point = await self.world_of(
            ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), OBJECTS[name]["mid_z"]
        )
        if point is None:
            raise SystemExit(f"the {name}'s line of sight doesn't meet the table")
        obj["xy"] = point[:2]
        log(f"{name} at {np.round(point[:2] * 1000)} mm")
        return point[:2]

    async def point(self, name: str) -> None:
        xy = await self.refresh(name)
        await self.lease.arm(self.arm).set_gripper(0.0, max_joint_speed=GRIPPER_FAST)
        await move(self.lease, self.arm, [*xy, POINT_Z + 0.04], self.orient_down, FAST)
        await move(self.lease, self.arm, [*xy, POINT_Z], self.orient_down, FAST)
        log(f"pointing at the {name}")
        await asyncio.sleep(1.0)
        await move(self.lease, self.arm, [*xy, POINT_Z + 0.04], self.orient_down, FAST)
        await self.observe_pose()
        await self.station.arm(
            self.arm
        ).stop()  # clear the gripper latch for the next open

    async def hand_over(self, name: str) -> None:
        cfg = OBJECTS[name]
        xy = await self.refresh(name)
        hover_xy = xy - self.hover_offset
        global OPEN, GRASP_Z, CLOSE_TARGET
        OPEN, GRASP_Z, CLOSE_TARGET = cfg["open"], cfg["grasp_z"], cfg["close_to"]
        await open_gripper(self.station, self.lease, self.arm)
        obj = self.objects[name]
        saved = HERE / f"fast_pick_hover_{name}.png"
        if obj.get("hover_template") is None and saved.exists():
            obj["hover_template"] = cv2.imread(str(saved), cv2.IMREAD_GRAYSCALE)
        if (
            obj.get("hover_template") is None
        ):  # first time at hover for this object: learn its look here
            await move(
                self.lease, self.arm, [*hover_xy, HOVER_Z], self.orient_down, FAST
            )
            image = await frame(self.station)
            box = await detect_box(image, cfg["label"])
            obj["hover_template"] = cv2.cvtColor(
                image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
            )
            cv2.imwrite(str(saved), obj["hover_template"])
            log(f"learned the {name} at hover: {box} (saved {saved.name})")
        feature_fn = wall_feature if cfg.get("grip") == "wall" else None
        global GRASP_SHIFT_Y
        GRASP_SHIFT_Y = (
            0.0 if feature_fn else -0.010
        )  # wall grip: the edge itself sets the ~1 cm
        xyz = await pd_lock(
            self.station,
            self.lease,
            self.arm,
            self.taught,
            require_template(obj.get("hover_template")),
            self.orient_down,
            hover_xy,
            feature_fn,
        )
        picked = await grasp_and_lift(
            self.station,
            self.lease,
            self.arm,
            xyz,
            self.orient_down,
            thin_wall=bool(feature_fn),
        )
        if not picked:
            raise SystemExit(f"missed the {name}")
        log(f"holding the {name} up; put your hand under the camera")
        await self.observe_pose()
        await self.give_to_hand(name)

    async def find_hand(
        self, image: np.ndarray, now: float
    ) -> tuple[tuple[float, float], str] | tuple[None, None]:
        hand = self.hands.find(image, now)
        if hand is not None:
            return hand.palm_center_px, "mediapipe"
        skin = skin_hand(image)
        return (skin[0], "skin") if skin else (None, None)

    async def give_to_hand(self, name: str) -> None:
        steady: list[tuple[float, np.ndarray]] = []
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 60:
            image = await frame(self.station)
            now = time.perf_counter()
            palm, source = await self.find_hand(image, now)
            if palm is None:
                publish_view(image, status=f"WAITING FOR HAND (holding {name})")
                steady = []
                await asyncio.sleep(0.05)
                continue
            point = await self.world_of(palm, PALM_Z)
            if point is None:
                continue
            box = (palm[0] - 40, palm[1] - 40, palm[0] + 40, palm[1] + 40)
            publish_view(
                image,
                box,
                None,
                f"HAND ({source}) at {np.round(point[:2] * 1000).astype(int)} mm",
                True,
            )
            steady = [(t, q) for t, q in steady if now - t <= 0.5] + [(now, point[:2])]
            if (
                len(steady) >= 3
                and now - steady[0][0] >= 0.4
                and max(np.linalg.norm(q - point[:2]) for _, q in steady) < 0.02
            ):
                drop_xy = np.clip(point[:2], [0.12, -0.15], [0.28, 0.15])
                drop_z = max(DROP_Z, PALM_Z + 0.03)
                log(
                    f"hand still at {np.round(drop_xy * 1000)} mm ({source}): lowering to drop"
                )
                result = await self.lease.arm(self.arm).move_to_pose(
                    [float(drop_xy[0]), float(drop_xy[1]), float(drop_z)],
                    self.orient_down,
                    max_joint_speed=FAST,
                )
                if not result.completed:
                    log(
                        f"drop pose: {result.outcome} {result.detail}; retrying from above"
                    )
                    await self.observe_pose()
                    steady = []
                    continue
                await self.station.arm(self.arm).stop()
                await self.lease.arm(self.arm).set_gripper(
                    0.9, max_joint_speed=GRIPPER_FAST
                )
                log(f"dropped the {name} on your hand")
                await asyncio.sleep(0.5)
                await self.observe_pose()
                self.objects.pop(name, None)
                return
            await asyncio.sleep(0.03)
        raise SystemExit("no steady hand within 60 s; still holding the object")


async def task(args: argparse.Namespace) -> None:
    CMD_FILE.parent.mkdir(parents=True, exist_ok=True)
    CMD_FILE.unlink(missing_ok=True)
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("fast pick task") as lease:
            await setup(station, lease, arm)
            t = Task(station, lease, arm, args)
            await t.observe_pose()
            log(
                f"ready at the observe pose; commands via {CMD_FILE.name}: start | point <box|tape> | hand <box|tape> | quit"
            )
            while True:
                if not CMD_FILE.exists():
                    await asyncio.sleep(0.1)
                    continue
                command = CMD_FILE.read_text().strip().lower().split()
                CMD_FILE.unlink()
                if not command:
                    continue
                log(f"command: {' '.join(command)}")
                t0 = time.perf_counter()
                try:
                    if command[0] == "quit":
                        return
                    if command[0] == "start":
                        await t.start()
                    elif (
                        command[0] == "point"
                        and len(command) > 1
                        and command[1] in OBJECTS
                    ):
                        await t.point(command[1])
                    elif (
                        command[0] == "hand"
                        and len(command) > 1
                        and command[1] in OBJECTS
                    ):
                        await t.hand_over(command[1])
                    else:
                        log("unknown command")
                        continue
                    log(f"done: {' '.join(command)} in {time.perf_counter() - t0:.1f}s")
                except SystemExit as problem:
                    log(f"FAILED: {' '.join(command)}: {problem}")
                    await station.arm(arm).stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "mode",
        choices=[
            "teach",
            "pick",
            "place",
            "rest",
            "follow",
            "follow-pd",
            "grab",
            "track",
            "task",
        ],
    )
    parser.add_argument(
        "--immediate",
        action="store_true",
        help="follow: pick without waiting to see a hand first",
    )
    parser.add_argument(
        "--model",
        action="store_true",
        help="pick: always ask the vision model (skip the local match)",
    )
    parser.add_argument("--label", default="black and white box")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="pick: vision and first step only, no servo/grasp",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=f"pick: ask the model at grasp height (skipped if > {CHECK_BUDGET_S}s)",
    )
    args = parser.parse_args()
    run = {
        "teach": teach,
        "pick": pick,
        "place": place,
        "rest": rest,
        "follow": follow,
        "follow-pd": follow_pd,
        "grab": grab,
        "track": track,
        "task": task,
    }[args.mode]
    from hebbian_rua.client.station_types import LeaseHeldElsewhere

    try:
        for attempt in range(
            6
        ):  # a just-killed run's lease takes a few seconds to clear
            try:
                asyncio.run(run(args))
                break
            except LeaseHeldElsewhere as held:
                if attempt == 5:
                    raise
                print(f"{held}; retrying in 2 s", flush=True)
                time.sleep(2)
    except KeyboardInterrupt:
        print("\nInterrupted: stopping the arm (it holds its pose).")

        async def stop() -> None:
            async with StationClient() as station:
                await station.arm(await station.resolve_arm_name(None)).stop()

        asyncio.run(stop())
        sys.exit(130)


if __name__ == "__main__":
    main()
