"""Full demo run: say hi, idle at the observe pose, "which one is the X", "give me the X".

Type commands in this terminal (a voice front end can feed the same lines later):

    hi                      wave at the robot: it follows your hand with its camera (ends when
                            your hand has been gone 2 s, then it goes to the observe pose)
    which one is the X      lock on X with PD and point ~2 cm above it, then back to observe
    give me the X           lock on X, grab it, bring it up, follow your hand, drop it on it
    scan / list             re-scan the table now / print what it knows
    observe                 go to the observe pose
    quit                    stop (the arm holds; demo.sh then shuts the station down)

Speed: a background scene agent (iPhone camera + wrist camera + gpt-6-luna) works out the
objects -- names, sizes, solid or hollow, wrist-view look and table position -- while you say
hi and while it idles, so a command goes straight to the PD lock with no model call.

Run through demo.sh (station with the wrist and iPhone cameras, live window, this script).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import fast_pick as fp
import numpy as np
from fast_pick import log
from scipy.spatial.transform import Rotation  # ty: ignore[import-not-found] - optional demo dependency, not in examples/python

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Lease

if TYPE_CHECKING:
    from phone_feed import PhoneFeed
    from point_and_pick.wrist_camera import WristCameraCalibration

    from hebbian_rua.client.contract.station_api import ArmState

Joints = Sequence[float] | np.ndarray
"""Joint angles or a point: a list or an array."""

SCENE_CAMERA = (
    "phone_scene"  # iPhone over LiveKit: demo.sh shows a QR invite labelled "scene"
)
OBSERVE = (0.20, 0.0, fp.TRACK_Z)
BOB_M = 0.006  # breathing: +-6 mm up and down
BOB_PERIOD_S = 4.5  # one slow breath
HI_CANDIDATES = [  # look forward at the person: tool position, forward tilt from straight down
    ((0.16, 0.0, 0.20), 75),
    ((0.17, 0.0, 0.19), 65),
    ((0.18, 0.0, 0.17), 55),
    ((0.20, 0.0, 0.15), 40),
]
HI_HAND_DEPTH_M = 0.40  # assumed distance from the camera to a waving hand
HI_GONE_S = 2.0
HAND_MAX_DIST_M = 0.30  # ignore hands farther than this from the wrist camera (people in the background)
PALM_LENGTH_M = 0.095  # adult wrist to middle-finger knuckle, for the distance estimate
HAND_WIDTH_M = 0.08  # minimum hand size for the skin-colour fallback
HAND_PLANE_Z = 0.03  # model z of a hand held just above the table for the hand-over
DROP_Z = 0.059  # ~7 cm above the real table (it sits ~11 mm below model z = 0)
READY_OPENING = (
    0.6  # jaws wait open at the observe pose, so a grab doesn't wait for them
)
TABLE_OFFSET = 0.011  # real table is this far below model z = 0 (camera calibration)
SCAN_EVERY_S = 6.0
SIDE_PICK_ABOVE_MM = (
    50  # taller than this: approach from the side; otherwise from the top
)
TOP_SHIFT_SOLID = (
    -0.020
)  # robot's right: the jaw clipped the box edge at -0.010 (2026-11-29 demo run)
TOP_SHIFT_WALL = -0.010  # wall grip: the fixed jaw clipped the tape wall at 0.0
SIDE_TILTS_DEG = (
    0,
    15,
    30,
    45,
    60,
    75,
)  # side approach, degrees below horizontal (SO-101 can't reach low + flat)
FIRST_HOVER_SLACK_M = (
    0.012  # first hover move may stop this short at the edge of reach; PD corrects
)
DIRECT_GRASP = True  # grasp from the calibrated first sighting: no re-detection or PD at hover ("precise on" = PD)
SOLID_EDGE_MARGIN_M = (
    0.010  # fixed (right) jaw this far right of a solid object's right edge
)
WALL_INSET_M = 0.012  # hollow: fixed jaw this far inside the left edge, i.e. in the hole next to the left wall
PHONE_CALIBRATION = fp.HERE / "calibration" / "phone_homography.json"
BOARD_SQUARE_M = 0.034  # measured printed ChArUco square
DROP_ZONE = (
    0.22,
    0.0,
)  # where to drop when only the iPhone sees the hand (wrist view blocked by the object)
WRIST_HAND_GRACE_S = (
    1.5  # wrist sees no hand this long while the iPhone does: use the drop zone
)
SIDE_OPEN = 0.85
SIDE_STANDOFF_M = 0.07  # pre-grasp distance in front of the object's near face
MAX_OBJECTS = 5

fp.CONTACT = 0.8  # user: make the pick fast (repo default 0.5 rad/s for contact steps)


# ---------------------------------------------------------------- objects


@dataclass
class Obj:
    name: str
    desc: str = ""
    height_mm: float = 50.0
    width_mm: float = 50.0
    hollow: bool = False
    box: tuple | None = None  # wrist image box at the observe pose
    template: np.ndarray | None = None  # wrist view at the observe pose
    xy: np.ndarray | None = None  # table position, metres
    hover_template: np.ndarray | None = None
    seen_at: float = 0.0
    words: set = field(default_factory=set)
    sighting_state: ArmState | None = (
        None  # arm state when the observe-view box was taken
    )

    def grip(self) -> dict:
        """Grip settings from the estimated size: the box (~50 mm) holds at opening ~0.35."""
        opening = float(np.clip(self.width_mm / 143.0, 0.05, 0.8))
        if (
            self.hollow and self.height_mm <= SIDE_PICK_ABOVE_MM
        ):  # pinch one wall: fixed jaw inside the hole
            return {
                "open": 0.6,
                "close_to": 0.0,
                "feature": "left",
                "shift_y": TOP_SHIFT_WALL,
                "grasp_z": max(
                    -0.002, min(0.35 * self.height_mm, 25) / 1000 - TABLE_OFFSET
                ),
            }
        return {
            "open": float(min(0.9, opening + 0.15)),
            "close_to": max(0.0, opening - 0.15),
            "feature": "right",
            "shift_y": TOP_SHIFT_SOLID,
            "grasp_z": max(
                -0.002,
                float(np.clip(0.35 * self.height_mm, 9, 25)) / 1000 - TABLE_OFFSET,
            ),
        }


def words_of(text: str) -> set:
    stop = {
        "the",
        "a",
        "an",
        "of",
        "one",
        "is",
        "which",
        "me",
        "give",
        "hand",
        "please",
        "that",
        "this",
        "roll",
    }
    return {
        w for w in re.findall(r"[a-z]+", text.lower()) if w not in stop and len(w) > 1
    }


SCENE_PROMPT = """Image 1 is from a fixed iPhone camera looking straight down at a robot's table from above
(a top view).{wrist_line}
List the distinct objects on the table that a small robot gripper could pick up. Ignore the robot
itself, its gripper finger, the black and white checkerboard, cables, laptops, mats, and people.
For each object give:
- "name": 1-3 everyday words ("tape", "box", "marker", "cup")
- "description": colour and shape in a few words
- "height_mm", "width_mm": estimated size
- "hollow": true if it has a through-hole or is ring or cup shaped
- "box_2d": [ymin, xmin, ymax, xmax] in image {box_image}, normalized 0-1000, or null if not visible there
At most {n} objects. JSON only: {{"objects": [...]}}"""


def jpeg_part(image: np.ndarray) -> dict:
    return {
        "type": "input_image",
        "image_url": f"data:image/jpeg;base64,{fp.jpeg_b64(image)}",
    }


async def ask_json_images(prompt: str, images: list[np.ndarray]) -> dict:
    response = await fp._openai().responses.create(
        model=fp.MODEL,
        input=[  # ty: ignore[invalid-argument-type] - plain dicts for the SDK's message TypedDicts
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}]
                + [jpeg_part(i) for i in images],
            }
        ],
    )
    text = response.output_text.strip()
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


# ---------------------------------------------------------------- kinematics helpers


def world_from_tool(state: ArmState) -> np.ndarray:
    t = np.eye(4)
    tool = fp.tool_of(state)
    t[:3, :3] = Rotation.from_quat(tool.quaternion).as_matrix()
    t[:3, 3] = tool.position
    return t


class CameraModel:
    """Wrist camera pose for any joint vector (URDF FK + hand-eye calibration), for the hi phase."""

    def __init__(self, calibration: WristCameraCalibration, state: ArmState) -> None:
        from fit_joint_offsets import DEFAULT_URDF, fk, load_chain

        self.fk, self.chain = fk, load_chain(DEFAULT_URDF)
        q = np.array(state.measured_joints[:5])
        self.gripper_from_tool = np.linalg.inv(fk(self.chain, q)) @ world_from_tool(
            state
        )
        self.tool_from_camera = np.array(calibration.tool_from_camera, float)
        self.k = np.array(calibration.intrinsics.camera_matrix, float)
        self.dist = np.array(calibration.intrinsics.distortion, float)
        self.calibration = calibration

    def world_from_camera(self, q: Joints) -> np.ndarray:
        return (
            self.fk(self.chain, np.asarray(q))
            @ self.gripper_from_tool
            @ self.tool_from_camera
        )

    def project(self, q: Joints, point: Joints) -> np.ndarray:
        cw = np.linalg.inv(self.world_from_camera(q))
        px, _ = cv2.projectPoints(
            np.asarray(point, float).reshape(1, 3),
            cv2.Rodrigues(cw[:3, :3])[0],
            cw[:3, 3],
            self.k,
            self.dist,
        )
        return px.reshape(2)

    def point_along(
        self, q: Joints, pixel: tuple[float, float], depth: float
    ) -> np.ndarray:
        wc = self.world_from_camera(q)
        return wc[:3, 3] + depth * (
            wc[:3, :3] @ self.calibration.direction_in_camera(pixel)
        )


# ---------------------------------------------------------------- the demo


class Demo:
    def __init__(self, station: StationClient, lease: Lease, arm: str) -> None:
        from point_and_pick.hand_detector import HandDetector
        from point_and_pick.wrist_camera import WristCameraCalibration

        self.station, self.lease, self.arm = station, lease, arm
        self.taught = json.loads(fp.TEACH_FILE.read_text())
        self.orient_down = QuaternionOrientation(quaternion=self.taught["quaternion"])
        self.calibration = WristCameraCalibration.load(
            fp.HERE / "calibration/wrist_camera.json"
        )
        self.hover_offset = fp._hover_offset(self.calibration, self.taught)
        self.hands = HandDetector()
        self.objects: dict[str, Obj] = {}
        self.busy = asyncio.Lock()  # held while a command moves the arm
        self.at_observe = False
        self.idle_task: asyncio.Task | None = None
        self.has_scene_camera = False
        self.phone: PhoneFeed | None = None
        """The iPhone over LiveKit, when LIVEKIT_URL is set (main sets it)."""
        self.phone_h: np.ndarray | None = None
        """Overhead iPhone pixel -> table x, y homography ('calibrate')."""
        self._observe_quat: list[float] | None = None
        """The tool orientation at the observe pose (main solves it at start)."""
        self._cam_offset: np.ndarray | None = None
        self.last_scan = 0.0
        self.last_scan_frame: np.ndarray | None = None

    # ---- cameras

    async def wrist(self) -> np.ndarray:
        return await fp.frame(self.station)

    async def scene(self) -> np.ndarray | None:
        """The iPhone frame, if the phone has joined (it can join any time after the QR scan)."""
        phone = self.phone
        if phone is not None:  # direct LiveKit feed (station is local-only)
            image = phone.frame()
            if image is not None and not self.has_scene_camera:
                log(f"iPhone camera joined ({image.shape[1]}x{image.shape[0]})")
                self.has_scene_camera = True
            return image
        try:
            snap = await self.station.camera_jpeg(SCENE_CAMERA)
            image = cv2.imdecode(np.frombuffer(snap.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is not None and not self.has_scene_camera:
                log("iPhone camera joined")
                self.has_scene_camera = True
            return image
        except Exception:
            return None

    async def wrist_with_state(self) -> tuple[np.ndarray | None, ArmState, bool]:
        """A wrist frame and the arm state, only if the arm held still around the capture."""
        before = await self.station.arm(self.arm).state()
        image = await self.wrist()
        after = await self.station.arm(self.arm).state()
        moved = max(
            abs(a - b)
            for a, b in zip(before.measured_joints, after.measured_joints, strict=True)
        )
        return image, after, moved < 0.01

    # ---- poses and idle

    async def stop_idle(self) -> None:
        if self.idle_task is not None:
            self.idle_task.cancel()
            await asyncio.gather(self.idle_task, return_exceptions=True)
            self.idle_task = None

    async def go_observe(self) -> None:
        await self.stop_idle()
        await fp.move(
            self.lease,
            self.arm,
            list(OBSERVE),
            fp.track_orientation(*OBSERVE[:2]),
            fp.FAST,
        )
        self.at_observe = True
        self.idle_task = asyncio.create_task(self.idle_bob())

    async def idle_bob(self) -> None:
        """Breathing at the observe pose: slow, continuous rise and fall.

        Smoothness comes from three things (the old versions stuttered):
        - goals reach the station at 50 Hz (JointStream's keepalive otherwise resends at 10 Hz,
          turning every update into a 0.1 s step);
        - the stream speed is ~1.5x the breath's own peak joint speed, so the arm glides after
          the goal instead of darting to each one at 0.6 rad/s and waiting;
        - each goal is aimed 0.1 s ahead to cover the station's lag.
        Cancelling stops the stream at once (no command latency)."""
        from point_and_pick import joint_stream
        from point_and_pick.joint_stream import JointStream, StreamEnded

        try:
            ends = []
            for dz in (-BOB_M, BOB_M):
                pose = fp.ik_pose(
                    await self.station.arm(self.arm).preview_pose(
                        [OBSERVE[0], OBSERVE[1], OBSERVE[2] + dz],
                        fp.track_orientation(*OBSERVE[:2]),
                    ),
                    0.004,
                )
                if pose is None:
                    return
                ends.append(np.array(pose.joints[:5]))
            low, high = ends
            peak = (
                float(np.max(np.abs(high - low))) * math.pi / BOB_PERIOD_S
            )  # peak joint speed of the cosine
            speed = float(np.clip(1.5 * peak, 0.03, 0.3))
            start = np.array(
                (await self.station.arm(self.arm).state()).measured_joints[:5]
            )
            mid = (low + high) / 2
            joint_stream.KEEPALIVE_SECONDS = (
                0.02  # 50 Hz goals for every stream (PD loops benefit too)
            )
            async with JointStream(
                self.station, self.lease, self.arm, list(start), speed
            ) as stream:
                # ease from wherever the arm is to the middle of the breath first (1.2 s)
                t0 = time.perf_counter()
                while (t := time.perf_counter() - t0) < 1.2:
                    f = t / 1.2
                    f = f * f * (3 - 2 * f)
                    stream.set_goal([float(v) for v in start + f * (mid - start)])
                    await asyncio.sleep(0.02)
                t0 = time.perf_counter()
                while True:
                    t = time.perf_counter() - t0 + 0.1  # lead
                    breath = 0.5 - 0.5 * math.cos(
                        2 * math.pi * t / BOB_PERIOD_S + math.pi / 2
                    )  # starts mid-breath
                    stream.set_goal([float(v) for v in low + breath * (high - low)])
                    await asyncio.sleep(0.02)
        except (asyncio.CancelledError, StreamEnded):
            pass
        except Exception as error:
            log(f"idle stopped: {error}")

    # ---- scene agent (background, never blocks commands)

    async def scene_agent(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            try:
                await self.scan_if_needed()
            except Exception as error:
                log(f"scene agent: {error}")

    async def scan_if_needed(self, force: bool = False) -> None:
        if self.busy.locked() and not force:
            return
        now = time.time()
        wrist_ok = self.at_observe
        image, state, still = (
            (await self.wrist_with_state()) if wrist_ok else (None, None, False)
        )
        if (
            wrist_ok
            and still
            and image is not None
            and state is not None
            and self.objects
        ):  # cheap: keep known objects' positions fresh by template match
            for obj in self.objects.values():
                if obj.template is None:
                    continue
                box, score = fp.match_template(image, obj.template)
                if score > 0.6:
                    point = fp.table_point(
                        self.calibration,
                        state,
                        ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                        self.mid_z(obj),
                    )
                    if point is not None:
                        obj.xy, obj.box, obj.seen_at = point[:2], box, now
        changed = False
        if (
            wrist_ok
            and still
            and image is not None
            and self.last_scan_frame is not None
        ):
            a = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (160, 90))
            b = cv2.resize(
                cv2.cvtColor(self.last_scan_frame, cv2.COLOR_BGR2GRAY), (160, 90)
            )
            changed = float(np.mean(cv2.absdiff(a, b))) > 6.0
        unplaced = (
            wrist_ok and still and any(o.xy is None for o in self.objects.values())
        )
        due = now - self.last_scan > SCAN_EVERY_S and (
            changed or unplaced or len(self.objects) < 3 or self.last_scan == 0
        )
        if not (force or due):
            return
        scene = await self.scene()
        use_wrist = wrist_ok and still and image is not None
        if scene is None and not use_wrist:
            return
        images = [scene] if scene is not None else []
        if use_wrist and image is not None:
            images.append(image)
        box_image = len(images) if use_wrist else 1
        prompt = SCENE_PROMPT.format(
            wrist_line=(
                "\nImage 2 is from the robot's wrist camera looking down at the same table."
                if use_wrist and scene is not None
                else ""
            ),
            box_image=box_image,
            n=MAX_OBJECTS,
        )
        if scene is None:  # wrist only: image 1 is the wrist view
            prompt = prompt.replace(
                "Image 1 is from a fixed iPhone camera looking straight down at a robot's table from above\n"
                "(a top view).",
                "Image 1 is from a robot's wrist camera looking down at its table.",
            )
        self.last_scan = now
        answer = await ask_json_images(prompt, images)
        if self.busy.locked() and not force:
            pass  # results still useful for names and sizes; positions are refreshed at command time
        self.merge(
            answer.get("objects", []),
            image if use_wrist else None,
            state if use_wrist else None,
            box_image if use_wrist else None,
        )
        if use_wrist:
            self.last_scan_frame = image

    def mid_z(self, obj: Obj) -> float:
        return obj.height_mm / 2000 - TABLE_OFFSET

    def merge(
        self,
        found: list,
        image: np.ndarray | None,
        state: ArmState | None,
        box_image: int | None,
    ) -> None:
        h, w = image.shape[:2] if image is not None else (720, 1280)
        names = []
        for item in found[:MAX_OBJECTS]:
            name = str(item.get("name", "")).strip().lower()
            if not name:
                continue
            wset = words_of(name + " " + str(item.get("description", "")))
            match = next(
                (o for o in self.objects.values() if words_of(o.name) & words_of(name)),
                None,
            )
            obj = match or Obj(name=name)
            obj.desc = str(item.get("description", obj.desc))
            obj.height_mm = float(item.get("height_mm") or obj.height_mm)
            obj.width_mm = float(item.get("width_mm") or obj.width_mm)
            obj.hollow = bool(item.get("hollow", obj.hollow))
            obj.words = wset | words_of(obj.name)
            box2d = item.get("box_2d")
            if image is not None and box2d and len(box2d) == 4:
                ymin, xmin, ymax, xmax = box2d
                box = (
                    int(xmin * w / 1000),
                    int(ymin * h / 1000),
                    int(xmax * w / 1000),
                    int(ymax * h / 1000),
                )
                if (
                    fp.finger_overlap(box, w, h) < 0.35
                    and box[2] > box[0] + 10
                    and box[3] > box[1] + 10
                    and state is not None
                ):
                    obj.box = box
                    obj.template = cv2.cvtColor(
                        image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
                    )
                    point = fp.table_point(
                        self.calibration,
                        state,
                        ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                        self.mid_z(obj),
                    )
                    if point is not None:
                        obj.xy, obj.seen_at = point[:2], time.time()
            self.objects[obj.name] = obj
            names.append(
                f"{obj.name} ({'hollow' if obj.hollow else 'solid'}, ~{obj.width_mm:.0f}x{obj.height_mm:.0f} mm"
                + (
                    f", at {np.round(obj.xy * 1000).astype(int)} mm"
                    if obj.xy is not None
                    else ", position pending"
                )
                + ")"
            )
        if names:
            log("scene: " + "; ".join(names))
            if image is not None:
                view = image.copy()
                for o in self.objects.values():
                    if o.box:
                        cv2.rectangle(view, o.box[:2], o.box[2:], (0, 220, 0), 3)
                        cv2.putText(
                            view,
                            o.name,
                            (o.box[0], max(30, o.box[1] - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (0, 220, 0),
                            3,
                        )
                fp.publish_view(view, status="SCENE: " + ", ".join(self.objects))

    def resolve(self, query: str) -> Obj | None:
        q = words_of(query)
        best, best_score = None, 0
        for obj in self.objects.values():
            score = len(q & obj.words) * 2 + len(q & words_of(obj.name)) * 3
            if score > best_score:
                best, best_score = obj, score
        return best

    async def resolve_meaning(self, query: str) -> Obj | None:
        """Exact words first (instant); otherwise one text-only model call maps what the user said
        ("the roll", "the drink") to a catalogued object, or None if nothing fits."""
        obj = self.resolve(query)
        if obj is not None or not self.objects:
            return obj
        catalog = {name: o.desc for name, o in self.objects.items()}
        try:
            response = await fp._openai().responses.create(
                model=fp.MODEL,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "Objects on a robot's table (name: description):\n"
                                + "\n".join(f"- {n}: {d}" for n, d in catalog.items())
                                + f'\nThe user asked for "{query}". Which object do they most likely mean? Reply in JSON only: '
                                '{"name": "<one of the names above>"} or {"name": null} if none fits.',
                            }
                        ],
                    }
                ],
            )
            text = response.output_text
            name = json.loads(text[text.index("{") : text.rindex("}") + 1]).get("name")
        except Exception as error:
            log(f"meaning lookup failed: {error}")
            return None
        if name and name in self.objects:
            log(f"'{query}' -> {name}")
            return self.objects[name]
        return None

    async def locate_now(self, query: str) -> Obj:
        """Known object: fresh position from one template match (~40 ms). Unknown: one model call."""
        obj = await self.resolve_meaning(query)
        if not self.at_observe:
            await self.go_observe()
        await self.stop_idle()
        image, state, _ = await self.wrist_with_state()
        if image is None:
            raise SystemExit("no wrist camera frame")
        if obj is not None and obj.template is not None:
            box, score = fp.match_template(image, obj.template)
            if score > 0.55:
                point = fp.table_point(
                    self.calibration,
                    state,
                    ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                    self.mid_z(obj),
                )
                if point is None:
                    raise SystemExit(
                        f"the {obj.name}'s line of sight doesn't meet the table"
                    )
                obj.xy, obj.box = point[:2], box
                obj.sighting_state = state
                fp.publish_view(
                    image, box, score, f"{obj.name.upper()}: locked from catalog"
                )
                return obj
        log(f"'{query}' not ready in the catalog: asking the vision model")
        answer = await ask_json_images(
            f'Robot wrist camera, looking down at a table. Find the object best described as "{query}". '
            'Ignore the gripper finger at the bottom. JSON only: {"found": true|false, "name": "...", "height_mm": n, '
            '"width_mm": n, "hollow": true|false, "box_2d": [ymin, xmin, ymax, xmax] normalized 0-1000}',
            [image],
        )
        if not answer.get("found"):
            raise SystemExit(f"can't see '{query}'")
        answer.setdefault("name", query)
        self.merge([answer], image, state, 1)
        obj = self.resolve(query) or self.objects.get(str(answer["name"]).lower())
        if obj is None or obj.xy is None:
            raise SystemExit(f"found '{query}' but couldn't place it")
        obj.sighting_state = state
        return obj

    # ---- calibrated geometry from the first sighting

    def edges_world(self, obj: Obj, state: ArmState | None) -> dict | None:
        """The object's left/right edges and centre on the table (metres), from its box in the
        observe-view frame and the calibrated camera, intersected at its top-face height."""
        if obj.box is None or state is None:
            return None
        x1, y1, x2, y2 = obj.box
        yc = (y1 + y2) / 2
        z_top = max(0.0, obj.height_mm / 1000) - TABLE_OFFSET
        pts = [
            fp.table_point(self.calibration, state, (u, yc), z_top) for u in (x1, x2)
        ]
        centre = fp.table_point(self.calibration, state, ((x1 + x2) / 2, yc), z_top)
        p0, p1 = pts
        if p0 is None or p1 is None or centre is None:
            return None
        a, b = p0[:2], p1[:2]
        left, right = (a, b) if a[1] > b[1] else (b, a)  # robot's left = +y
        return {
            "left_y": float(left[1]),
            "right_y": float(right[1]),
            "centre": centre[:2],
            "width_m": float(abs(left[1] - right[1])),
        }

    async def move_hover(self, xy: Joints) -> np.ndarray:
        """Jaws-down hover over xy; tolerate stopping a little short at the edge of reach."""
        result = await self.lease.arm(self.arm).move_to_pose(
            [float(xy[0]), float(xy[1]), fp.HOVER_Z],
            self.orient_down,
            max_joint_speed=fp.FAST,
        )
        if not result.completed:
            raise SystemExit(f"hover move: {result.outcome} {result.detail}")
        limited = (
            getattr(getattr(result.record, "command", None), "pose_limited", None)
            if result.was_limited
            else None
        )
        short = getattr(limited, "position_shortfall_meters", 0.0) or 0.0
        if short > FIRST_HOVER_SLACK_M:
            raise SystemExit(
                f"out of jaws-down reach (hover {short * 1000:.0f} mm short)"
            )
        return np.array(
            fp.tool_of(await self.station.arm(self.arm).state()).position[:2]
        )

    # ---- PD lock at hover

    async def lock(self, obj: Obj, feature: str) -> np.ndarray:
        """Hover over the object and PD-lock the jaws on it (no model call when its look is known)."""
        hover_xy = obj.xy - self.hover_offset
        result = await self.lease.arm(self.arm).move_to_pose(
            [float(hover_xy[0]), float(hover_xy[1]), fp.HOVER_Z],
            self.orient_down,
            max_joint_speed=fp.FAST,
        )
        if not result.completed:
            raise SystemExit(f"hover move: {result.outcome} {result.detail}")
        limited = (
            getattr(getattr(result.record, "command", None), "pose_limited", None)
            if result.was_limited
            else None
        )
        short = getattr(limited, "position_shortfall_meters", 0.0) or 0.0
        if short > FIRST_HOVER_SLACK_M:
            raise SystemExit(
                f"the {obj.name} is out of jaws-down reach (hover {short * 1000:.0f} mm short)"
            )
        hover_xy = np.array(
            fp.tool_of(await self.station.arm(self.arm).state()).position[:2]
        )
        image = await self.wrist()
        template = obj.hover_template
        score = fp.match_template(image, template)[1] if template is not None else 0.0
        if (
            score < 0.5 and obj.template is not None
        ):  # first time at hover: rescale its observe-view look
            box, s2 = fp.multiscale_match(
                image, obj.template, scales=(2.2, 1.9, 1.6, 1.4, 1.2, 1.0)
            )
            if s2 > 0.5:
                template, score = (
                    cv2.cvtColor(
                        image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
                    ),
                    s2,
                )
        if score < 0.5:
            box = await fp.detect_box(image, obj.desc or obj.name)
            template = cv2.cvtColor(
                image[box[1] : box[3], box[0] : box[2]], cv2.COLOR_BGR2GRAY
            )
        obj.hover_template = template
        feature_fn = fp.wall_feature if feature == "left" else None
        return await fp.pd_lock(
            self.station,
            self.lease,
            self.arm,
            self.taught,
            fp.require_template(template),
            self.orient_down,
            hover_xy,
            feature_fn,
        )

    # ---- side pick (tall objects)

    async def side_plan(
        self, obj: Obj
    ) -> tuple[int, QuaternionOrientation, np.ndarray, np.ndarray] | None:
        """Find a reachable side / angled approach.

        A 5-joint arm can only point its jaws along a line through the shoulder-pan axis, so the
        orientation is solved AT the grasp point (an orientation solved at the object's centre is
        unreachable 5 cm to the side, where the fixed jaw must go). Each candidate is given to
        the station as approach direction + jaw yaw (its yaw convention shifts with tilt; hand-built
        rotations missed by 40-100 mm); the closing line (tool X, moving jaw on +X from the taught
        grip) is read back from the solved pose. Returns (tilt, orientation, grasp, pre) or None."""
        half = obj.width_mm / 2000
        grip_z = (
            float(
                np.clip(
                    min(0.5 * obj.height_mm, obj.height_mm - 15) / 1000, 0.025, 0.12
                )
            )
            - TABLE_OFFSET
        )
        if obj.xy is None:
            return None
        centre = np.array([obj.xy[0], obj.xy[1], grip_z])
        arm = self.station.arm(self.arm)

        def approach_at(point: Joints, tilt: float) -> tuple[float, ApproachDirection]:
            az = math.atan2(point[1], point[0] - fp.PAN_AXIS_X)
            t = math.radians(tilt)
            return az, ApproachDirection(
                [math.cos(t) * math.cos(az), math.cos(t) * math.sin(az), -math.sin(t)]
            )

        async def solve(
            point: Joints, tilt: float, yaw_deg: float
        ) -> tuple[object, np.ndarray, np.ndarray] | None:
            az, approach = approach_at(point, tilt)
            pose = fp.ik_pose(
                await arm.preview_pose(
                    [float(v) for v in point],
                    GraspOrientation(
                        approach=approach, jaw_yaw_radians=az + math.radians(yaw_deg)
                    ),
                ),
                0.010,
            )
            if pose is None:
                return None
            rot = Rotation.from_quat(pose.quaternion).as_matrix()
            return pose, rot[:, 0], rot[:, 2]

        for tilt in SIDE_TILTS_DEG:
            for yaw_deg in (90, 75, 105, 60, 120, -90, -75, -105, -60, -120):
                first = await solve(
                    centre, tilt, yaw_deg
                )  # which way the closing line points
                if first is None or abs(first[1][2]) > 0.3:
                    continue
                x0 = first[1]
                grasp = centre - x0 * (
                    half + 0.005
                )  # fixed jaw beside the object, opposite the moving jaw
                grasp[2] = grip_z
                again = await solve(
                    grasp, tilt, yaw_deg
                )  # re-solve where the tool actually goes
                if (
                    again is None
                    or abs(again[1][2]) > 0.3
                    or float(np.dot(again[1], x0)) < 0.8
                ):
                    continue
                pose, _, z_axis = again
                grasp = grasp + z_axis * 0.01  # fingertips just past the centre line
                pre = grasp - z_axis * (half + SIDE_STANDOFF_M)
                orient = QuaternionOrientation(
                    quaternion=[float(v) for v in pose.quaternion]  # ty: ignore[missing-attribute] - the solved pose
                )
                if all(
                    [
                        fp.ik_pose(
                            await arm.preview_pose([float(v) for v in pt], orient),
                            0.010,
                        )
                        is not None
                        for pt in (pre, grasp)
                    ]
                ):
                    return tilt, orient, grasp, pre
        return None

    async def side_pick(self, obj: Obj) -> bool:
        """Grab a tall object from the side (angled down only as far as needed to reach), closing on
        it at about half its height. Returns False (nothing moved) if no approach is reachable."""
        plan = await self.side_plan(obj)
        if plan is None:
            log(
                f"side pick: no reachable approach for the {obj.name}; trying from the top"
            )
            return False
        tilt, orient, grasp, pre = plan
        log(
            f"side pick: {tilt} deg below horizontal, gripping {(grasp[2] + TABLE_OFFSET) * 1000:.0f} mm up "
            f"(object ~{obj.height_mm:.0f} mm tall)"
        )
        await self.lease.arm(self.arm).set_gripper(
            SIDE_OPEN, max_joint_speed=fp.GRIPPER_FAST
        )
        await fp.move(
            self.lease,
            self.arm,
            [float(pre[0]), float(pre[1]), float(pre[2]) + 0.04],
            orient,
            fp.FAST,
        )
        await fp.move(self.lease, self.arm, [float(v) for v in pre], orient, fp.CONTACT)
        await fp.move(
            self.lease, self.arm, [float(v) for v in grasp], orient, fp.CONTACT
        )  # slide in along the approach
        fp.CLOSE_TARGET = max(0.0, obj.width_mm / 143.0 - 0.15)
        held = await fp.close_on_object(self.station, self.lease, self.arm)
        if held is None:
            await self.lease.arm(self.arm).set_gripper(
                SIDE_OPEN, max_joint_speed=fp.GRIPPER_FAST
            )
            await fp.move(
                self.lease, self.arm, [float(v) for v in pre], orient, fp.CONTACT
            )
            raise SystemExit(f"side pick closed on nothing: missed the {obj.name}")
        await fp.move(
            self.lease,
            self.arm,
            [float(grasp[0]), float(grasp[1]), float(grasp[2]) + 0.06],
            orient,
            fp.CONTACT,
        )
        return True

    # ---- commands

    async def which(self, query: str) -> None:
        obj = await self.locate_now(query)
        log(f"pointing at the {obj.name}")
        edges = (
            self.edges_world(obj, getattr(obj, "sighting_state", None))
            if DIRECT_GRASP
            else None
        )
        if edges is not None:
            centre = edges["centre"]
            await self.move_hover(centre)
        else:
            locked = await self.lock(obj, "right")
            centre = locked[:2] + self.hover_offset  # tool over the object's centre
        point_z = float(np.clip(obj.height_mm / 1000 + 0.02 - TABLE_OFFSET, 0.02, 0.09))
        await fp.move(
            self.lease, self.arm, [*centre, point_z], self.orient_down, fp.FAST
        )
        await asyncio.sleep(0.8)
        await self.go_observe()

    async def give(self, query: str) -> None:
        obj = await self.locate_now(query)
        t0 = time.perf_counter()
        if obj.height_mm > SIDE_PICK_ABOVE_MM and await self.side_pick(obj):
            await self.after_grab(obj, t0, 0.0)
            return
        g = obj.grip()
        log(
            f"getting the {obj.name} from the top: {'wall grip' if g['feature'] == 'left' else 'edge grip'}, open {g['open']:.2f}, "
            f"grasp z {g['grasp_z'] * 1000:.0f} mm"
        )
        fp.OPEN, fp.CLOSE_TARGET, fp.GRASP_SHIFT_Y = (
            g["open"],
            g["close_to"],
            g["shift_y"],
        )
        await self.lease.arm(self.arm).set_gripper(
            g["open"], max_joint_speed=fp.GRIPPER_FAST
        )
        edges = (
            self.edges_world(obj, getattr(obj, "sighting_state", None))
            if DIRECT_GRASP
            else None
        )
        if edges is not None:
            # Locked on the first sighting: jaws-down straight over the grasp point, then straight down.
            if (
                g["feature"] == "left"
            ):  # fixed jaw inside the hole, next to the left wall
                grasp_xy = np.array(
                    [edges["centre"][0], edges["left_y"] - WALL_INSET_M]
                )
            else:  # fixed jaw just right of the right edge
                grasp_xy = np.array(
                    [edges["centre"][0], edges["right_y"] - SOLID_EDGE_MARGIN_M]
                )
            log(
                f"direct grasp: edges L {edges['left_y'] * 1000:.0f} / R {edges['right_y'] * 1000:.0f} mm "
                f"(width {edges['width_m'] * 1000:.0f} mm) -> fixed jaw at {np.round(grasp_xy * 1000).astype(int)} mm"
            )
            locked = await self.move_hover(grasp_xy)
            locked = (
                grasp_xy
                if np.linalg.norm(locked - grasp_xy) < FIRST_HOVER_SLACK_M
                else locked
            )
            shift = 0.0
        else:
            locked = await self.lock(obj, g["feature"])
            shift = g["shift_y"]
        t_lock = time.perf_counter() - t0
        await fp.descend(
            self.lease,
            self.arm,
            [locked[0], locked[1] + shift, g["grasp_z"]],
            self.orient_down,
        )
        if (
            g["feature"] == "left"
        ):  # wall grip: a thin wall closes to ~0, so don't call it empty
            await self.lease.arm(self.arm).set_gripper(
                0.0, max_joint_speed=fp.GRIPPER_FAST
            )
        else:
            held = await fp.close_on_object(self.station, self.lease, self.arm)
            if held is None:
                await fp.open_gripper(self.station, self.lease, self.arm)
                await fp.move(
                    self.lease,
                    self.arm,
                    [*locked[:2], fp.HOVER_Z],
                    self.orient_down,
                    fp.FAST,
                )
                raise SystemExit(f"closed on nothing: missed the {obj.name}")
        await self.after_grab(obj, t0, t_lock)

    async def after_grab(self, obj: Obj, t0: float, t_lock: float) -> None:
        await self.go_observe()
        await self.stop_idle()
        # Check: is the object still lying where it was? Then the grab missed.
        image = await self.wrist()
        if obj.template is not None:
            box, score = fp.match_template(image, obj.template)
            if (
                score > 0.75
                and obj.box
                and abs(box[0] - obj.box[0]) < 40
                and abs(box[1] - obj.box[1]) < 40
            ):
                await self.lease.arm(self.arm).set_gripper(
                    READY_OPENING, max_joint_speed=fp.GRIPPER_FAST
                )
                raise SystemExit(
                    f"the {obj.name} is still on the table: the grab missed"
                )
        log(
            f"holding the {obj.name} ({time.perf_counter() - t0:.1f}s, lock {t_lock:.1f}s). Hold your hand under the camera."
        )
        await self.drop_on_hand(obj)
        self.objects.pop(obj.name, None)

    async def find_hand(
        self, image: np.ndarray
    ) -> tuple[tuple[float, float], str] | tuple[None, None]:
        """A hand within HAND_MAX_DIST_M of the camera. No depth sensor, so distance comes from the
        hand's apparent size: distance ~ focal length x real size / size in pixels."""
        fx = float(np.array(self.calibration.intrinsics.camera_matrix)[0, 0])
        hand = self.hands.find(image, time.perf_counter())
        if hand is not None:
            palm_px = float(
                np.linalg.norm(hand.landmarks_px[9] - hand.landmarks_px[0])
            )  # wrist -> middle knuckle
            distance = fx * PALM_LENGTH_M / max(palm_px, 1.0)
            self.hand_distance = distance
            if distance <= HAND_MAX_DIST_M:
                return hand.palm_center_px, f"hand {distance * 100:.0f} cm"
            return None, None
        skin = fp.skin_hand(image)
        if skin:
            (cx, cy), (_, _, w, h) = skin
            distance = (
                fx * HAND_WIDTH_M / max(min(w, h), 1.0)
            )  # the narrow side of the blob ~ hand width
            self.hand_distance = distance
            if distance <= HAND_MAX_DIST_M:
                return (cx, cy), f"skin ~{distance * 100:.0f} cm"
        return None, None

    async def drop_on_hand(self, obj: Obj) -> None:
        """Drop the held object on the user's hand. With the overhead iPhone calibrated: find the
        palm there (the held object can't block it), wait until it's still, go over it, let go.
        Otherwise PD-follow the palm with the wrist camera."""
        if getattr(self, "phone_h", None) is not None:
            log("put your hand under the robot (the overhead iPhone is watching)")
            steady: list[tuple[float, np.ndarray]] = []
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 60:
                now = time.perf_counter()
                xy = self.phone_hand_world()
                if xy is None:
                    steady = []
                    await asyncio.sleep(0.05)
                    continue
                steady = [(t, q) for t, q in steady if now - t <= 0.6] + [(now, xy)]
                if (
                    len(steady) >= 5
                    and now - steady[0][0] >= 0.5
                    and max(np.linalg.norm(q - xy) for _, q in steady) < 0.02
                ):
                    drop_xy = np.clip(
                        np.mean([q for _, q in steady], axis=0),
                        [0.13, -0.15],
                        [0.27, 0.15],
                    )
                    log(
                        f"hand still at {np.round(drop_xy * 1000).astype(int)} mm (iPhone): going over it"
                    )
                    await self.stop_idle()
                    await self.settle()
                    result = await self.lease.arm(self.arm).move_to_pose(
                        [
                            float(drop_xy[0]),
                            float(drop_xy[1]),
                            max(DROP_Z, HAND_PLANE_Z + 0.03),
                        ],
                        self.orient_down,
                        max_joint_speed=0.6,
                    )
                    if not result.completed:
                        raise SystemExit(
                            f"couldn't reach over your hand: {result.detail}"
                        )
                    await self.station.arm(self.arm).stop()
                    await self.lease.arm(self.arm).set_gripper(
                        READY_OPENING, max_joint_speed=fp.GRIPPER_FAST
                    )
                    log(f"dropped the {obj.name} in your hand")
                    await asyncio.sleep(0.4)
                    await self.go_observe()
                    return
                await asyncio.sleep(0.03)
            raise SystemExit("no steady hand within 60 s; still holding it")
        from point_and_pick.joint_stream import JointStream

        state = await self.station.arm(self.arm).state()
        joints = list(state.measured_joints[:5])
        setpoint = np.array(fp.tool_of(state).position[:2])
        steady: list[tuple[float, np.ndarray]] = []
        t0 = time.perf_counter()
        drop_xy = None
        async with JointStream(
            self.station, self.lease, self.arm, joints, 1.0
        ) as stream:
            while time.perf_counter() - t0 < 60:
                image = await self.wrist()
                state = await self.station.arm(self.arm).state()
                now = time.perf_counter()
                palm, source = await self.find_hand(image)
                if palm is None:
                    steady = []
                    fp.publish_view(
                        image, status=f"WAITING FOR YOUR HAND (holding {obj.name})"
                    )
                    continue
                point = fp.table_point(self.calibration, state, palm, HAND_PLANE_Z)
                if point is None:
                    continue
                palm_xy = point[:2]
                fp.publish_view(
                    image,
                    (palm[0] - 50, palm[1] - 50, palm[0] + 50, palm[1] + 50),
                    None,
                    f"HAND ({source}) {np.round(palm_xy * 1000).astype(int)} mm",
                    True,
                )
                # keep the palm under the camera's centre while following at 15 cm
                measured = np.array(fp.tool_of(state).position[:2])
                az = math.atan2(measured[1], measured[0] - fp.PAN_AXIS_X)
                rot = np.array(
                    [[math.cos(az), -math.sin(az)], [math.sin(az), math.cos(az)]]
                )
                desired = palm_xy + rot @ self.camera_offset()
                v = 3.0 * (desired - setpoint)
                sp = np.linalg.norm(v)
                if sp > 0.2:
                    v *= 0.2 / sp
                setpoint = np.clip(setpoint + v * 0.05, [0.12, -0.15], [0.28, 0.15])
                pose = fp.ik_pose(
                    await self.station.arm(self.arm).preview_pose(
                        [float(setpoint[0]), float(setpoint[1]), fp.TRACK_Z],
                        fp.track_orientation(*setpoint),
                    ),
                    0.006,
                )
                if (
                    pose is not None
                    and max(
                        abs(a - b) for a, b in zip(pose.joints[:5], joints, strict=True)
                    )
                    < 0.35
                ):
                    joints = list(pose.joints[:5])
                    stream.set_goal(joints)
                steady = [(t, q) for t, q in steady if now - t <= 0.5] + [
                    (now, palm_xy)
                ]
                if (
                    len(steady) >= 4
                    and now - steady[0][0] >= 0.4
                    and max(np.linalg.norm(q - palm_xy) for _, q in steady) < 0.02
                ):
                    drop_xy = np.clip(palm_xy, [0.13, -0.13], [0.26, 0.13])
                    break
        if drop_xy is None:
            raise SystemExit("no steady hand within 60 s; still holding it")
        log(f"hand steady at {np.round(drop_xy * 1000)} mm: lowering")
        await self.settle()  # the base may still be turning from following the palm
        drop_z = max(DROP_Z, HAND_PLANE_Z + 0.03)
        result = await self.lease.arm(self.arm).move_to_pose(
            [float(drop_xy[0]), float(drop_xy[1]), drop_z],
            self.orient_down,
            max_joint_speed=0.6,
        )
        if not result.completed:
            raise SystemExit(f"couldn't reach over your hand: {result.detail}")
        await self.station.arm(self.arm).stop()
        await self.lease.arm(self.arm).set_gripper(
            READY_OPENING, max_joint_speed=fp.GRIPPER_FAST
        )
        log(f"dropped the {obj.name} in your hand")
        await asyncio.sleep(0.4)
        await self.go_observe()

    def load_phone_calibration(self) -> None:
        self.phone_h = None
        if PHONE_CALIBRATION.exists():
            data = json.loads(PHONE_CALIBRATION.read_text())
            self.phone_h = np.array(data["homography"], float)
            log(
                f"iPhone calibration loaded ({data.get('corners', '?')} corners, {data.get('rms_mm', 0):.1f} mm rms)"
            )

    async def calibrate_phone(self) -> None:
        """Calibrate the overhead iPhone to the robot with the ChArUco board on the table: the
        calibrated wrist camera gives the board's pose in the world, the iPhone sees the same
        corners (unique ids), and a homography maps iPhone pixels to table x, y."""
        from point_and_pick.charuco_board import BoardFinder, BoardSpec
        from point_and_pick.station_frames import tool_pose_of

        phone = self.phone
        if phone is None or phone.frame() is None:
            raise SystemExit("the iPhone isn't streaming: scan the QR code first")
        finder = BoardFinder(BoardSpec().with_measured_square(BOARD_SQUARE_M))
        await self.go_observe()
        await self.stop_idle()
        await self.settle()
        world_from_board = None
        poses = [
            (OBSERVE, fp.track_orientation(*OBSERVE[:2])),
            ((0.18, 0.0, 0.12), fp.track_orientation(0.18, 0.0)),
            ((0.20, 0.0, fp.HOVER_Z), self.orient_down),
        ]
        for (
            position,
            orientation,
        ) in poses:  # find a pose where the wrist camera sees the board
            await fp.move(self.lease, self.arm, list(position), orientation, fp.FAST)
            await self.settle()
            image, state, _ = await self.wrist_with_state()
            tool = tool_pose_of(state)
            if image is None or tool is None:
                continue
            det = finder.find(image)
            if det is None or det.corner_count < 6:
                continue
            k = np.array(self.calibration.intrinsics.camera_matrix, float)
            dist = np.array(self.calibration.intrinsics.distortion, float)
            ok, rvec, tvec = cv2.solvePnP(det.object_points, det.image_points, k, dist)
            if not ok:
                continue
            camera_from_board = np.eye(4)
            camera_from_board[:3, :3], camera_from_board[:3, 3] = (
                cv2.Rodrigues(rvec)[0],
                tvec.ravel(),
            )
            world_from_board = (
                np.array(self.calibration.world_from_camera(tool), float)
                @ camera_from_board
            )
            log(
                f"wrist camera sees the board ({det.corner_count} corners); board at "
                f"{np.round(world_from_board[:3, 3] * 1000).astype(int)} mm"
            )
            break
        if world_from_board is None:
            await self.go_observe()
            raise SystemExit(
                "the wrist camera can't see the ChArUco board: put it on the table in front of the arm"
            )
        phone_det = None
        for _ in range(20):
            phone_img = phone.frame()
            phone_det = finder.find(phone_img) if phone_img is not None else None
            if phone_det is not None and phone_det.corner_count >= 6:
                break
            await asyncio.sleep(0.2)
        if phone_det is None or phone_det.corner_count < 6:
            await self.go_observe()
            raise SystemExit("the iPhone can't see the ChArUco board")
        obj = np.c_[
            phone_det.object_points[:, :3], np.ones(len(phone_det.object_points))
        ]
        world_xy = (world_from_board @ obj.T).T[:, :2]
        h, inliers = cv2.findHomography(
            phone_det.image_points.astype(np.float64), world_xy, cv2.RANSAC, 0.005
        )
        mapped = cv2.perspectiveTransform(
            phone_det.image_points.reshape(-1, 1, 2).astype(np.float64), h
        ).reshape(-1, 2)
        rms_mm = (
            float(np.sqrt(np.mean(np.sum((mapped - world_xy) ** 2, axis=1)))) * 1000
        )
        PHONE_CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
        PHONE_CALIBRATION.write_text(
            json.dumps(
                {
                    "homography": h.tolist(),
                    "corners": int(phone_det.corner_count),
                    "rms_mm": rms_mm,
                    "board_z_m": float(world_from_board[2, 3]),
                    "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
            )
        )
        self.phone_h = h
        log(
            f"iPhone calibrated: {phone_det.corner_count} corners, {rms_mm:.1f} mm rms "
            f"({int(inliers.sum()) if inliers is not None else '?'} inliers). Don't move the phone now."
        )
        await self.go_observe()

    def phone_hand_world(self) -> np.ndarray | None:
        """Palm position on the table from the overhead iPhone (None if not calibrated / no hand)."""
        homography = self.phone_h
        if homography is None:
            return None
        palm = self.phone_hand()
        if palm is None:
            return None
        return cv2.perspectiveTransform(
            np.array([[palm]], np.float64),
            homography,
        ).reshape(2)

    def phone_hand(self) -> tuple[float, float] | None:
        """Palm pixel in the iPhone frame (MediaPipe works on flat, open palms)."""
        phone = self.phone
        image = phone.frame(1.0) if phone is not None else None
        if image is None:
            return None
        if not hasattr(self, "phone_hands"):
            from point_and_pick.hand_detector import HandDetector

            self.phone_hands = HandDetector()
        hand = self.phone_hands.find(image, time.perf_counter())
        return None if hand is None else tuple(hand.palm_center_px)

    async def settle(self, timeout_s: float = 1.5) -> None:
        """Wait until the joints stop moving (after a stream, before a planned move)."""
        t0 = time.perf_counter()
        last = np.array((await self.station.arm(self.arm).state()).measured_joints[:5])
        while time.perf_counter() - t0 < timeout_s:
            await asyncio.sleep(0.05)
            now = np.array(
                (await self.station.arm(self.arm).state()).measured_joints[:5]
            )
            if np.max(np.abs(now - last)) < 0.004:
                return
            last = now

    def camera_offset(self) -> np.ndarray:
        """Tool minus the table point at the image centre, at the observe tilt, pan 0 (computed once)."""
        if self._cam_offset is None:
            self._cam_offset = np.array([0.0, 0.0])
            try:
                from point_and_pick.station_frames import ToolPose

                if self._observe_quat is None:
                    raise ValueError("observe orientation not solved yet")
                qx, qy, qz, qw = (float(v) for v in self._observe_quat)
                tool = ToolPose(
                    position_m=(
                        float(OBSERVE[0]),
                        float(OBSERVE[1]),
                        float(OBSERVE[2]),
                    ),
                    quaternion_xyzw=(qx, qy, qz, qw),
                )
                w, h = (
                    self.calibration.intrinsics.image_width,
                    self.calibration.intrinsics.image_height,
                )
                origin, direction = self.calibration.pixel_ray_in_world(
                    tool, (w / 2, h / 2)
                )
                centre = origin + (HAND_PLANE_Z - origin[2]) / direction[2] * direction
                self._cam_offset = np.array(OBSERVE[:2]) - centre[:2]
            except Exception as error:
                log(f"camera offset: {error}")
        return self._cam_offset

    async def hi(self) -> None:
        """Wave at the robot: it turns its camera to follow your hand (pan + wrist flex, PD on the
        image error through the FK/calibration image Jacobian). Ends 2 s after your hand leaves."""
        from point_and_pick.joint_stream import JointStream, StreamEnded

        await self.stop_idle()
        self.at_observe = False
        for (x, y, z), tilt in HI_CANDIDATES:
            a = math.radians(tilt)
            orientation = GraspOrientation(
                approach=ApproachDirection([math.sin(a), 0.0, -math.cos(a)]),
                jaw_yaw_radians=math.pi / 2,
            )
            if (
                fp.ik_pose(
                    await self.station.arm(self.arm).preview_pose(
                        [x, y, z], orientation
                    ),
                    0.004,
                )
                is not None
            ):
                await fp.move(self.lease, self.arm, [x, y, z], orientation, fp.FAST)
                break
        state = await self.station.arm(self.arm).state()
        cam = CameraModel(self.calibration, state)
        q = np.array(state.measured_joints[:5])
        home = q.copy()
        w, h = (
            self.calibration.intrinsics.image_width,
            self.calibration.intrinsics.image_height,
        )
        centre = np.array([w / 2, h * 0.45])
        seen_at, first_seen, smoothed = None, None, None
        log("say hi: wave at the robot")
        t0 = time.perf_counter()
        done = False
        for _attempt in range(
            6
        ):  # the station can end a stream (e.g. a refused goal): restart it
            if done:
                break
            try:
                q = np.array(
                    (await self.station.arm(self.arm).state()).measured_joints[:5]
                )
                async with JointStream(
                    self.station, self.lease, self.arm, list(q), 1.0
                ) as stream:
                    while True:
                        image = await self.wrist()
                        now = time.perf_counter()
                        palm, source = await self.find_hand(image)
                        if palm is None:
                            fp.publish_view(image, status="SAY HI: wave at me")
                            if seen_at and now - seen_at > HI_GONE_S:
                                log("hand gone: going to the observe pose")
                                done = True
                                break
                            if not seen_at and now - t0 > 90:
                                log("no hand for 90 s: going to the observe pose")
                                done = True
                                break
                            continue
                        seen_at = now
                        if first_seen is None:
                            first_seen = now
                            log(f"hi! I see your hand ({source})")
                        p = np.array(palm, float)
                        smoothed = p if smoothed is None else 0.5 * smoothed + 0.5 * p
                        fp.publish_view(
                            image,
                            (p[0] - 60, p[1] - 60, p[0] + 60, p[1] + 60),
                            None,
                            "HI! following your hand",
                            True,
                        )
                        point = cam.point_along(
                            q, (float(smoothed[0]), float(smoothed[1])), HI_HAND_DEPTH_M
                        )
                        base_px = cam.project(q, point)
                        jac = np.zeros((2, 2))
                        for k, joint in enumerate((0, 3)):  # pan and wrist flex
                            dq = q.copy()
                            dq[joint] += 0.01
                            jac[:, k] = (cam.project(dq, point) - base_px) / 0.01
                        try:
                            step = np.linalg.solve(jac, centre - smoothed)
                        except np.linalg.LinAlgError:
                            continue
                        step = np.clip(0.3 * step, -0.04, 0.04)
                        q[0] = np.clip(q[0] + step[0], home[0] - 1.0, home[0] + 1.0)
                        q[3] = np.clip(q[3] + step[1], home[3] - 0.6, home[3] + 0.6)
                        stream.set_goal(list(q))
            except StreamEnded as error:
                log(f"hi stream ended ({error}); restarting it")
                await self.settle()
        await self.go_observe()


# ---------------------------------------------------------------- command loop


def parse(line: str) -> tuple[str, str]:
    text = line.strip().lower().rstrip("?.!")
    if len(text) <= 2 and text not in ("hi", "q"):
        return "", ""  # stray keystrokes
    found = [
        (m.start(), m.group(0))
        for m in re.finditer(
            r"give me|hand me|pass me|bring me|get me|pick up|which one is|which is|where is|point (?:at|to)|show me|precise (?:on|off)",
            text,
        )
    ]
    if found:
        text = text[max(found)[0] :]  # the last command in a line garbled by log output
    for lead in (
        "give me the",
        "which one is the",
        "pick up the",
    ):  # "give me thegive me the pole" -> last one
        if text.count(lead) > 1:
            text = text[text.rindex(lead) :]
    if not text:
        return "", ""
    if text in ("q", "quit", "exit", "stop"):
        return "quit", ""
    if text in ("hi", "hello", "hey", "wave"):
        return "hi", ""
    if text in ("scan", "list", "observe"):
        return text, ""
    if text in (
        "calibrate",
        "calibrate phone",
        "calibrate camera",
        "calibrate cameras",
    ):
        return "calibrate", ""
    if text in ("precise on", "precise off"):
        return "precise", text.split()[1]
    m = re.match(
        r"(?:which one is|which is|where is|where's|point (?:at|to)|show me)\s+(.+)",
        text,
    )
    if m:
        return "which", m.group(1)
    m = re.match(
        r"(?:give me|hand me|pass me|bring me|get me|grab|pick up|get)\s+(.+)", text
    )
    if m:
        return "give", m.group(1)
    return "unknown", text


async def main() -> None:  # noqa: C901 - the demo's top-level command loop: one branch per spoken/typed command
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str] = asyncio.Queue()

    def read_stdin() -> None:
        for line in sys.stdin:
            if loop.is_closed():
                return
            loop.call_soon_threadsafe(queue.put_nowait, line)
        if not loop.is_closed():
            loop.call_soon_threadsafe(queue.put_nowait, "quit")

    threading.Thread(target=read_stdin, daemon=True).start()
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        async with station.holding_lease("demo") as lease:
            await fp.setup(station, lease, arm)
            demo = Demo(station, lease, arm)
            demo.phone = None
            if os.environ.get("LIVEKIT_URL"):
                from phone_feed import PhoneFeed

                try:
                    demo.phone = PhoneFeed("scene")
                    link, is_new = demo.phone.invite(fp.HERE / "calibration")
                    await demo.phone.start()
                    if is_new:
                        print(
                            f"\niPhone: scan the QR code that just opened (link valid 7 days, same every run):\n{link}\n",
                            flush=True,
                        )
                        __import__("subprocess").run(
                            ["open", demo.phone.viewer_link()], check=False
                        )
                    else:
                        log(
                            f"iPhone: same link as before (room {demo.phone.room_name}); keep the phone page open"
                        )
                except (
                    Exception
                ) as error:  # the demo still runs on the wrist camera alone
                    log(f"iPhone feed unavailable: {error}")
                    demo.phone = None
            demo.has_scene_camera = False
            demo.load_phone_calibration()
            if demo.phone is not None and demo.phone_h is None:
                log(
                    "iPhone not calibrated yet: put the ChArUco board on the table and type 'calibrate' "
                    "(until then the hand-over uses the wrist camera only)"
                )
            log(
                f"cameras: wrist{' + iPhone' if demo.has_scene_camera else ' (iPhone not joined yet: scan the QR code)'}"
            )
            preview = await station.arm(arm).preview_pose(
                list(OBSERVE), fp.track_orientation(*OBSERVE[:2])
            )
            observe_pose = fp.ik_pose(preview, 1.0)
            if observe_pose is None:
                raise SystemExit(f"the observe pose {OBSERVE} isn't reachable")
            demo._observe_quat = list(observe_pose.quaternion)
            await lease.arm(arm).set_gripper(
                READY_OPENING, max_joint_speed=fp.GRIPPER_FAST
            )
            agent = asyncio.create_task(demo.scene_agent())
            print(
                "\nReady. Type: hi | which one is the <object> | give me the <object> | calibrate | scan | list | observe | quit\n",
                flush=True,
            )
            await demo.hi()  # the run starts with saying hi
            while True:
                line = await queue.get()
                command, arg = parse(line)
                if not command:
                    continue
                if command == "quit":
                    break
                t0 = time.perf_counter()
                async with demo.busy:
                    try:
                        if command == "hi":
                            await demo.hi()
                        elif command == "observe":
                            await demo.go_observe()
                        elif command == "calibrate":
                            await demo.calibrate_phone()
                        elif command == "precise":
                            global DIRECT_GRASP
                            DIRECT_GRASP = arg == "off"
                            log(
                                "grasp mode: "
                                + (
                                    "direct from the first sighting"
                                    if DIRECT_GRASP
                                    else "PD lock at hover"
                                )
                            )
                        elif command == "scan":
                            await demo.scan_if_needed(force=True)
                        elif command == "list":
                            for o in demo.objects.values():
                                print(
                                    f"  {o.name}: {o.desc}, {'hollow' if o.hollow else 'solid'}, ~{o.width_mm:.0f}x{o.height_mm:.0f} mm, "
                                    f"at {None if o.xy is None else np.round(o.xy * 1000).astype(int)} mm, grip {o.grip()}",
                                    flush=True,
                                )
                        elif command == "which":
                            await demo.which(arg)
                        elif command == "give":
                            await demo.give(arg)
                        else:
                            print(
                                f"? didn't understand '{arg}'. Try: which one is the tape / give me the box",
                                flush=True,
                            )
                            continue
                        log(f"done: {line.strip()} ({time.perf_counter() - t0:.1f}s)")
                    except SystemExit as problem:
                        log(f"couldn't do '{line.strip()}': {problem}")
                        await station.arm(arm).stop()
                        try:
                            await demo.go_observe()
                        except SystemExit as again:
                            log(f"and couldn't get back to the observe pose: {again}")
            agent.cancel()
            await demo.stop_idle()
            await station.arm(arm).stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:

        async def stop() -> None:
            async with StationClient() as station:
                await station.arm(await station.resolve_arm_name(None)).stop()

        asyncio.run(stop())
        print("\nstopped: the arm holds its pose")
