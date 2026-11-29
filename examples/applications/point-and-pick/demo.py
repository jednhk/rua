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

    def grip(self) -> dict:
        """Grip settings from the estimated size: the box (~50 mm) holds at opening ~0.35."""
        opening = float(np.clip(self.width_mm / 143.0, 0.05, 0.8))
        if (
            self.hollow
        ):  # pinch one wall: fixed jaw inside the hole, next to the left wall
            return {
                "open": 0.6,
                "close_to": 0.0,
                "feature": "left",
                "shift_y": 0.0,
                "grasp_z": max(
                    -0.002, min(0.35 * self.height_mm, 25) / 1000 - TABLE_OFFSET
                ),
            }
        return {
            "open": float(min(0.9, opening + 0.15)),
            "close_to": max(0.0, opening - 0.15),
            "feature": "right",
            "shift_y": -0.010,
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


SCENE_PROMPT = """Image 1 is from a fixed iPhone camera across the table from the robot, at about table-top
height, facing the robot: a front view, so judge object heights from it.{wrist_line}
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
        """Breathing at the observe pose: a slow, smooth rise and fall like an idle game character.
        Two IK solutions (low and high) and joint goals streamed at 25 Hz along a cosine between
        them, so each goal is a tiny step (the old 24-pose stepper started and stopped: jittery).
        Fades in from wherever the arm is. Cancelling stops the stream at once (no command latency)."""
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
            start = np.array(
                (await self.station.arm(self.arm).state()).measured_joints[:5]
            )
            async with JointStream(
                self.station, self.lease, self.arm, list(start), 0.6
            ) as stream:
                t0 = time.perf_counter()
                while True:
                    t = time.perf_counter() - t0
                    breath = 0.5 - 0.5 * math.cos(
                        2 * math.pi * t / BOB_PERIOD_S
                    )  # 0 -> 1 -> 0, smooth
                    goal = low + breath * (high - low)
                    fade = min(1.0, t / 1.0)
                    fade = fade * fade * (3 - 2 * fade)  # smoothstep
                    stream.set_goal([float(v) for v in start + fade * (goal - start)])
                    await asyncio.sleep(0.04)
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
                "Image 1 is from a fixed iPhone camera across the table from the robot, at about table-top\n"
                "height, facing the robot: a front view, so judge object heights from it.",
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

    async def locate_now(self, query: str) -> Obj:
        """Known object: fresh position from one template match (~40 ms). Unknown: one model call."""
        obj = self.resolve(query)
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
        return obj

    # ---- PD lock at hover

    async def lock(self, obj: Obj, feature: str) -> np.ndarray:
        """Hover over the object and PD-lock the jaws on it (no model call when its look is known)."""
        hover_xy = obj.xy - self.hover_offset
        await fp.move(
            self.lease, self.arm, [*hover_xy, fp.HOVER_Z], self.orient_down, fp.FAST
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

    def side_orientation(self, xy: Joints) -> QuaternionOrientation:
        """Jaws pointing horizontally away from the base (radial), closing left-right, with the
        fixed jaw on the robot's right like the taught top grip. Built as a full rotation: tool Z =
        approach, tool X = closing line (the station's jaw-yaw convention shifts with tilt)."""
        az = math.atan2(xy[1], xy[0] - fp.PAN_AXIS_X)
        radial = np.array([math.cos(az), math.sin(az), 0.0])
        left = np.array([-math.sin(az), math.cos(az), 0.0])
        taught_x = Rotation.from_quat(self.taught["quaternion"]).as_matrix()[:, 0]
        moving_sign = (
            1.0 if taught_x[1] > 0 else -1.0
        )  # which way along tool X the moving jaw is (+y = left)
        x_axis = moving_sign * left
        z_axis = radial
        y_axis = np.cross(z_axis, x_axis)
        quat = Rotation.from_matrix(np.column_stack([x_axis, y_axis, z_axis])).as_quat()
        return QuaternionOrientation(quaternion=[float(v) for v in quat])

    async def side_pick(self, obj: Obj) -> bool:
        """Approach a tall object horizontally at about half its height, close, lift. Returns False
        (nothing moved) if the side poses are out of reach, so the caller can top-pick instead."""
        if obj.xy is None:
            return False
        az = math.atan2(obj.xy[1], obj.xy[0] - fp.PAN_AXIS_X)
        radial = np.array([math.cos(az), math.sin(az)])
        left = np.array([-math.sin(az), math.cos(az)])
        half = obj.width_mm / 2000
        grip_z = (
            float(
                np.clip(
                    min(0.5 * obj.height_mm, obj.height_mm - 15) / 1000, 0.025, 0.12
                )
            )
            - TABLE_OFFSET
        )
        # tool point (fingertips, at the fixed jaw) just past the centre, beside the object's right face
        grasp_xy = obj.xy + radial * 0.01 - left * (half + 0.005)
        pre_xy = grasp_xy - radial * (half + SIDE_STANDOFF_M)
        orient = self.side_orientation(obj.xy)
        for name, xy in (("pre-grasp", pre_xy), ("grasp", grasp_xy)):
            if (
                fp.ik_pose(
                    await self.station.arm(self.arm).preview_pose(
                        [float(xy[0]), float(xy[1]), grip_z], orient
                    ),
                    0.004,
                )
                is None
            ):
                log(f"side pick: {name} pose not reachable; falling back to a top pick")
                return False
        log(
            f"side pick at {grip_z * 1000 + TABLE_OFFSET * 1000:.0f} mm up (object ~{obj.height_mm:.0f} mm tall)"
        )
        await self.lease.arm(self.arm).set_gripper(
            SIDE_OPEN, max_joint_speed=fp.GRIPPER_FAST
        )
        await fp.move(
            self.lease, self.arm, [*pre_xy, grip_z + 0.04], orient, fp.FAST
        )  # above, then down
        await fp.move(self.lease, self.arm, [*pre_xy, grip_z], orient, fp.CONTACT)
        await fp.move(
            self.lease, self.arm, [*grasp_xy, grip_z], orient, fp.CONTACT
        )  # slide in
        fp.CLOSE_TARGET = max(0.0, obj.width_mm / 143.0 - 0.15)
        held = await fp.close_on_object(self.station, self.lease, self.arm)
        if held is None:
            await self.lease.arm(self.arm).set_gripper(
                SIDE_OPEN, max_joint_speed=fp.GRIPPER_FAST
            )
            await fp.move(self.lease, self.arm, [*pre_xy, grip_z], orient, fp.CONTACT)
            raise SystemExit(f"side pick closed on nothing: missed the {obj.name}")
        await fp.move(
            self.lease, self.arm, [*grasp_xy, grip_z + 0.06], orient, fp.CONTACT
        )  # lift straight up
        return True

    # ---- commands

    async def which(self, query: str) -> None:
        obj = await self.locate_now(query)
        log(f"pointing at the {obj.name}")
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
            f"getting the {obj.name} from the top: {'wall grip' if obj.hollow else 'edge grip'}, open {g['open']:.2f}, "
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
        locked = await self.lock(obj, g["feature"])
        t_lock = time.perf_counter() - t0
        await fp.descend(
            self.lease,
            self.arm,
            [locked[0], locked[1] + g["shift_y"], g["grasp_z"]],
            self.orient_down,
        )
        if obj.hollow:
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
        hand = self.hands.find(image, time.perf_counter())
        if hand is not None:
            return hand.palm_center_px, "hand"
        skin = fp.skin_hand(image)
        return (skin[0], "skin") if skin else (None, None)

    async def drop_on_hand(self, obj: Obj) -> None:
        """PD-follow the palm from the observe height, then go over it, lower, and let go."""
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
                    fp.publish_view(
                        image, status=f"WAITING FOR YOUR HAND (holding {obj.name})"
                    )
                    steady = []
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
        drop_z = max(DROP_Z, HAND_PLANE_Z + 0.03)
        result = await self.lease.arm(self.arm).move_to_pose(
            [float(drop_xy[0]), float(drop_xy[1]), drop_z],
            self.orient_down,
            max_joint_speed=fp.FAST,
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
        try:
            async with JointStream(
                self.station, self.lease, self.arm, list(q), 1.5
            ) as stream:
                t0 = time.perf_counter()
                while True:
                    image = await self.wrist()
                    now = time.perf_counter()
                    palm, source = await self.find_hand(image)
                    if palm is None:
                        fp.publish_view(image, status="SAY HI: wave at me")
                        if seen_at and now - seen_at > HI_GONE_S:
                            log("hand gone: going to the observe pose")
                            break
                        if not seen_at and now - t0 > 90:
                            log("no hand for 90 s: going to the observe pose")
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
                    step = np.clip(0.35 * step, -0.08, 0.08)
                    q[0] = np.clip(q[0] + step[0], home[0] - 1.0, home[0] + 1.0)
                    q[3] = np.clip(q[3] + step[1], home[3] - 0.6, home[3] + 0.6)
                    stream.set_goal(list(q))
        except StreamEnded as error:
            log(f"hi stream ended: {error}")
        await self.go_observe()


# ---------------------------------------------------------------- command loop


def parse(line: str) -> tuple[str, str]:
    text = line.strip().lower().rstrip("?.!")
    if not text:
        return "", ""
    if text in ("q", "quit", "exit", "stop"):
        return "quit", ""
    if text in ("hi", "hello", "hey", "wave"):
        return "hi", ""
    if text in ("scan", "list", "observe"):
        return text, ""
    m = re.match(
        r"(?:which one is|which is|where is|where's|point (?:at|to)|show me)\s+(.+)",
        text,
    )
    if m:
        return "which", m.group(1)
    m = re.match(r"(?:give me|hand me|pass me|bring me|get me|grab)\s+(.+)", text)
    if m:
        return "give", m.group(1)
    return "unknown", text


async def main() -> None:  # noqa: C901 - the demo's top-level command loop: one branch per spoken/typed command
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str] = asyncio.Queue()

    def read_stdin() -> None:
        for line in sys.stdin:
            loop.call_soon_threadsafe(queue.put_nowait, line)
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
                    link = demo.phone.invite(fp.HERE / "runs" / "demo")
                    await demo.phone.start()
                    print(
                        f"\niPhone: scan the QR code that just opened (or open this link on the phone):\n{link}\n",
                        flush=True,
                    )
                except Exception as error:
                    log(f"iPhone feed unavailable: {error}")
                    demo.phone = None
            demo.has_scene_camera = False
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
                "\nReady. Type: hi | which one is the <object> | give me the <object> | scan | list | observe | quit\n",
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
