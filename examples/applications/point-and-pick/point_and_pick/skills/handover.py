"""Hand-over skills: place what is held on a person's hand, or take from it.

User decision (overrides CLAUDE.md R6 for these skills): full approach. The
arm comes down to the hand as it would to the table: placing releases with
the object's bottom about PLACE_CLEARANCE_MM above the palm; taking grips the
object resting in the palm. Every move near the hand runs at HAND_SPEED_RAD_S,
half the contact speed, and the stop button stays in reach.

Both start from the observe pose (the hand-tracking pose) and measure the palm
afresh from a posed wrist frame (the arm still), so a hand that moved since
the gesture is found where it is now. Both end back at the observe pose.

Also here: the scene agent's hand-off. On a gesture it must call scene_observe
first; prompt_wrist refuses until it has, then passes its message on.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from pydantic import Field

from point_and_pick.gesture_watch import find_palm
from point_and_pick.grasp_pose import plan_grasp
from point_and_pick.hand_detector import HandDetector
from point_and_pick.shared_context import SharedContext
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.drop import (
    RELEASE_OPENING,
    _plan_drop,
    release_height_mm,
)
from point_and_pick.skills.grasp import (
    HELD_MIN_OPENING,
    TrackNPickTop,
    _gripper,
    _measured_opening,
)
from point_and_pick.skills.survey import NoInput, SceneObserve
from point_and_pick.workspace import go_high

HAND_SPEED_RAD_S = 0.25
"""Every move near the hand: half the contact speed."""
PALM_SURFACE_M = 0.015
"""From the palm's centre (MediaPipe landmarks) up to the skin of an open,
upturned palm."""
OBJECT_ABOVE_PALM_M = 0.025
"""Taking: grip this far above the palm's centre (an object resting on it)."""


class _HandSkill[Input: SkillInput](Skill[Input]):
    moves_arm = True

    def __init__(self, ctx: ArmContext) -> None:
        self._ctx = ctx
        self._detector: HandDetector | None = None

    async def _palm(self) -> np.ndarray | SkillResult:
        """From the observe pose, where the palm is now (robot frame)."""
        ctx = self._ctx
        failed = await go_high(ctx, keep_turn=True)
        if failed is not None:
            return failed
        if self._detector is None:
            self._detector = HandDetector(smooth=False)
        frame = await ctx.wrist_frame()
        found = find_palm(self._detector, frame, ctx.calibration)
        if found is not None:
            return found[1]
        # Top-down skin-contour fallback (ported from mintie/fast_pick) when
        # MediaPipe misses an upturned palm viewed straight from above.
        from point_and_pick.skills.demo_actions import HAND_PLANE_Z_M, skin_palm_px

        skin_px = skin_palm_px(frame.image_bgr)
        if skin_px is not None:
            origin, direction = ctx.calibration.pixel_ray_in_world(frame.tool, skin_px)
            if direction[2] < -1e-3:
                t_hit = (HAND_PLANE_Z_M - origin[2]) / direction[2]
                if 0.05 < t_hit < 0.80:
                    return (origin + t_hit * direction).astype(np.float64)
        return SkillResult.error(
            "can't see a hand from the observe pose",
            hint="hold the hand out, palm up, in front of the arm",
        )

    async def _moves(self, joints: list[list[float]], stage: str) -> SkillResult | None:
        for target in joints:
            failed = await self._ctx.move(target, max_speed_rad_s=HAND_SPEED_RAD_S)
            if failed is not None:
                return SkillResult(
                    {**failed.data, "stage_reached": stage},
                    is_error=True,
                    halt=failed.halt,
                    interrupted=failed.interrupted,
                )
        return None


class PlaceOnHand(_HandSkill[NoInput]):
    name = "place_on_hand"
    description = (
        "Place what the gripper holds on the person's hand: from the observe pose "
        "find the palm, lower the object onto it slowly (released about 5 mm "
        "above the palm), open, lift away and return to the observe pose. Needs "
        "something held and an open hand in the wrist camera's view."
    )
    input_model = NoInput

    async def run(self, args: NoInput) -> SkillResult:
        ctx = self._ctx
        held = await _measured_opening(ctx)
        if held is None or held < HELD_MIN_OPENING:
            return SkillResult.error("nothing is held to place", gripper_opening=held)
        palm = await self._palm()
        if isinstance(palm, SkillResult):
            return palm
        height_mm = release_height_mm(None, ctx.held_hang_m)
        release = palm + np.array([0.0, 0.0, PALM_SURFACE_M + height_mm / 1000])
        plan = await _plan_drop(ctx, "top", release)
        if isinstance(plan, str):
            return SkillResult.error(plan, palm_mm=_mm(palm))
        path, lift, tilt = plan
        failed = await ctx.travel(path[0])
        if failed is None:
            failed = await self._moves(path[1:], "lowering onto the hand")
        if failed is not None:
            return failed
        failed = await _gripper(ctx, RELEASE_OPENING)
        if failed is not None:
            return failed
        ctx.held_hang_m = None
        failed = await self._moves([lift], "released")
        if failed is not None:
            return failed
        await go_high(ctx, keep_turn=True)
        return SkillResult(
            {
                "stage_reached": "placed_on_hand",
                "palm_mm": _mm(palm),
                "release_mm": _mm(release),
                "fingers_deg_from_down": tilt,
            }
        )


class TakeInput(SkillInput):
    object_width_mm: int = Field(
        40,
        ge=10,
        le=80,
        description="Rough width of the object in the hand (from the wrist image).",
    )


class TakeFromHand(_HandSkill[TakeInput]):
    name = "take_from_hand"
    description = (
        "Take the object resting in the person's hand: from the observe pose find "
        "the palm, come down slowly over it, close on the object until the "
        "gripper stops, lift and return to the observe pose. Needs the gripper "
        "empty and a hand in the wrist camera's view."
    )
    input_model = TakeInput

    async def run(self, args: TakeInput) -> SkillResult:
        ctx = self._ctx
        held = await _measured_opening(ctx)
        if held is not None and held >= HELD_MIN_OPENING:
            return SkillResult.error(
                "the gripper already holds something", gripper_opening=held
            )
        palm = await self._palm()
        if isinstance(palm, SkillResult):
            return palm
        grip = palm + np.array([0.0, 0.0, OBJECT_ABOVE_PALM_M])
        grasp = await plan_grasp(
            ctx.station,
            ctx.arm,
            "top",
            grip,
            args.object_width_mm / 2000,
            object_height_m=None,
            force_centred=True,
        )
        if isinstance(grasp, str):
            return SkillResult.error(grasp, palm_mm=_mm(palm))
        failed = await _gripper(ctx, grasp.opening)
        if failed is None:
            failed = await ctx.travel(grasp.transit)
        if failed is None:
            failed = await self._moves(grasp.path, "approaching the hand")
        if failed is not None:
            return failed
        closed = await TrackNPickTop(ctx)._press_and_close("object in hand", grasp)
        if isinstance(closed, SkillResult):
            return closed
        failed = await self._moves([grasp.lift], "lifting from the hand")
        if failed is not None:
            return failed
        ctx.held_hang_m = OBJECT_ABOVE_PALM_M - PALM_SURFACE_M
        await go_high(ctx, keep_turn=True)
        return SkillResult(
            {
                "stage_reached": "taken_from_hand",
                "palm_mm": _mm(palm),
                "gripper_opening": closed,
                "probably_holding": closed is not None and closed >= HELD_MIN_OPENING,
            }
        )


@dataclass
class GestureSession:
    """One gesture's hand-off: whether the scene agent has looked yet."""

    observed: bool = False


class SceneObserveFirst(SceneObserve):
    """scene_observe that records it ran, for prompt_wrist's check.

    Supports both a calibrated 3D scene camera and an uncalibrated/locked phone
    scene stream (listing visible objects without relying on stale 3D poses).
    """

    def __init__(
        self,
        ctx: ArmContext,
        shared: SharedContext,
        session: GestureSession,
        latest_scene: Callable[[], np.ndarray] | None = None,
    ) -> None:
        super().__init__(ctx, shared)
        self._session = session
        self._latest_scene = latest_scene

    async def run(self, args: NoInput) -> SkillResult:
        if self._ctx.scene is not None and not self._ctx.phone_search_locked:
            result = await super().run(args)
            if not result.is_error:
                self._session.observed = True
            return result
        if self._latest_scene is None:
            return SkillResult.error("no scene camera frame available yet")
        try:
            image = self._latest_scene()
        except Exception as exc:
            return SkillResult.error(str(exc))
        objects, _ = await self._ctx.finder.list_views(
            [("The scene camera's view.", image)]
        )
        self._session.observed = True
        return SkillResult(
            {
                "calibrated": False,
                "items": [
                    {"label": o.label, "box_px": list(o.box_px)} for o in objects
                ],
                "note": (
                    "Scene camera is uncalibrated; inspect the attached scene image "
                    "(and the drawn index-finger ray when pointing) to name the "
                    "exact target item in prompt_wrist."
                ),
            }
        )


class PromptInput(SkillInput):
    message: str = Field(
        description=(
            "For the wrist agent: what the person seems to want (give, take, the "
            "pointed item) and what is near the hand, from your scene_observe."
        )
    )


class PromptWrist(Skill[PromptInput]):
    name = "prompt_wrist"
    description = (
        "Hand the gesture to the wrist agent with your message (it checks the "
        "gripper and decides: place on the hand, take from it, or pick the item "
        "and place it). Only after scene_observe."
    )
    input_model = PromptInput

    def __init__(self, session: GestureSession, send: Callable[[str], None]) -> None:
        self._session = session
        self._send = send

    async def run(self, args: PromptInput) -> SkillResult:
        if not self._session.observed:
            return SkillResult.error("call scene_observe first, then prompt_wrist")
        self._send(args.message)
        return SkillResult({"prompted": True})


def nearest_item(
    shared: SharedContext, point_m: np.ndarray, limit_m: float = 0.08
) -> str | None:
    """The label of the shared-context item nearest a table point, within limit."""
    best: tuple[float, str] | None = None
    for item in shared.items:
        if item.table_mm is None:
            continue
        here = np.array(item.table_mm[:2], dtype=float) / 1000
        distance = float(np.linalg.norm(here - point_m[:2]))
        if distance <= limit_m and (best is None or distance < best[0]):
            best = (distance, item.label)
    return None if best is None else best[1]


def _mm(point: np.ndarray) -> list[int]:
    return [round(float(v) * 1000) for v in point]
