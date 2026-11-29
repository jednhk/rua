import unittest
import uuid
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
from google.genai import types as genai_types
from point_and_pick import grasp_pose
from point_and_pick.grasp_pose import PREVIEW_BATCH, GraspPlan, plan_grasp
from point_and_pick.object_finder import (
    ObjectFinder,
    _gemini_thinking_fast,
    _parse_box,
    finger_overlap,
)
from point_and_pick.skills.agent_loop import AgentLoop, _gemini_thinking_config
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.base import Skill, SkillInput, SkillResult
from point_and_pick.skills.demo_actions import skin_palm_px
from point_and_pick.skills.events import AgentEvent
from point_and_pick.skills.router import SkillRouter
from point_and_pick.skills.sequence import (
    DirectIntent,
    format_skill_reply,
    parse_direct_intent,
)
from point_and_pick.workspace import go_observe
from point_and_pick.wrist_camera import WristCameraCalibration

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import PosePreviewCandidate
from hebbian_rua.client.station_client import Lease


class FakeMoveSkill(Skill[SkillInput]):
    name = "track_n_pick_top"
    description = "fake pick"
    input_model = SkillInput
    moves_arm = True

    async def run(self, args: SkillInput) -> SkillResult:
        del args
        return SkillResult(
            {
                "stage_reached": "lifted",
                "grip_mm": [220, 0, 15],
                "gripper_opening": 0.41,
                "probably_holding": True,
            }
        )


class SequenceWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def test_direct_intent_parses_pick_drop_and_compound(self) -> None:
        self.assertEqual(
            parse_direct_intent("pick up the red pen"),
            DirectIntent(kind="pick", pick_label="red pen", pick_kind=None),
        )
        self.assertEqual(
            parse_direct_intent("grab the blue box from the side"),
            DirectIntent(kind="pick", pick_label="blue box", pick_kind="side"),
        )
        self.assertEqual(
            parse_direct_intent("put it on the table"),
            DirectIntent(kind="drop", drop_label="table", drop_angle_deg=None),
        )
        self.assertEqual(
            parse_direct_intent("put it on the table to the left"),
            DirectIntent(kind="drop", drop_label="table", drop_angle_deg=60.0),
        )
        self.assertEqual(
            parse_direct_intent("put it on the checkerboard paper"),
            DirectIntent(
                kind="drop", drop_label="checkerboard paper", drop_angle_deg=None
            ),
        )
        self.assertEqual(
            parse_direct_intent(
                "pick up the red pen and put it on the checkerboard paper"
            ),
            DirectIntent(
                kind="pick_and_drop",
                pick_label="red pen",
                pick_kind=None,
                drop_label="checkerboard paper",
                drop_angle_deg=None,
            ),
        )
        self.assertEqual(
            parse_direct_intent("What's on the table?"),
            DirectIntent(kind="survey"),
        )
        self.assertEqual(
            parse_direct_intent("Wave hi!"),
            DirectIntent(kind="hi"),
        )
        self.assertEqual(
            parse_direct_intent("hello"),
            DirectIntent(kind="hi"),
        )
        self.assertEqual(
            parse_direct_intent("Which one is the red tape roll?"),
            DirectIntent(kind="point", pick_label="red tape roll"),
        )
        self.assertEqual(
            parse_direct_intent("point at the blue block"),
            DirectIntent(kind="point", pick_label="blue block"),
        )

    def test_direct_intent_defers_unsafe_or_sdk_requests_to_carbon(self) -> None:
        for deferred in (
            "hand me the red pen",
            "give it to my hand",
            "show me the red pen",
            "pick up the cup of water",
            "move the wrist 5 cm up",
            "open the gripper halfway",
            "pick up the bigger cylinder",
            "pick it up",
            "do not pick up the blue box",
        ):
            with self.subTest(text=deferred):
                self.assertIsNone(parse_direct_intent(deferred))

    async def test_terminal_skill_completes_in_one_agent_call(self) -> None:
        router = SkillRouter([FakeMoveSkill()])
        loop = AgentLoop(router)
        call_count = 0

        class FakeModels:
            async def generate_content(
                self, *, model: str, contents: object, config: object
            ) -> genai_types.GenerateContentResponse:
                del model, contents, config
                nonlocal call_count
                call_count += 1
                return genai_types.GenerateContentResponse(
                    candidates=[
                        genai_types.Candidate(
                            finish_reason=genai_types.FinishReason.STOP,
                            content=genai_types.Content(
                                role="model",
                                parts=[
                                    genai_types.Part(
                                        function_call=genai_types.FunctionCall(
                                            id="pick-1",
                                            name="track_n_pick_top",
                                            args={},
                                        )
                                    )
                                ],
                            ),
                        )
                    ]
                )

        with patch.object(
            loop, "_gemini_aio", return_value=SimpleNamespace(models=FakeModels())
        ):
            reply = await loop.handle(
                AgentEvent("task", {"type": "task", "request": "pick something nice"})
            )

        # Terminal pick skill completes in 1 single LLM call (no 2nd paraphrase call).
        self.assertEqual(call_count, 1)
        self.assertIn("Lifted 6 cm", reply)
        self.assertIn("holding", reply)
        self.assertEqual(loop._gemini_history[-1].role, "model")

    async def test_all_tilts_go_in_single_preview_batch_and_flat_forces_centred(
        self,
    ) -> None:
        self.assertGreaterEqual(PREVIEW_BATCH, 200)
        batches: list[int] = []

        async def fake_preview_poses(
            candidates: list[PosePreviewCandidate],
        ) -> object:
            batches.append(len(candidates))
            results = [
                SimpleNamespace(
                    id=c.id,
                    answer=SimpleNamespace(
                        status="projected",
                        projection=SimpleNamespace(
                            outcome=grasp_pose.ProjectedPoseOutcome.model_construct(
                                within_tolerance=True,
                                pose=SimpleNamespace(  # type: ignore[arg-type]
                                    joints=[0.0, -1.0, 0.5, 1.0, 0.0],
                                    position_error_meters=0.0,
                                    orientation_error_radians=0.0,
                                ),
                            )
                        ),
                    ),
                )
                for c in candidates
            ]
            return SimpleNamespace(results=results)

        fake_station = SimpleNamespace(
            arm=lambda _name: SimpleNamespace(preview_poses=fake_preview_poses)
        )
        # Even when height is unknown (None), force_centred=True (lying_flat) chooses centred!
        plan = await plan_grasp(
            cast(StationClient, fake_station),
            "arm",
            "top",
            np.array([0.22, 0.0, 0.015]),
            0.015,
            fixed_jaw="left",
            rim_wall_m=None,
            object_height_m=None,
            force_centred=True,
        )
        assert isinstance(plan, GraspPlan)
        self.assertEqual(len(batches), 1)
        self.assertEqual(plan.strategy, "centred")
        self.assertIsNone(plan.press)

    async def test_go_observe_is_noop_when_already_at_target(self) -> None:
        survey_joints = [0.0, -1.36, 0.27, 1.65, -1.51]
        travel_called = False

        class FakeKin:
            lower = np.array([-1.9, -1.9, -1.9, -1.7, -3.1])
            upper = np.array([1.9, 1.9, 1.9, 1.7, 3.1])

            def world_from_tool(self, joints: object) -> np.ndarray:
                pan = float(np.asarray(joints)[0])
                mat = np.eye(4)
                mat[:3, 3] = [0.0388 + 0.14 * np.cos(pan), 0.14 * np.sin(pan), 0.22]
                return mat

        async def fake_travel(_joints: list[float]) -> SkillResult | None:
            nonlocal travel_called
            travel_called = True
            return None

        async def fake_clear() -> SkillResult | None:
            return None

        async def fake_joints() -> list[float]:
            return list(survey_joints)

        async def fake_kin() -> FakeKin:
            return FakeKin()

        fake_ctx = cast(
            ArmContext,
            SimpleNamespace(
                camera="sim_wrist",
                kinematics=fake_kin,
                clear_of_table=fake_clear,
                joints=fake_joints,
                travel=fake_travel,
            ),
        )
        with patch(
            "point_and_pick.workspace.survey_pose", return_value=list(survey_joints)
        ):
            res = await go_observe(fake_ctx, 0.0)
        self.assertIsNone(res)
        self.assertFalse(travel_called)

    async def test_clear_of_table_sends_uuid_v4_candidate_ids(self) -> None:
        seen_ids: list[str] = []

        async def fake_state() -> object:
            return SimpleNamespace(
                tool=SimpleNamespace(
                    position=[0.16, 0.0, 0.03], quaternion=[0.0, 0.0, 0.0, 1.0]
                )
            )

        async def fake_preview_poses(
            candidates: list[PosePreviewCandidate],
        ) -> object:
            seen_ids.extend(c.id for c in candidates)
            return SimpleNamespace(results=[])

        fake_station = SimpleNamespace(
            arm=lambda _name: SimpleNamespace(
                state=fake_state, preview_poses=fake_preview_poses
            )
        )
        ctx = ArmContext(
            cast(StationClient, fake_station),
            cast(Lease, None),
            "arm",
            "sim_wrist",
            cast(WristCameraCalibration, None),
            cast(ObjectFinder, None),
        )
        await ctx.clear_of_table()
        self.assertEqual(len(seen_ids), 4)
        for cid in seen_ids:
            parsed = uuid.UUID(cid)
            self.assertEqual(parsed.version, 4)

    def test_format_skill_reply_covers_drop_and_pick_and_drop(self) -> None:
        self.assertIn(
            "Dropped onto 'table'",
            format_skill_reply(
                "track_n_drop_top",
                {"target": "table", "release_mm": [220, 0, 40]},
            ),
        )
        self.assertIn(
            "Picked up 'red pen' and dropped onto 'checkerboard paper'",
            format_skill_reply(
                "pick_and_drop",
                {
                    "picked": "red pen",
                    "dropped_on": "checkerboard paper",
                    "release_mm": [250, -30, 40],
                },
            ),
        )
        self.assertIn(
            "Waved hello",
            format_skill_reply("wave_hi", {"saw_hand": True}),
        )
        self.assertIn(
            "Pointed above 'red tape roll'",
            format_skill_reply(
                "point_at_item",
                {"label": "red tape roll", "pointed_mm": [210, 15, 55]},
            ),
        )
        self.assertIn(
            "Picked up 'red cylinder' and placed it gently onto your hand",
            format_skill_reply(
                "give_to_hand",
                {"given": "red cylinder", "release_mm": [230, 0, 50]},
            ),
        )
        self.assertIn(
            "Placed held item onto your hand",
            format_skill_reply("place_on_hand", {"release_mm": [220, 10, 55]}),
        )
        self.assertIn(
            "Took object from your hand",
            format_skill_reply(
                "take_from_hand", {"palm_mm": [220, 10, 35], "gripper_opening": 0.38}
            ),
        )

    def test_finger_mask_rejects_soft_jaw_boxes_and_keeps_table_items(self) -> None:
        # Box covering the soft gripper finger at bottom-center-right (1280x720).
        self.assertGreater(finger_overlap((680, 500, 950, 710), 1280, 720), 0.9)
        rejected, reason = _parse_box(
            {
                "found": True,
                "label": "grey finger",
                "box_2d": [700, 530, 985, 740],
            },
            1280,
            720,
            reject_finger=True,
        )
        self.assertIsNone(rejected)
        self.assertIn("gripper finger", reason)

        # Normal object box near the center of the table is accepted cleanly.
        accepted, ok_reason = _parse_box(
            {
                "found": True,
                "label": "red tape roll",
                "box_2d": [250, 350, 420, 490],
            },
            1280,
            720,
            reject_finger=True,
        )
        assert accepted is not None
        self.assertEqual(ok_reason, "ok")
        self.assertEqual(accepted.label, "red tape roll")

    def test_skin_palm_px_finds_top_down_hand_and_masks_finger_region(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Skin patch strictly inside FINGER_REGION_1280 (630..990, 460..720) must be masked out.
        img[500:700, 660:940] = (130, 160, 210)
        self.assertIsNone(skin_palm_px(img))

        # Skin patch in upper-middle workspace is detected near its centroid (400, 260).
        img[160:360, 300:500] = (130, 160, 210)
        palm = skin_palm_px(img)
        assert palm is not None
        self.assertAlmostEqual(palm[0], 400.0, delta=3.0)
        self.assertAlmostEqual(palm[1], 260.0, delta=3.0)

    def test_gemini_4_thinking_never_uses_minimal(self) -> None:
        hydrogen_cfg = cast(
            genai_types.ThinkingConfig,
            _gemini_thinking_fast("gemini-4-hydrogen", genai_types),
        )
        self.assertIsNotNone(hydrogen_cfg)
        self.assertEqual(hydrogen_cfg.thinking_level, genai_types.ThinkingLevel.LOW)

        carbon_low = _gemini_thinking_config("gemini-4-carbon", "low")
        assert carbon_low is not None
        self.assertEqual(carbon_low.thinking_level, genai_types.ThinkingLevel.LOW)

        carbon_fallback = _gemini_thinking_config("gemini-4-carbon", "minimal")
        assert carbon_fallback is not None
        self.assertEqual(carbon_fallback.thinking_level, genai_types.ThinkingLevel.LOW)
