import unittest
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import patch

import numpy as np
from point_and_pick import grasp_pose
from point_and_pick.grasp_pose import GraspPlan, plan_grasp, sideways_unit
from point_and_pick.skills import grasp
from point_and_pick.skills.arm import ArmContext
from point_and_pick.skills.base import SkillResult

from hebbian_rua import StationClient
from hebbian_rua.client.station_types import ResultOutcome


async def cartesian_solutions(
    station: StationClient,
    arm: str,
    poses: list[tuple[np.ndarray, np.ndarray]],
    exact: list[bool],
) -> list[list[float] | None]:
    # WHY: Cartesian coordinates in place of joints expose planned jaw geometry
    # independently of the station's IK and hardware availability.
    return [position.tolist() for position, _ in poses]


class GraspTests(unittest.IsolatedAsyncioTestCase):
    async def make_plan(
        self,
        height: float | None = 0.024,
        side: Literal["left", "right"] = "left",
        rim: float | None = None,
    ) -> GraspPlan:
        with patch.object(grasp_pose, "_solve", cartesian_solutions):
            plan = await plan_grasp(
                cast(StationClient, None),
                "arm",
                "top",
                np.array([0.25, 0.0, 0.015]),
                0.024,
                side,
                rim,
                object_height_m=height,
            )
        assert isinstance(plan, GraspPlan), plan
        return plan

    async def test_short_roll_has_clearance_on_both_sides_and_no_press(self) -> None:
        for flipped in (False, True):
            for side in ("left", "right"):
                with self.subTest(flipped=flipped, side=side):
                    with patch.object(grasp_pose, "JAWS_FLIPPED", flipped):
                        plan = await self.make_plan(side=side)
                    self.assertEqual(plan.strategy, "centred")
                    self.assertIsNone(plan.press)
                    direction = plan.fixed_jaw_side * sideways_unit(plan.grip_m)
                    gap = 0.010 + plan.opening * 1.5 * 0.081
                    fixed_face = plan.grip_m + 0.005 * direction
                    moving_face = fixed_face - gap * direction
                    midpoint = (fixed_face + moving_face) / 2
                    self.assertAlmostEqual(
                        float(np.dot(midpoint - plan.object_m, direction)), 0.0
                    )
                    for face in (fixed_face, moving_face):
                        clearance = abs(float(np.dot(face - plan.object_m, direction)))
                        self.assertGreaterEqual(clearance - 0.024, 0.0099)
                    self.assertAlmostEqual(gap, 0.068)
                    np.testing.assert_allclose(
                        np.array(plan.lift) - plan.path[-1], [0.0, 0.0, 0.06]
                    )
                    self.assertIn("centred", plan.description)
                    self.assertIn("centred", str(plan.table()[4]["action"]))

    async def test_tall_unknown_and_explicit_rim_grasps_keep_press(self) -> None:
        for height, rim in ((0.16, None), (None, None), (0.073, None), (0.024, 0.005)):
            with self.subTest(height=height, rim=rim):
                plan = await self.make_plan(height=height, rim=rim)
                self.assertEqual(plan.strategy, "offset_and_press")
                self.assertIsNotNone(plan.press)
                np.testing.assert_allclose(
                    np.array(plan.lift) - plan.press, [0.0, 0.0, 0.06]
                )
                direction = plan.fixed_jaw_side * sideways_unit(plan.grip_m)
                self.assertAlmostEqual(
                    float(np.dot(plan.grip_m - plan.object_m, direction)), 0.027
                )

    async def test_close_skips_slide_only_for_centred_grasp(self) -> None:
        for height, expected_moves in ((0.024, 0), (0.16, 1)):
            with self.subTest(height=height):
                plan = await self.make_plan(height=height)
                moves: list[list[float]] = []
                openings: list[float] = []

                async def move(
                    joints: list[float], moves: list[list[float]] = moves
                ) -> None:
                    moves.append(joints)

                async def close(
                    opening: float, openings: list[float] = openings
                ) -> SimpleNamespace:
                    openings.append(opening)
                    return SimpleNamespace(outcome=ResultOutcome.COMPLETED)

                async def state() -> SimpleNamespace:
                    return SimpleNamespace(gripper_opening=0.25)

                async def stop() -> SimpleNamespace:
                    return SimpleNamespace(outcome=ResultOutcome.COMPLETED)

                arm = SimpleNamespace(set_gripper=close, state=state, stop=stop)
                ctx = cast(
                    ArmContext,
                    SimpleNamespace(
                        arm="arm",
                        move=move,
                        lease=SimpleNamespace(arm=lambda _, arm=arm: arm),
                        station=SimpleNamespace(arm=lambda _, arm=arm: arm),
                    ),
                )
                result = await grasp.TrackNPickTop(ctx)._press_and_close("roll", plan)
                self.assertEqual(result, 0.25)
                self.assertEqual(len(moves), expected_moves)
                # Closed again once to confirm the jaw had stopped at 0.25.
                self.assertEqual(openings, [0.0, 0.0])

    async def test_centred_recheck_keeps_outer_roll_width_and_height(self) -> None:
        plan = await self.make_plan()

        async def move(joints: list[float]) -> None:
            pass

        ctx = cast(
            ArmContext,
            SimpleNamespace(station=None, arm="arm", move=move, motion_log=None),
        )
        skill = grasp.TrackNPickTop(ctx)
        skill._trace = []
        args = grasp.TopInput(target=grasp.Target(label="red tape roll"))

        # WHY: A row crossing the hole measures a wall; it must not narrow the
        # opening below the roll's outside diameter during the closer check.
        async def not_beyond_view(label, grasp_plan, half_width, args):  # noqa: ANN001, ANN202
            return grasp_plan, None

        with (
            patch.object(
                skill, "_step_forward_while_beyond_view", side_effect=not_beyond_view
            ),
            patch.object(
                skill,
                "_measure_from_pre_grasp",
                return_value=(0.005, 0.015, 0.0),
            ),
            patch.object(grasp_pose, "_solve", cartesian_solutions),
        ):
            result = await skill._centre("red tape roll", plan, 0.024, args)
        assert not isinstance(result, SkillResult)
        regrasp, _, half_width = result
        self.assertEqual(half_width, 0.024)
        self.assertEqual(regrasp.object_height_m, 0.024)
        self.assertEqual(regrasp.strategy, "centred")
        self.assertAlmostEqual(float(regrasp.object_m[1]), 0.005)


if __name__ == "__main__":
    unittest.main()
