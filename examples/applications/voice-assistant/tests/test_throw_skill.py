"""Unit tests for the calibrated SO-101 throwing skill and Astra tool wiring."""

from __future__ import annotations

import asyncio
import json
import unittest
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from pydantic import ValidationError
from voice_assistant.astra_runner import (
    UPDATE_PLAN_TOOL,
    _AstraRobotTools,
    _needs_live_observation,
    _next_observation_revisions,
)
from voice_assistant.throw_skill import (
    CAMERA_TOP_ROLL,
    LOOK_FORWARD_JOINTS,
    PAN_MAX_RAD,
    PAN_MIN_RAD,
    SIDEARM_ROLL,
    THROW_HELD_OBJECT_TOOL,
    ThrowHeldObjectArguments,
    ThrowProfile,
    ThrowStyle,
    execute_throw,
    plan_throw,
)

from hebbian_rua import RobotToolCall
from hebbian_rua.client.llm.openai import OpenAIRobotTools


@dataclass
class _FakeMoveResult:
    outcome: str = "completed"
    detail: str | None = None


@dataclass
class _FakeArmState:
    gripper_opening: float = 0.25
    measured_joints: tuple[float, ...] = (0.0, -0.4, 0.3, 0.8, CAMERA_TOP_ROLL)
    measured_joint_velocities: tuple[float, ...] = (3.5, 1.2, 0.0, 3.1, 0.0)
    measured_joint_efforts: tuple[float, ...] = (72.0, 38.0, 9.0, 74.0, 4.0)
    revision: int = 1
    mode: str = "holding"


@dataclass
class _FakeStationState:
    max_joint_speed: float = 5.5


class _FakeArm:
    def __init__(self, state: _FakeArmState) -> None:
        self._state = state

    async def state(self) -> _FakeArmState:
        return self._state


class _FakeLeasedArm:
    def __init__(
        self,
        arm_state: _FakeArmState,
        *,
        swing_outcome: str = "completed",
        swing_delay_s: float = 0.05,
    ) -> None:
        self._arm_state = arm_state
        self.swing_outcome = swing_outcome
        self.swing_delay_s = swing_delay_s
        self.moves: list[dict[str, Any]] = []
        self.gripper_calls: list[dict[str, Any]] = []

    async def move_to_joints(
        self,
        joints: list[float],
        *,
        max_joint_speed: float,
        max_joint_acceleration: float,
        max_joint_jerk: float | None = None,
    ) -> _FakeMoveResult:
        self.moves.append(
            {
                "joints": list(joints),
                "max_joint_speed": max_joint_speed,
                "max_joint_acceleration": max_joint_acceleration,
                "max_joint_jerk": max_joint_jerk,
            }
        )
        if max_joint_jerk is not None:
            await asyncio.sleep(self.swing_delay_s)
            return _FakeMoveResult(outcome=self.swing_outcome)
        return _FakeMoveResult(outcome="completed")

    async def set_gripper(
        self, opening: float, *, max_joint_speed: float
    ) -> _FakeMoveResult:
        self.gripper_calls.append(
            {"opening": opening, "max_joint_speed": max_joint_speed}
        )
        self._arm_state.gripper_opening = opening
        return _FakeMoveResult(outcome="completed")


class _FakeStation:
    def __init__(self, arm_state: _FakeArmState, max_joint_speed: float = 5.5) -> None:
        self._arm = _FakeArm(arm_state)
        self._station_state = _FakeStationState(max_joint_speed=max_joint_speed)
        self.lease_lost = asyncio.Event()

    def arm(self, _name: str) -> _FakeArm:
        return self._arm

    async def state(self) -> _FakeStationState:
        return self._station_state


class _FakeLease:
    def __init__(self, leased_arm: _FakeLeasedArm) -> None:
        self._leased_arm = leased_arm

    def arm(self, _name: str) -> _FakeLeasedArm:
        return self._leased_arm


class PlanThrowTests(unittest.TestCase):
    def test_safety_invariants_across_styles_headings_and_distances(self) -> None:
        styles: tuple[ThrowStyle, ...] = ("sidearm", "wrist_flick", "overhand_2j")
        for style in styles:
            for heading in (-35.0, -15.0, 0.0, 15.0, 35.0):
                for distance in (30.0, 42.0, 48.0, 55.0, 75.0, 95.0):
                    profile = plan_throw(
                        heading_deg=heading,
                        distance_cm=distance,
                        style=style,
                        max_station_speed=5.5,
                        max_station_acceleration=30.0,
                    )
                    # Elbow stays stationary and well away from the -0.15 rad slip zone.
                    self.assertEqual(profile.windup[2], profile.follow_through[2])
                    self.assertGreaterEqual(abs(profile.windup[2] - (-0.15)), 0.30)

                    # Pan stays within calibrated soft bounds.
                    self.assertGreaterEqual(profile.windup[0], PAN_MIN_RAD)
                    self.assertLessEqual(profile.windup[0], PAN_MAX_RAD)
                    self.assertGreaterEqual(profile.follow_through[0], PAN_MIN_RAD)
                    self.assertLessEqual(profile.follow_through[0], PAN_MAX_RAD)

                    # Camera-safe wrist_roll orientation (never flipped underneath).
                    expected_roll = (
                        SIDEARM_ROLL if style == "sidearm" else CAMERA_TOP_ROLL
                    )
                    self.assertEqual(profile.windup[4], expected_roll)
                    self.assertEqual(profile.follow_through[4], expected_roll)

                    # Velocity/acceleration respect station caps and release delay > 0.
                    self.assertLessEqual(profile.swing_speed, 5.5)
                    self.assertLessEqual(profile.swing_acceleration, 30.0)
                    self.assertGreater(profile.release_delay_s, 0.0)

    def test_heading_sign_and_distance_scaling(self) -> None:
        center = plan_throw(heading_deg=0.0, distance_cm=48.0, style="sidearm")
        left = plan_throw(heading_deg=20.0, distance_cm=48.0, style="sidearm")
        right = plan_throw(heading_deg=-20.0, distance_cm=48.0, style="sidearm")

        # Positive heading (+Y left) shifts shoulder_pan more negative.
        self.assertLess(left.windup[0], center.windup[0])
        self.assertLess(left.follow_through[0], center.follow_through[0])
        # Negative heading (-Y right) shifts pan more positive and/or releases earlier.
        self.assertGreaterEqual(right.windup[0], center.windup[0])
        self.assertLess(right.release_delay_s, center.release_delay_s)

        # Longer sidearm distance increases speed/accel and shortens release lead time.
        near = plan_throw(distance_cm=38.0, style="sidearm")
        mid = plan_throw(distance_cm=48.0, style="sidearm")
        far = plan_throw(distance_cm=54.0, style="sidearm")
        self.assertLess(near.swing_speed, mid.swing_speed)
        self.assertLess(mid.swing_speed, far.swing_speed)
        self.assertLess(near.swing_acceleration, far.swing_acceleration)
        self.assertGreater(near.release_delay_s, far.release_delay_s)

        # Overhand scales monotonically across long range.
        oh_near = plan_throw(distance_cm=65.0, style="overhand_2j")
        oh_far = plan_throw(distance_cm=95.0, style="overhand_2j")
        self.assertLess(oh_near.swing_speed, oh_far.swing_speed)

        # Station speed cap is respected for both swing and gripper release.
        capped = plan_throw(distance_cm=54.0, style="sidearm", max_station_speed=3.0)
        self.assertEqual(capped.swing_speed, 3.0)
        self.assertEqual(capped.release_gripper_speed, 3.0)

    def test_arguments_validation(self) -> None:
        defaults = ThrowHeldObjectArguments()
        self.assertEqual(defaults.heading_deg, 0.0)
        self.assertEqual(defaults.distance_cm, 48.0)
        self.assertEqual(defaults.style, "sidearm")
        self.assertEqual(defaults.release_offset_ms, 0.0)

        with self.assertRaises(ValidationError):
            ThrowHeldObjectArguments.model_validate({"unknown_field": 1})
        with self.assertRaises(ValidationError):
            ThrowHeldObjectArguments.model_validate({"heading_deg": 60.0})
        with self.assertRaises(ValidationError):
            ThrowHeldObjectArguments.model_validate({"distance_cm": 150.0})
        with self.assertRaises(ValidationError):
            ThrowHeldObjectArguments.model_validate({"style": "underhand"})


class ExecuteThrowTests(unittest.IsolatedAsyncioTestCase):
    async def test_preflight_refuses_empty_or_wide_open_gripper(self) -> None:
        for opening in (0.005, 0.96):
            arm_state = _FakeArmState(gripper_opening=opening)
            leased_arm = _FakeLeasedArm(arm_state)
            profile = plan_throw(style="sidearm")

            result = await execute_throw(
                _FakeStation(arm_state),  # type: ignore[arg-type]
                _FakeLease(leased_arm),  # type: ignore[arg-type]
                "so101",
                profile,
                require_held_object=True,
                hold_before_swing_s=0.0,
            )
            self.assertFalse(result["ok"])
            self.assertEqual(result["stage"], "preflight")
            self.assertEqual(result["outcome"], "no_object_detected")
            self.assertEqual(leased_arm.moves, [])
            self.assertEqual(leased_arm.gripper_calls, [])

    async def test_sidearm_throw_executes_prep_windup_swing_release_and_look(self) -> None:
        arm_state = _FakeArmState(
            gripper_opening=0.22,
            measured_joints=(0.0, -0.4, 0.3, 0.8, CAMERA_TOP_ROLL),
        )
        leased_arm = _FakeLeasedArm(arm_state, swing_delay_s=0.06)
        profile = plan_throw(style="sidearm", release_offset_ms=-80.0)
        # Speed up release delay for fast deterministic unit testing.
        fast_profile = type(profile)(**{**profile.__dict__, "release_delay_s": 0.02})

        result = await execute_throw(
            _FakeStation(arm_state),  # type: ignore[arg-type]
            _FakeLease(leased_arm),  # type: ignore[arg-type]
            "so101",
            fast_profile,
            require_held_object=True,
            hold_before_swing_s=0.0,
            return_to_look_pose=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["outcome"], "completed")
        self.assertEqual(result["release_outcome"], "completed")
        self.assertTrue(result["returned_to_look_pose"])
        # Expected moves: prep unwind -> windup -> follow_through -> look_forward
        self.assertEqual(len(leased_arm.moves), 4)
        self.assertEqual(leased_arm.moves[1]["joints"], list(fast_profile.windup))
        self.assertEqual(
            leased_arm.moves[2]["joints"], list(fast_profile.follow_through)
        )
        self.assertEqual(leased_arm.moves[3]["joints"], list(LOOK_FORWARD_JOINTS))
        self.assertEqual(len(leased_arm.gripper_calls), 1)
        self.assertEqual(leased_arm.gripper_calls[0]["opening"], 1.0)
        self.assertEqual(result["final_gripper_opening"], 1.0)

    async def test_failed_swing_cancels_pending_gripper_release(self) -> None:
        arm_state = _FakeArmState(
            gripper_opening=0.22,
            measured_joints=(0.0, -0.4, 0.25, 0.4, SIDEARM_ROLL),
        )
        leased_arm = _FakeLeasedArm(
            arm_state, swing_outcome="faulted", swing_delay_s=0.01
        )
        profile = plan_throw(style="sidearm")
        slow_release = type(profile)(**{**profile.__dict__, "release_delay_s": 0.50})

        result = await execute_throw(
            _FakeStation(arm_state),  # type: ignore[arg-type]
            _FakeLease(leased_arm),  # type: ignore[arg-type]
            "so101",
            slow_release,
            require_held_object=True,
            hold_before_swing_s=0.0,
            return_to_look_pose=True,
        )
        self.assertFalse(result["ok"])
        self.assertEqual(result["outcome"], "faulted")
        self.assertEqual(result["release_outcome"], "cancelled")
        self.assertFalse(result["returned_to_look_pose"])
        self.assertEqual(leased_arm.gripper_calls, [])


class AstraToolWiringTests(unittest.IsolatedAsyncioTestCase):
    def _make_stub_robot_tools(
        self, arm_state: _FakeArmState, leased_arm: _FakeLeasedArm
    ) -> _AstraRobotTools:
        robot = object.__new__(_AstraRobotTools)
        robot.station = _FakeStation(arm_state)  # type: ignore[assignment]
        robot.lease = _FakeLease(leased_arm)  # type: ignore[assignment]
        robot.arm = "so101"
        robot.descriptions = {}
        robot._catalog = ()  # type: ignore[assignment]
        return robot

    def test_tool_spec_and_observation_refresh_rules(self) -> None:
        arm_state = _FakeArmState()
        robot = self._make_stub_robot_tools(arm_state, _FakeLeasedArm(arm_state))

        tool_names = [spec.name for spec in robot.tools]
        self.assertIn(THROW_HELD_OBJECT_TOOL, tool_names)

        openai_tools = OpenAIRobotTools(robot).tools
        openai_names = [tool["name"] for tool in openai_tools]
        self.assertIn(THROW_HELD_OBJECT_TOOL, openai_names)

        throw_call = RobotToolCall(
            call_id="c1",
            name=THROW_HELD_OBJECT_TOOL,
            arguments={"heading_deg": 0.0, "distance_cm": 48.0},
        )
        self.assertTrue(_needs_live_observation(throw_call))

        from hebbian_rua import RobotToolResult

        next_rev = _next_observation_revisions(
            {"so101": 5},
            [RobotToolResult(throw_call, '{"ok": true}', is_error=False, data={"ok": True})],
        )
        self.assertIsNone(next_rev)

    async def test_rejects_batching_with_other_robot_tools(self) -> None:
        arm_state = _FakeArmState()
        leased_arm = _FakeLeasedArm(arm_state)
        robot = self._make_stub_robot_tools(arm_state, leased_arm)

        results = await robot.execute(
            [
                RobotToolCall(call_id="c1", name=THROW_HELD_OBJECT_TOOL, arguments={}),
                RobotToolCall(call_id="c2", name="observe", arguments={}),
            ]
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r.is_error for r in results))
        self.assertEqual(leased_arm.moves, [])

    async def test_allows_update_plan_with_throw_and_emits_events(self) -> None:
        arm_state = _FakeArmState(
            gripper_opening=0.25,
            measured_joints=(0.0, -0.4, 0.25, 0.4, SIDEARM_ROLL),
        )
        leased_arm = _FakeLeasedArm(arm_state, swing_delay_s=0.01)
        robot = self._make_stub_robot_tools(arm_state, leased_arm)

        events: list[tuple[str, str]] = []
        robot.on_tool_event = lambda status, name, _detail: events.append((status, name))

        async def _fast_execute_throw(
            station: _FakeStation,
            lease: _FakeLease,
            arm_name: str,
            profile: ThrowProfile,
            *,
            return_to_look_pose: bool = True,
            require_held_object: bool = False,
        ) -> dict[str, Any]:
            fast_profile = type(profile)(**{**profile.__dict__, "release_delay_s": 0.005})
            return await execute_throw(
                station,  # type: ignore[arg-type]
                lease,  # type: ignore[arg-type]
                arm_name,
                fast_profile,
                hold_before_swing_s=0.0,
                return_to_look_pose=return_to_look_pose,
                require_held_object=require_held_object,
            )

        with patch("voice_assistant.astra_runner.execute_throw", side_effect=_fast_execute_throw):
            results = await robot.execute(
                [
                    RobotToolCall(
                        call_id="c1",
                        name=UPDATE_PLAN_TOOL,
                        arguments={
                            "steps": [{"text": "Throw object forward", "status": "active"}]
                        },
                    ),
                    RobotToolCall(
                        call_id="c2",
                        name=THROW_HELD_OBJECT_TOOL,
                        arguments={"heading_deg": 5.0, "distance_cm": 48.0},
                    ),
                ]
            )

        self.assertEqual(len(results), 2)
        self.assertFalse(results[0].is_error)
        self.assertFalse(results[1].is_error)
        payload = json.loads(results[1].text)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["profile"]["heading_deg"], 5.0)
        self.assertIn(("started", THROW_HELD_OBJECT_TOOL), events)
        self.assertIn(("completed", THROW_HELD_OBJECT_TOOL), events)


if __name__ == "__main__":
    unittest.main()
