"""Fallback: when a skill fails, let the agent model drive the arm through the
SDK's own model tools, following Hebbian's harness (docs/write-your-own-loop.md,
examples/python/agent_quickstart.py `run_gemini`).

The loop is the harness's: `RobotTools` (the SDK's default tools:
action_sequence, preview_pose, observe, stop) wrapped by
`GeminiInteractionRobotTools`; each turn observes when the arm changed
(waiting for recovery), sends the observation to the model, executes its tool
calls against the observed revisions, and stops on `finish`, a halt or an
uncertain outcome, no tool calls, or MAX_TURNS.

Kept from the project's rules:
  - R3: every action_sequence step and preview is capped at the contact speed
    (0.5 rad/s, about 28.6 deg/s) before it reaches the station.
  - R2: a halt (trip, fault) or an interrupted call ends the fallback at once;
    nothing is retried blind.
  - Joint-space steps are filtered out (Cartesian poses and the gripper only),
    as in the harness example.
It runs once per failed request, never in a loop of fallbacks.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import count
from typing import TypedDict, cast

from hebbian_rua import (
    RobotToolCall,
    RobotToolResult,
    RobotTools,
    RobotToolSpec,
    StationClient,
    filter_sequence_actions,
)
from hebbian_rua.client.llm.robot_tools import CallWrapper
from hebbian_rua.client.station_client import Lease

DEFAULT_FALLBACK_MODEL = "gemini-4-carbon"
MAX_TURNS = 12
SPEED_KEY = "max_joint_speed_degrees_per_second"
MAX_SPEED_DEG_S = 28.6
"""R3: contact moves at most 0.5 rad/s."""

INSTRUCTIONS = """\
A higher-level skill failed while carrying out the task below. Finish it, or
make the arm safe, with the robot tools. You operate an SO-101 arm in a
supervised workspace. Pose targets are in the station world frame, metres:
+X forward from the base, +Y to the robot's left, +Z up; the table is Z = 0.
Preview a pose before moving to it. Move in small steps near objects; speeds
are capped at about 28 deg/s. The gripper opening runs 0 (closed) to 1 (open);
stopping short can mean contact, not a grasp. Check each outcome (completed,
limited, stopped short) before the next action. Never move the tool toward a
person unless the task is to hand something over. If the task can't be done
safely, leave the arm still and call finish with the reason. Call finish alone
when done, with one sentence on the outcome.
"""


class FinishArguments(TypedDict):
    reason: str


class FallbackRobotTools(RobotTools):
    """The SDK's default tools plus `finish`, with speeds capped (R3)."""

    finish_reason: str | None = None

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [
            *super().tools,
            RobotToolSpec(
                name="finish",
                description="End the run and report the outcome. Call alone.",
                parameters_schema={
                    "type": "object",
                    "properties": {"reason": {"type": "string"}},
                    "required": ["reason"],
                    "additionalProperties": False,
                },
            ),
        ]

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        finish = [call for call in calls if call.name == "finish"]
        if finish:
            arguments = (
                finish[0].arguments if isinstance(finish[0].arguments, dict) else {}
            )
            self.finish_reason = str(arguments.get("reason", "finished"))
            return [
                RobotToolResult(call, "ok", is_error=False, data="ok") for call in calls
            ]
        capped = [
            replace(call, arguments=cap_speeds(call.name, call.arguments))
            for call in calls
        ]
        return await super().execute(
            capped,
            wrap,
            expected_revision=expected_revision,
            expected_revisions=expected_revisions,
        )


def cap_speeds(name: str, arguments: object) -> object:
    """Every action_sequence step and preview at most MAX_SPEED_DEG_S (R3),
    set where the model left it out (the default could be the profile's
    2.5 rad/s ceiling)."""
    if not isinstance(arguments, dict):
        return arguments
    out = dict(arguments)
    if name == "action_sequence" and isinstance(out.get("steps"), list):
        steps = []
        for step in out["steps"]:
            if isinstance(step, dict):
                step = dict(step)
                step[SPEED_KEY] = min(
                    float(step.get(SPEED_KEY) or MAX_SPEED_DEG_S), MAX_SPEED_DEG_S
                )
                goal = step.get("goal")
                if isinstance(goal, dict) and SPEED_KEY in goal:
                    goal = dict(goal)
                    goal[SPEED_KEY] = min(
                        float(goal[SPEED_KEY] or MAX_SPEED_DEG_S), MAX_SPEED_DEG_S
                    )
                    step["goal"] = goal
            steps.append(step)
        out["steps"] = steps
    elif name == "preview_pose":
        out[SPEED_KEY] = min(
            float(out.get(SPEED_KEY) or MAX_SPEED_DEG_S), MAX_SPEED_DEG_S
        )
    return out


def must_stop(results: Sequence[RobotToolResult]) -> bool:
    """R2: stop on a halt or an interruption (the harness's stop rule, minus its
    recoverable-refusal case: a fallback doesn't wait out interlocks)."""
    return any(result.halt or result.interrupted for result in results)


async def run_sdk_fallback(
    station: StationClient,
    lease: Lease,
    arm: str,
    cameras: list[str],
    task: str,
    failure: str,
    *,
    model: str = DEFAULT_FALLBACK_MODEL,
    log: Callable[[str], None] = print,
    max_turns: int = MAX_TURNS,
) -> tuple[str, bool]:
    """Run the harness loop once for `task` after `failure`.

    Returns (summary for the operator, halted). `halted` means a trip, fault or
    interruption ended it: the arm needs inspection (R2)."""
    from google import genai
    from google.genai.interactions import Interaction, ModelParam, StepParam

    from hebbian_rua.client.llm.gemini import GeminiInteractionRobotTools

    class Continuation(TypedDict, total=False):
        previous_interaction_id: str

    robot = FallbackRobotTools(station, lease, arm, cameras).map_tools(
        filter_sequence_actions(lambda action: action != "joints")
    )
    robot = cast(FallbackRobotTools, robot)
    adapter = GeminiInteractionRobotTools(robot)
    instructions = INSTRUCTIONS + "\nRobot context: " + str(await robot.context())
    prompt = f"Task: {task}\nThe skill failed: {failure}"
    pending: list[StepParam] = [
        {"type": "user_input", "content": [{"type": "text", "text": prompt}]}
    ]
    continuation: Continuation = {}
    log(f"Fallback: direct SDK control with {model} (up to {max_turns} turns)")
    async with genai.Client().aio as client:
        revisions: Mapping[str, int] | None = None
        for turn_number in count(1):
            if turn_number > max_turns:
                return (
                    f"Fallback stopped after {max_turns} turns without finishing.",
                    False,
                )
            if revisions is None:
                observation = await adapter.observe(wait_for_recovery=True)
                pending.append(observation.message)
                revisions = observation.revisions
            response = await client.interactions.create(
                model=cast(ModelParam, model),
                stream=False,
                system_instruction=instructions,
                tools=adapter.tools,
                store=True,
                input=pending,
                **continuation,
            )
            if not isinstance(response, Interaction) or not response.id:
                return (
                    "Fallback: the model's reply was not a stored interaction.",
                    False,
                )
            turn = await adapter.execute(response, expected_revisions=revisions)
            continuation = {"previous_interaction_id": response.id}
            pending = list(turn.messages)
            for result in turn.results:
                state = "error" if result.is_error else "ok"
                log(f"Fallback: {result.call.name} -> {state}: {result.text[:160]}")
            if robot.finish_reason is not None:
                return f"Fallback finished: {robot.finish_reason}", False
            if must_stop(turn.results):
                return (
                    "Fallback stopped: a move tripped or was interrupted; inspect the arm.",
                    True,
                )
            if not turn.results:
                return (
                    f"Fallback ended: {response.output_text or 'no further action'}",
                    False,
                )
            # A motion batch changes the arm: observe again before the next turn.
            if any(
                r.call.name not in {"preview_pose", "observe"} for r in turn.results
            ):
                revisions = None
    return "Fallback ended.", False
