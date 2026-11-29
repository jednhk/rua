"""Astra (OpenAI) arm-control runner using RUA RobotTools."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal
from uuid import uuid4

from openai import AsyncOpenAI
from openai.types.responses import ResponseInputItemParam
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from hebbian_rua import (
    RobotToolCall,
    RobotToolResult,
    RobotTools,
    RobotToolSpec,
    filter_sequence_actions,
)
from hebbian_rua.client.contract.station_api import (
    ActionSequenceRecord,
    ActionSequenceStopped,
    ArmMode,
    CommandOutcomeUnknown,
    CommandRefused,
    ExecutionAuthorityLost,
    RejectionReason,
    RuntimeFailure,
    UncertainAdmission,
)
from hebbian_rua.client.llm.openai import OpenAIRobotTools
from hebbian_rua.client.llm.robot_tools import CallWrapper, CapturedObservation
from hebbian_rua.client.station_types import LeaseLost

from .arms import ArmRegistry
from .config import AssistantConfig, HarnessKind
from .events import EventHub
from .point_and_pick_runner import (
    run_point_and_pick_task,
    stop_remote_point_and_pick,
)
from .throw_skill import (
    THROW_HELD_OBJECT_TOOL,
    ThrowHeldObjectArguments,
    execute_throw,
    plan_throw,
)

UPDATE_PLAN_TOOL = "update_plan"
UPDATE_NOTES_TOOL = "update_notes"
MEMORY_TOOLS = frozenset({UPDATE_PLAN_TOOL, UPDATE_NOTES_TOOL})


class FinishArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    status: Literal["pending", "active", "done", "failed"]


class UpdatePlanArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[PlanStep]
    note: str | None = None

    @model_validator(mode="after")
    def limit_active_steps(self) -> UpdatePlanArguments:
        if sum(step.status == "active" for step in self.steps) > 1:
            raise ValueError("A plan may have at most one active step")
        return self


class UpdateNotesArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    notes: list[str]


def _recoverable_refusal(data: object) -> bool:
    if not isinstance(data, dict) or data.get("status") != "refused":
        return False
    try:
        refusal = CommandRefused.model_validate(data)
    except ValidationError:
        return False
    return refusal.reason in {
        RejectionReason.stale_revision,
        RejectionReason.interlocked,
    }


def _sequence_outcome_requires_stop(result: RobotToolResult) -> bool:
    if (
        result.call.name != "action_sequence"
        or not result.is_error
        or not isinstance(result.data, dict)
        or result.data.get("status") == "refused"
    ):
        return False
    try:
        sequence = ActionSequenceRecord.model_validate(result.data)
    except ValidationError:
        return True
    return (
        isinstance(sequence.phase, ActionSequenceStopped)
        and isinstance(
            sequence.phase.failure,
            (UncertainAdmission, RuntimeFailure, ExecutionAuthorityLost),
        )
    ) or any(
        isinstance(arm.record.phase, CommandOutcomeUnknown)
        for step in sequence.steps
        for arm in step
    )


def _must_stop_after_tools(results: Sequence[RobotToolResult]) -> bool:
    return any(
        result.halt
        or (result.interrupted and not _recoverable_refusal(result.data))
        or _sequence_outcome_requires_stop(result)
        for result in results
    )


def _needs_live_observation(call: RobotToolCall) -> bool:
    if call.name in MEMORY_TOOLS or call.name == "preview_pose":
        return False
    return not (
        call.name == "observe"
        and isinstance(call.arguments, dict)
        and call.arguments.get("source") == "last_sequence"
    )


def _next_observation_revisions(
    previous: Mapping[str, int], results: Sequence[RobotToolResult]
) -> Mapping[str, int] | None:
    if any(_recoverable_refusal(result.data) for result in results):
        return None
    live_results = [r for r in results if _needs_live_observation(r.call)]
    if not live_results:
        return previous
    if len(live_results) == 1 and live_results[0].call.name == "observe":
        return live_results[0].observed_revisions
    return None


class _AstraRobotTools(RobotTools):
    """RUA RobotTools extended with plan/notes/finish tools and live UI callbacks."""

    finish_reason: str | None = None
    plan: UpdatePlanArguments | None = None
    notes: tuple[str, ...] = ()
    on_tool_event: Callable[[str, str, dict[str, Any]], None] | None = None

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [
            *super().tools,
            RobotToolSpec(
                name=UPDATE_PLAN_TOOL,
                description=(
                    "Replace the current task plan. Each step has text and status "
                    "(pending, active, done, failed). The plan appears in observations."
                ),
                parameters_schema=UpdatePlanArguments.model_json_schema(),
            ),
            RobotToolSpec(
                name=UPDATE_NOTES_TOOL,
                description=(
                    "Replace this run's notes. Pass the complete list to keep. "
                    "The notes appear with the plan in observations."
                ),
                parameters_schema=UpdateNotesArguments.model_json_schema(),
            ),
            RobotToolSpec(
                name=THROW_HELD_OBJECT_TOOL,
                description=(
                    "Throw the currently grasped object using a calibrated dynamic "
                    "throwing motion with timed mid-swing gripper release, then look "
                    "forward to inspect where it landed. Securely grasp the object "
                    "first. Do not batch with other robot motion or observe tools."
                ),
                parameters_schema=ThrowHeldObjectArguments.model_json_schema(),
            ),
            RobotToolSpec(
                name="finish",
                description="End the run and report the task outcome. Call alone.",
                parameters_schema=FinishArguments.model_json_schema(),
            ),
        ]

    def memory_lines(self) -> list[str]:
        lines: list[str] = []
        if self.plan is not None:
            lines.append("Current plan:")
            lines.extend(
                f"{index}. [{step.status}] {' '.join(step.text.splitlines())}"
                for index, step in enumerate(self.plan.steps, start=1)
            )
        if self.notes:
            lines.append("Notes:")
            lines.extend(f"- {' '.join(note.splitlines())}" for note in self.notes)
        return lines

    async def capture(
        self,
        note: str = "",
        extra_lines: Sequence[str] = (),
        *,
        wait_milliseconds: int | None = None,
    ) -> CapturedObservation:
        return await super().capture(
            note,
            (*self.memory_lines(), *extra_lines),
            wait_milliseconds=wait_milliseconds,
        )

    async def observation_is_stale(self, revisions: Mapping[str, int]) -> bool:
        if self.station.lease_lost.is_set():
            raise LeaseLost
        arm = await self.station.arm(self.arm).state()
        return arm.revision != revisions.get(self.arm) or arm.mode in {
            ArmMode.disconnected,
            ArmMode.reconnected,
            ArmMode.faulted,
            ArmMode.disabled,
        }

    async def _apply_memory_update(self, call: RobotToolCall) -> RobotToolResult:
        try:
            if call.name == UPDATE_PLAN_TOOL:
                self.plan = UpdatePlanArguments.model_validate(call.arguments)
            else:
                self.notes = tuple(
                    UpdateNotesArguments.model_validate(call.arguments).notes
                )
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))
        return RobotToolResult(call, "ok", is_error=False, data="ok")

    async def _execute_throw(self, call: RobotToolCall) -> RobotToolResult:
        try:
            arguments = ThrowHeldObjectArguments.model_validate(call.arguments)
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))

        station_state = await self.station.state()
        profile = plan_throw(
            heading_deg=arguments.heading_deg,
            distance_cm=arguments.distance_cm,
            style=arguments.style,
            release_offset_ms=arguments.release_offset_ms,
            max_station_speed=station_state.max_joint_speed,
        )
        result = await execute_throw(
            self.station,
            self.lease,
            self.arm,
            profile,
            return_to_look_pose=True,
            require_held_object=True,
        )
        return RobotToolResult(
            call,
            json.dumps(result),
            is_error=not result["ok"],
            data=result,
        )

    async def _emit_wrapper(
        self, call: RobotToolCall, execute: Callable[[], Awaitable[RobotToolResult]]
    ) -> RobotToolResult:
        if self.on_tool_event is not None:
            self.on_tool_event(
                "started",
                call.name,
                {"arguments": call.arguments if isinstance(call.arguments, dict) else {}},
            )
        result = await execute()
        if self.on_tool_event is not None:
            self.on_tool_event(
                "error" if result.is_error else "completed",
                call.name,
                {
                    "text": (result.text or "")[:400],
                    "is_error": result.is_error,
                    "plan": (
                        [s.model_dump() for s in self.plan.steps]
                        if self.plan is not None
                        else None
                    ),
                },
            )
        return result

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        if (
            calls
            and expected_revisions is not None
            and await self.observation_is_stale(expected_revisions)
        ):
            detail = (
                "The arm changed before this batch ran. "
                "Re-evaluate from the fresh observation."
            )
            return [
                RobotToolResult(
                    call,
                    detail,
                    is_error=True,
                    interrupted=True,
                    data=CommandRefused(
                        reason=RejectionReason.stale_revision,
                        detail=detail,
                    ).model_dump(mode="json"),
                )
                for call in calls
            ]

        if not any(call.name == "finish" for call in calls):
            throw_calls = [
                (index, call)
                for index, call in enumerate(calls)
                if call.name == THROW_HELD_OBJECT_TOOL
            ]
            if throw_calls:
                non_memory = [
                    call for call in calls if call.name not in MEMORY_TOOLS
                ]
                if len(throw_calls) != 1 or len(non_memory) != 1:
                    detail = (
                        "Do not batch throw_held_object with other robot tools; "
                        "call it alone (optionally alongside update_plan/update_notes). "
                        "This batch was not executed."
                    )
                    return [
                        RobotToolResult(call, detail, is_error=True, data=detail)
                        for call in calls
                    ]

            wrap_call = wrap or self._emit_wrapper
            results_by_index: dict[int, RobotToolResult] = {}
            robot_calls: list[tuple[int, RobotToolCall]] = []
            for index, call in enumerate(calls):
                if call.name in MEMORY_TOOLS:
                    results_by_index[index] = await wrap_call(
                        call, partial(self._apply_memory_update, call)
                    )
                elif call.name == THROW_HELD_OBJECT_TOOL:
                    continue
                else:
                    robot_calls.append((index, call))
            if throw_calls:
                throw_index, throw_call = throw_calls[0]
                results_by_index[throw_index] = await wrap_call(
                    throw_call, partial(self._execute_throw, throw_call)
                )
            if robot_calls:
                robot_results = await super().execute(
                    [call for _, call in robot_calls],
                    wrap_call,
                    expected_revision=expected_revision,
                    expected_revisions=expected_revisions,
                )
                memory_lines = self.memory_lines()
                for (index, _), result in zip(robot_calls, robot_results, strict=True):
                    if memory_lines and result.observed_revisions is not None:
                        result = replace(
                            result, text="\n".join((*memory_lines, result.text))
                        )
                    results_by_index[index] = result
            return [results_by_index[index] for index in range(len(calls))]

        try:
            if len(calls) != 1:
                raise ValueError("Call finish alone; this batch was not executed.")
            arguments = FinishArguments.model_validate(calls[0].arguments)
        except ValueError as error:
            return [
                RobotToolResult(call, str(error), is_error=True, data=str(error))
                for call in calls
            ]
        self.finish_reason = arguments.reason
        if self.on_tool_event is not None:
            self.on_tool_event("completed", "finish", {"text": arguments.reason})
        return [
            RobotToolResult(
                calls[0],
                arguments.reason,
                is_error=False,
                data={"finished": True, "reason": arguments.reason},
            )
        ]


@dataclass
class ArmRunState:
    run_id: str
    arm_id: str
    instruction: str
    model: str
    harness: HarnessKind = "raw_rua"
    status: Literal["running", "completed", "stopped", "error"] = "running"
    turn: int = 0
    summary: str = ""
    plan: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    _done_event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _task: asyncio.Task[None] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "arm_id": self.arm_id,
            "instruction": self.instruction,
            "model": self.model,
            "harness": self.harness,
            "status": self.status,
            "turn": self.turn,
            "summary": self.summary,
            "plan": self.plan,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class AstraArmRunner:
    """Runs Astra (OpenAI) + RUA RobotTools loops per arm with live progress events."""

    def __init__(
        self,
        registry: ArmRegistry,
        config: AssistantConfig,
        events: EventHub,
    ) -> None:
        self._registry = registry
        self._config = config
        self._events = events
        self._active_by_arm: dict[str, ArmRunState] = {}
        self._runs: dict[str, ArmRunState] = {}

    def active_runs_by_arm(self) -> dict[str, dict[str, Any]]:
        return {
            arm_id: run.to_dict()
            for arm_id, run in self._active_by_arm.items()
            if run.status == "running"
        }

    def get_run(self, run_id: str) -> ArmRunState | None:
        return self._runs.get(run_id)

    async def start_run(
        self,
        instruction: str,
        *,
        arm_id: str | None = None,
        harness: HarnessKind | None = None,
        cameras: list[str] | None = None,
        model: str | None = None,
    ) -> ArmRunState:
        managed = self._registry.get(arm_id)
        chosen_harness: HarnessKind = harness or managed.config.harness

        if chosen_harness == "raw_rua" and not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set for raw_rua (Astra) arm control.")

        target_arm_id = managed.config.id
        existing = self._active_by_arm.get(target_arm_id)
        if existing is not None and existing.status == "running":
            raise RuntimeError(
                f"Arm '{target_arm_id}' is already running task {existing.run_id}: "
                f"{existing.instruction}"
            )

        run_id = uuid4().hex[:10]
        if chosen_harness == "point_and_pick":
            chosen_model = (
                model
                or managed.config.point_and_pick_model
                or self._config.point_and_pick_model
            ).strip()
        else:
            chosen_model = (model or self._config.astra_model).strip()

        state = ArmRunState(
            run_id=run_id,
            arm_id=target_arm_id,
            instruction=instruction,
            model=chosen_model,
            harness=chosen_harness,
        )
        self._runs[run_id] = state
        self._active_by_arm[target_arm_id] = state

        self._events.publish(
            "astra_update",
            {
                **state.to_dict(),
                "message": (
                    f"Starting {chosen_harness} ({chosen_model}) on {target_arm_id}: "
                    f"{instruction}"
                ),
            },
        )
        state._task = asyncio.create_task(
            self._execute_run(state, cameras),
            name=f"{chosen_harness}-{target_arm_id}-{run_id}",
        )
        return state

    async def wait_for_run(
        self, run_id: str, timeout: float | None = None
    ) -> ArmRunState:
        state = self._runs.get(run_id)
        if state is None:
            raise KeyError(f"Unknown run_id '{run_id}'")
        if timeout is None:
            await state._done_event.wait()
        else:
            await asyncio.wait_for(state._done_event.wait(), timeout=timeout)
        return state

    async def stop_run(self, arm_id: str | None = None) -> list[dict[str, Any]]:
        targets = (
            [self._registry.get(arm_id).config.id]
            if arm_id
            else list(self._registry.arm_ids())
        )
        for tid in targets:
            run = self._active_by_arm.get(tid)
            if run is not None and run.status == "running" and run._task is not None:
                run.status = "stopped"
                run.summary = "Stopped by user request."
                run.finished_at = time.time()
                run._task.cancel()
                run._done_event.set()
                self._events.publish(
                    "astra_update",
                    {**run.to_dict(), "message": f"Stopped active run on {tid}."},
                )
            managed = self._registry.get(tid)
            if managed.config.point_and_pick_url:
                with contextlib.suppress(Exception):
                    await stop_remote_point_and_pick(managed.config.point_and_pick_url)
        return await self._registry.stop_arm(arm_id)

    async def _execute_point_and_pick(self, state: ArmRunState) -> None:
        managed = self._registry.get(state.arm_id)

        def _emit_pnp(message: str, detail: dict[str, Any] | None) -> None:
            payload: dict[str, Any] = {**state.to_dict(), "message": message}
            if detail:
                payload["tool_name"] = detail.get("tool_name")
                payload["tool_detail"] = detail
            self._events.publish("astra_update", payload)

        status_str, summary = await run_point_and_pick_task(
            self._registry,
            managed,
            state,
            self._config,
            _emit_pnp,
        )
        state.status = (
            "stopped"
            if status_str == "stopped"
            else ("error" if status_str == "error" else "completed")
        )
        state.summary = summary

    async def _execute_run(
        self, state: ArmRunState, requested_cameras: list[str] | None
    ) -> None:
        managed = self._registry.get(state.arm_id)
        try:
            if state.harness == "point_and_pick":
                await self._execute_point_and_pick(state)
            else:
                await self._execute_raw_rua(state, requested_cameras)
        except asyncio.CancelledError:
            state.status = "stopped"
            if not state.summary:
                state.summary = "Run cancelled."
            with contextlib.suppress(Exception):
                arm_name = await self._registry.resolve_arm_name(managed)
                await managed.station.arm(arm_name).stop()
        except LeaseLost:
            state.status = "stopped"
            state.summary = "Control lease was lost or handed off."
        except Exception as exc:
            state.status = "error"
            state.summary = f"{state.harness} error: {exc}"
        finally:
            state.finished_at = time.time()
            state._done_event.set()
            self._events.publish(
                "astra_update",
                {
                    **state.to_dict(),
                    "message": f"Run {state.status}: {state.summary}",
                },
            )

    async def _execute_raw_rua(
        self, state: ArmRunState, requested_cameras: list[str] | None
    ) -> None:
        managed = self._registry.get(state.arm_id)
        arm_name = await self._registry.resolve_arm_name(managed)
        cameras = (
            list(requested_cameras)
            if requested_cameras
            else await self._registry.list_cameras(managed)
        )

        arm = managed.station.arm(arm_name)
        current_state = await arm.state()
        if current_state.mode != ArmMode.holding:
            self._events.publish(
                "astra_update",
                {
                    **state.to_dict(),
                    "message": f"Enabling arm '{state.arm_id}' (currently {current_state.mode})...",
                },
            )
            enabled = await arm.enable()
            if not enabled.completed:
                raise RuntimeError(f"Could not enable arm '{state.arm_id}': {enabled}")

        async with managed.station.holding_lease(
            f"voice-assistant: {state.instruction[:80]}",
            required_cameras=cameras,
        ) as lease:
            robot = _AstraRobotTools(
                managed.station,
                lease,
                arm_name,
                cameras,
            ).map_tools(filter_sequence_actions(lambda action: action != "joints"))

            def on_tool_event(
                status: str, tool_name: str, detail: dict[str, Any]
            ) -> None:
                if detail.get("plan") is not None:
                    state.plan = detail["plan"]
                self._events.publish(
                    "astra_update",
                    {
                        **state.to_dict(),
                        "tool_name": tool_name,
                        "tool_status": status,
                        "tool_detail": detail,
                        "message": f"Turn {state.turn} · {tool_name} ({status})",
                    },
                )

            robot.on_tool_event = on_tool_event
            instructions = (
                "Use the robot tools to carry out the task requested by the voice "
                "assistant. You are operating a physical SO-101 arm in a supervised "
                "workspace. Operate using Cartesian targets and gripper actions. "
                "Pose targets are in the station world frame (+X forward, +Y left, "
                "+Z up). Preview risky poses before moving, keep contact speeds "
                "gentle, and verify outcomes from camera observations. When asked "
                "to throw or toss an object, first visually locate and securely "
                "grasp it using normal tools, then call throw_held_object "
                "(ALWAYS use style='sidearm' with distance_cm ~45-55 unless the "
                "user explicitly asks for 'overhand_2j' or 'wrist_flick'; "
                "heading_deg 0 = straight ahead, + left, - right), "
                "and inspect the next camera observation before calling finish. "
                "Use update_plan and update_notes as needed. Call finish alone "
                "with a concise summary of what happened once done or if blocked.\n"
                "Robot context: " + json.dumps(await robot.context())
            )

            robot_tools = OpenAIRobotTools(robot)
            pending_input: list[ResponseInputItemParam] = [
                {"role": "user", "content": state.instruction}
            ]
            previous_response_id: str | None = None
            prompt_cache_key = f"rua-voice-astra-{state.run_id}"
            tools = robot_tools.tools

            async with AsyncOpenAI() as client:
                revisions: Mapping[str, int] | None = None
                for turn_number in range(1, self._config.astra_max_turns + 1):
                    state.turn = turn_number
                    if revisions is None or await robot.observation_is_stale(
                        revisions
                    ):
                        observation = await robot_tools.observe(
                            wait_for_recovery=True
                        )
                        pending_input.append(observation.message)
                        revisions = observation.revisions

                    self._events.publish(
                        "astra_update",
                        {
                            **state.to_dict(),
                            "message": f"Astra thinking (turn {turn_number}/{self._config.astra_max_turns})...",
                        },
                    )
                    response = await client.responses.create(
                        model=state.model,
                        instructions=instructions,
                        tools=tools,
                        input=pending_input,
                        previous_response_id=previous_response_id,
                        store=True,
                        prompt_cache_key=prompt_cache_key,
                    )
                    turn = await robot_tools.execute(
                        response,
                        expected_revisions=revisions,
                        include_model_output=False,
                    )
                    previous_response_id = response.id
                    pending_input = turn.messages

                    if robot.finish_reason is not None:
                        state.status = "completed"
                        state.summary = robot.finish_reason
                        break

                    must_stop = _must_stop_after_tools(turn.results)
                    if must_stop:
                        state.status = "stopped"
                        state.summary = (
                            response.output_text.strip()
                            or "Robot execution stopped after a fault or uncertain outcome."
                        )
                        break

                    if not turn.results:
                        state.status = "completed"
                        state.summary = (
                            response.output_text.strip() or "Task completed."
                        )
                        break

                    revisions = _next_observation_revisions(revisions, turn.results)
                else:
                    state.status = "stopped"
                    state.summary = (
                        f"Reached turn limit ({self._config.astra_max_turns}) "
                        "before finishing."
                    )
