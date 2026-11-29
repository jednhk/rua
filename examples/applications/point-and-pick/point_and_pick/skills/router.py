"""One tool list for the agent: Point and Pick skills plus selected RUA robot tools.

`RobotTools.execute` only runs RUA's own tools (it sends every call to the
station by name), so mixing in skills needs a router. `SkillRouter` offers the
same three members RUA's provider adapters use (`tools`, `observe`,
`execute`), so it can be passed straight to `OpenAIRobotTools` (or the
Anthropic and Gemini adapters) in place of a `RobotTools`.

Calls run one after another, in the order the model gave them, and the first
call that halts (a trip, fault or interruption) stops the rest: they are
returned as skipped. By default only RUA's read-only tools and `stop` are
offered, so every motion goes through a skill and its dry-run check.
"""

import asyncio
from collections.abc import Callable, Collection, Mapping, Sequence

from hebbian_rua import RobotToolCall, RobotToolResult, RobotTools, RobotToolSpec
from hebbian_rua.client.llm.types import RobotObservation
from point_and_pick.skills.base import Skill, SkillResult

DEFAULT_ROBOT_TOOLS = frozenset(
    {
        "action_sequence",
        "preview_pose",
        "move_arms",
        "set_arm_gripper",
        "observe",
        "stop",
    }
)
"""Direct Hebbian SDK tools offered alongside the Point and Pick skills."""

MOVING_ROBOT_TOOLS = frozenset(
    {"action_sequence", "move_arms", "set_arm_gripper", "rehome"}
)


class SkillRouter:
    def __init__(
        self,
        skills: Sequence[Skill],
        robot: RobotTools | None = None,
        robot_tools: Collection[str] = DEFAULT_ROBOT_TOOLS,
        log: Callable[[str], None] | None = None,
        *,
        motion: asyncio.Lock | None = None,
    ) -> None:
        self._skills = {skill.name: skill for skill in skills}
        self.robot = robot
        self._robot_tools = set(robot_tools) if robot is not None else set()
        clash = self._skills.keys() & self._robot_tools
        if clash:
            raise ValueError(f"Skill names clash with robot tools: {sorted(clash)}")
        self._motion = motion if motion is not None else asyncio.Lock()
        self._log = log

    def without(self, *excluded_skills: str) -> "SkillRouter":
        """Return a view of this router excluding named skills, sharing its motion lock."""
        excluded = set(excluded_skills)
        return SkillRouter(
            [skill for name, skill in self._skills.items() if name not in excluded],
            robot=self.robot,
            robot_tools=self._robot_tools,
            log=self._log,
            motion=self._motion,
        )

    def moves_arm_call(self, name: str) -> bool:
        if name in MOVING_ROBOT_TOOLS:
            return True
        skill = self._skills.get(name)
        return bool(skill is not None and skill.moves_arm)

    def motion_lock(self) -> asyncio.Lock:
        """The lock moving skills hold, for code that moves the arm between
        agent requests."""
        return self._motion

    @property
    def tools(self) -> list[RobotToolSpec]:
        robot = (
            [t for t in self.robot.tools if t.name in self._robot_tools]
            if self.robot is not None
            else []
        )
        return robot + [skill.spec for skill in self._skills.values()]

    async def observe(self) -> RobotObservation:
        if self.robot is None:
            return RobotObservation(text="No robot connected.", data=None)
        for attempt in range(5):
            try:
                return await self.robot.observe()
            except Exception as error:
                if attempt < 4 and "Camera forwarding is busy" in str(error):
                    await asyncio.sleep(0.04 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("unreachable")

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: object = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        """Run the calls in order; after a halt, skip the rest."""
        results: list[RobotToolResult] = []
        halted = False
        for call in calls:
            if halted and call.name != "stop":
                results.append(
                    _result(call, SkillResult.error("skipped: an earlier call failed"))
                )
                continue
            if self._log is not None:
                self._log(f"agent -> {call.name}({call.arguments})")
            if call.name in self._skills:
                result = _result(call, await self._run_skill(call))
            elif call.name in self._robot_tools and self.robot is not None:
                result = await self._run_robot_tool(
                    call,
                    expected_revision=expected_revision,
                    expected_revisions=expected_revisions,
                )
            else:
                result = _result(
                    call,
                    SkillResult.error(
                        f"unknown tool {call.name!r}",
                        available=[t.name for t in self.tools],
                    ),
                )
            halted = halted or result.halt or result.interrupted or result.is_error
            results.append(result)
        return results

    async def _run_robot_tool(
        self,
        call: RobotToolCall,
        *,
        expected_revision: int | None,
        expected_revisions: Mapping[str, int] | None,
    ) -> RobotToolResult:
        assert self.robot is not None
        if call.name in MOVING_ROBOT_TOOLS:
            async with self._motion:
                if not expected_revisions and expected_revision is None:
                    obs = await self.observe()
                    expected_revisions = obs.revisions
                (result,) = await self.robot.execute(
                    [call],
                    expected_revision=expected_revision,
                    expected_revisions=expected_revisions,
                )
                return result
        (result,) = await self.robot.execute(
            [call],
            expected_revision=expected_revision,
            expected_revisions=expected_revisions,
        )
        return result

    async def _run_skill(self, call: RobotToolCall) -> SkillResult:
        skill = self._skills[call.name]
        try:
            if skill.moves_arm:
                async with self._motion:
                    return await skill.call(call.arguments)
            return await skill.call(call.arguments)
        except Exception as error:  # report, don't crash the agent loop
            # Uncertain whether a motion skill moved the arm: stop and inspect.
            return SkillResult(
                {"error": f"{type(error).__name__}: {error}"},
                is_error=True,
                halt=skill.moves_arm,
            )


def _result(call: RobotToolCall, result: SkillResult) -> RobotToolResult:
    return RobotToolResult(
        call=call,
        text=result.text,
        is_error=result.is_error,
        halt=result.halt,
        interrupted=result.interrupted,
        data=result.data,
        cameras=result.cameras,
    )
