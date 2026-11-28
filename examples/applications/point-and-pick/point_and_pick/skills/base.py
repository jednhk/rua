"""A skill: one agent-callable action with a typed input and a structured result.

The agent only names a skill and gives its arguments; the skill does the work
(several moves, camera checks, retries) and reports what happened. Skills are
offered to the model in RUA's own tool format (`RobotToolSpec`), so they sit in
one list with RUA's robot tools (see `router.SkillRouter`).

Each skill declares its input as a pydantic model: the JSON schema the model
sees is generated from it, and the model's arguments are validated against it
before the skill runs. A validation failure is returned to the model as an
error it can correct, never raised.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, ValidationError

from hebbian_rua import RobotToolSpec


class SkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class SkillResult:
    """What a skill reports back to the agent.

    `is_error`: the agent should look at what went wrong (it may retry or try
    something else). `halt`: the arm tripped, faulted or was interrupted; the
    loop stops and a person inspects (never retry blind). `interrupted`: the
    outcome of a motion is uncertain.
    """

    data: dict[str, object]
    is_error: bool = False
    halt: bool = False
    interrupted: bool = False
    cameras: dict[str, bytes] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return json.dumps(self.data, default=str)

    @classmethod
    def error(cls, message: str, **data: object) -> "SkillResult":
        return cls({"error": message, **data}, is_error=True)


class Skill[Input: SkillInput](ABC):
    name: str
    description: str
    input_model: type[Input]
    moves_arm: bool = False
    """Skills that move the arm run one at a time (see SkillRouter)."""

    @property
    def spec(self) -> RobotToolSpec:
        return RobotToolSpec(
            name=self.name,
            description=self.description,
            parameters_schema=self.input_model.model_json_schema(),
        )

    async def call(self, arguments: object) -> SkillResult:
        try:
            args = self.input_model.model_validate(arguments)
        except ValidationError as error:
            return SkillResult.error(
                "invalid arguments", details=error.errors(include_url=False)
            )
        return await self.run(args)

    @abstractmethod
    async def run(self, args: Input) -> SkillResult: ...
