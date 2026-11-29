"""Skills for inspecting and delegating commands to peer Point and Pick robots."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from pydantic import Field

from point_and_pick.skills.base import Skill, SkillInput, SkillResult


class PeerInspectInput(SkillInput):
    peer_name: str | None = Field(
        None,
        description=(
            "Optional peer robot name (e.g. 'arm-a'); omit to inspect all peers "
            "and self. Your own name returns only your own views."
        ),
    )


class PeerCommandInput(SkillInput):
    peer_name: str = Field(
        description="Name of the peer robot that should execute the request (e.g. 'arm-a')."
    )
    request: str = Field(
        description="Clear, self-contained instruction for the peer robot agent."
    )
    wait: bool = Field(
        True,
        description="Wait for the peer to finish and return its reply and post-action wrist view.",
    )


class PeerInspect(Skill[PeerInspectInput]):
    name = "peer_inspect"
    description = (
        "Read-only: refresh live status, workspace context, and current wrist "
        "(and scene, if calibrated) camera images from peer robots and yourself."
    )
    input_model = PeerInspectInput
    moves_arm = False

    def __init__(
        self,
        capture: Callable[
            [str | None], Awaitable[tuple[dict[str, object], dict[str, bytes]]]
        ],
    ) -> None:
        self._capture = capture

    async def run(self, args: PeerInspectInput) -> SkillResult:
        data, cameras = await self._capture(args.peer_name)
        if "error" in data and not cameras:
            return SkillResult.error(str(data["error"]), **data)
        return SkillResult(data, cameras=cameras)


class PeerCommand(Skill[PeerCommandInput]):
    name = "peer_command"
    description = (
        "Delegate a request to a peer robot's agent when the target or action "
        "belongs to that peer rather than this arm. Do not move this arm when "
        "delegating."
    )
    input_model = PeerCommandInput
    moves_arm = False

    def __init__(
        self,
        dispatch: Callable[[str, str, bool], Awaitable[SkillResult]],
    ) -> None:
        self._dispatch = dispatch

    async def run(self, args: PeerCommandInput) -> SkillResult:
        if not args.request.strip():
            return SkillResult.error("Peer request cannot be empty.")
        return await self._dispatch(args.peer_name, args.request.strip(), args.wait)
