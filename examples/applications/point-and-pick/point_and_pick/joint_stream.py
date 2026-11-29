"""Drive the arm with a live stream of joint goals.

The station ends a stream that receives no goal for 0.5 s, so a background task
resends the newest goal every 0.1 s even when nothing changed. Leaving the
`async with` block always stops the arm, whatever happened inside it.

The SDK does not publish joint limits, and an arm may rest slightly outside
them (the station allows that, but refuses goals there). When a goal is refused
as out of range, the limits in the refusal are remembered and every goal from
then on is clamped just inside them.
"""

import asyncio
import re
import uuid
from collections.abc import Sequence
from typing import Any

from numpy.typing import NDArray

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import StationStreamJointsCommand
from hebbian_rua.client.station_client import Lease

KEEPALIVE_SECONDS = 0.1
LIMIT_MARGIN_RAD = 0.01
"""How far inside a learned limit goals are kept (about 0.6 degrees)."""
MAX_LIMIT_RETRIES = 5
_OUT_OF_RANGE = re.compile(
    r"Joint (\d+) target \S+ rad is outside \[(\S+), (\S+)\] rad"
)


class StreamEnded(Exception):
    """The station ended or refused the stream; `str(error)` says why."""


class JointStream:
    def __init__(
        self,
        station: StationClient,
        lease: Lease,
        arm: str,
        start_joints: Sequence[float] | NDArray[Any],
        max_joint_speed_rad_s: float,
    ) -> None:
        self._station = station
        self._lease = lease
        self._arm = arm
        self._goal = list(start_joints)
        self._speed = max_joint_speed_rad_s
        self._operation = uuid.uuid4()
        self._sequence = 0
        self._keepalive: asyncio.Task | None = None
        self._limits: dict[int, tuple[float, float]] = {}
        self.ended: str | None = None
        """Why the station ended the stream, once it has."""

    @property
    def goal(self) -> list[float]:
        """The goal in force, after clamping to known limits."""
        return list(self._goal)

    async def __aenter__(self) -> "JointStream":
        for _ in range(MAX_LIMIT_RETRIES):
            command = StationStreamJointsCommand(
                joints=self._goal, max_joint_speed=self._speed
            )
            answer = await self._lease.send(
                self._arm, command, operation_id=self._operation
            )
            if answer.status != "refused":
                self._keepalive = asyncio.create_task(self._resend_newest_goal())
                return self
            if not self._learn_limit(answer.detail):
                raise StreamEnded(f"Stream refused: {answer.reason}: {answer.detail}")
            self._operation = uuid.uuid4()
        raise StreamEnded("Stream refused: start pose stays outside the joint limits")

    async def __aexit__(self, *_exc: object) -> None:
        if self._keepalive is not None:
            self._keepalive.cancel()
            await asyncio.gather(self._keepalive, return_exceptions=True)
        # ROBOT-SAFETY: always end with an explicit stop and hold.
        await self._station.arm(self._arm).stop()

    def set_goal(self, joints: Sequence[float] | NDArray[Any]) -> None:
        if self.ended is not None:
            raise StreamEnded(self.ended)
        self._goal = self._clamped(joints)

    def _clamped(self, joints: Sequence[float] | NDArray[Any]) -> list[float]:
        result = list(joints)
        for joint, (lower, upper) in self._limits.items():
            result[joint] = min(
                max(result[joint], lower + LIMIT_MARGIN_RAD), upper - LIMIT_MARGIN_RAD
            )
        return result

    def _learn_limit(self, detail: str) -> bool:
        match = _OUT_OF_RANGE.search(detail)
        if match is None:
            return False
        joint = int(match.group(1))
        self._limits[joint] = (float(match.group(2)), float(match.group(3)))
        self._goal = self._clamped(self._goal)
        return True

    async def _resend_newest_goal(self) -> None:
        while True:
            self._sequence += 1
            answer = await self._lease.update_stream_goal(
                self._operation, self._sequence, self._goal
            )
            if answer.status == "refused":
                if self._learn_limit(answer.detail):
                    continue  # retry at once with the clamped goal
                self.ended = f"{answer.reason}: {answer.detail}"
                return
            await asyncio.sleep(KEEPALIVE_SECONDS)
