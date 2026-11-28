"""Events the fast local loops send to the agent: `gesture_detected` and others.

The agent never polls for gestures. The camera loop recognises them (MediaPipe,
the steady-line lock, hand steadiness) and publishes an event; the agent thread
takes events one at a time and starts a turn for each. The queue is thread-safe
and small: if the agent falls behind, the oldest events are dropped, because a
gesture from a minute ago is no longer a request.
"""

import contextlib
import json
import queue
import time
from dataclasses import dataclass, field

MAX_PENDING = 4


@dataclass(frozen=True)
class AgentEvent:
    kind: str
    """For example "gesture_detected"."""
    data: dict[str, object]
    images: dict[str, bytes] = field(default_factory=dict)
    """Named JPEGs for the agent to see, such as a hand close-up."""
    time_s: float = field(default_factory=time.time)

    def text(self) -> str:
        return f"Event: {self.kind}\n{json.dumps(self.data, default=str)}"


class EventQueue:
    def __init__(self, max_pending: int = MAX_PENDING) -> None:
        self._queue: queue.Queue[AgentEvent] = queue.Queue(maxsize=max_pending)

    def publish(self, event: AgentEvent) -> None:
        """Add an event, dropping the oldest if the agent has fallen behind."""
        while True:
            try:
                self._queue.put_nowait(event)
                return
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    self._queue.get_nowait()

    def get(self, timeout_s: float) -> AgentEvent | None:
        try:
            return self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None
