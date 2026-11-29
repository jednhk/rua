"""Persistent event hub with SSE fan-out and shared conversation context."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any


class EventHub:
    """Stores recent structured events on disk and fans them out to SSE subscribers."""

    def __init__(
        self,
        max_history: int = 200,
        history_path: Path | None = None,
    ) -> None:
        self._max_history = max_history
        self._history_path = history_path
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._seq = 0
        self.voice_state: dict[str, Any] = {
            "state": "disconnected",
            "room": None,
            "updated_at": time.time(),
        }
        if self._history_path is not None:
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        if self._history_path is None or not self._history_path.is_file():
            return
        loaded: list[dict[str, Any]] = []
        try:
            with self._history_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    with contextlib.suppress(json.JSONDecodeError):
                        item = json.loads(line)
                        if isinstance(item, dict) and "type" in item:
                            loaded.append(item)
        except OSError:
            return
        for item in loaded[-self._max_history :]:
            self._history.append(item)
            seq = item.get("seq")
            if isinstance(seq, int) and seq > self._seq:
                self._seq = seq

    def _append_to_disk(self, event: dict[str, Any]) -> None:
        if self._history_path is None:
            return
        try:
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            with self._history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def clear_history(self) -> None:
        self._history.clear()
        if self._history_path is not None:
            with contextlib.suppress(OSError):
                self._history_path.unlink(missing_ok=True)
        self.publish("history_cleared", {})

    def publish(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        event = {
            "seq": self._seq,
            "type": event_type,
            "ts": time.time(),
            "data": payload,
        }
        if event_type == "voice_state":
            self.voice_state = {**payload, "updated_at": event["ts"]}
        if event_type not in ("arm_state", "voice_state", "history_cleared"):
            self._history.append(event)
            self._append_to_disk(event)

        for queue in list(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(event)
        return event

    def recent_events(self) -> list[dict[str, Any]]:
        return list(self._history)

    def conversation_context_lines(self, max_items: int = 30) -> list[str]:
        """Build a concise chronological log of recent chat turns and arm outcomes."""
        lines: list[str] = []
        seen_runs: set[str] = set()
        for ev in self._history:
            kind = ev.get("type")
            data = ev.get("data") or {}
            if kind == "transcript":
                role = "User" if data.get("role") == "user" else "Assistant"
                text = str(data.get("text") or "").strip()
                if text:
                    lines.append(f"{role}: {text}")
            elif kind == "tool_call" and data.get("status") in ("completed", "error"):
                tool = str(data.get("tool") or "")
                if tool in ("observe_cameras", "command_arm", "stop_arm"):
                    result = str(data.get("result") or "").strip()
                    if len(result) > 280:
                        result = result[:277] + "..."
                    lines.append(f"[Tool {tool} ({data.get('status')})]: {result}")
            elif kind == "astra_update" and data.get("status") in (
                "completed",
                "stopped",
                "error",
            ):
                run_id = str(data.get("run_id") or "")
                summary = str(data.get("summary") or "").strip()
                if summary and run_id not in seen_runs:
                    seen_runs.add(run_id)
                    arm_id = data.get("arm_id") or "arm"
                    instr = str(data.get("instruction") or "")
                    lines.append(
                        f"[Arm {arm_id} run {run_id} {data.get('status')} | task: {instr}]: {summary}"
                    )
        return lines[-max_items:]

    async def subscribe(self) -> AsyncIterator[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._subscribers.add(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            self._subscribers.discard(queue)
