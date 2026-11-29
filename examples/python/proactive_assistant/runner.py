import asyncio
import json
import logging
import signal
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime

from hebbian_rua import StationClient

from .steps import (
    AssemblyManifest,
    AssistantSession,
    WatcherDecision,
    build_watcher_prompt,
)
from .watcher import (
    Provider,
    capture_frames,
    decide_with_vlm,
    default_model_for,
    frames_changed,
)

log = logging.getLogger(__name__)

ITERATION_2_NOT_IMPLEMENTED = (
    "Iteration 2 will wire RobotTools physical pick/handover execution"
)
DEFAULT_STATION_URL = "http://127.0.0.1:8792"
DEFAULT_PORT = 8794
DEFAULT_INTERVAL = 3.0
DEFAULT_MIN_CONFIDENCE = 0.65
DEFAULT_MIN_FRAME_DELTA = 0.03

_MAX_HTTP_BODY_BYTES = 65_536

type CaptureFn = Callable[
    [StationClient, Sequence[str] | None], Awaitable[dict[str, bytes]]
]
type DecideFn = Callable[
    [Provider, str | None, str, str, Mapping[str, bytes]], Awaitable[WatcherDecision]
]

CONTROL_PANEL_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SO-101 Proactive Assistant</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f1419;
      --card: #182028;
      --border: #2a3542;
      --text: #e6edf3;
      --muted: #8b98a5;
      --on: #2ea043;
      --off: #484f58;
      --accent: #388bfd;
      --warn: #d29922;
      --danger: #f85149;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      justify-content: center;
    }
    main {
      width: 100%;
      max-width: 720px;
      display: grid;
      gap: 16px;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }
    h1 { margin: 0; font-size: 1.4rem; }
    .badges { display: flex; gap: 8px; align-items: center; }
    .badge {
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
      border: 1px solid var(--border);
      background: var(--card);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .badge.dry { color: var(--warn); border-color: var(--warn); }
    .badge.phase-watching { color: #56d364; border-color: #2ea043; }
    .badge.phase-holding_for_hand { color: #79c0ff; border-color: var(--accent); }
    .badge.phase-off { color: var(--muted); }
    .toggle-btn {
      width: 100%;
      padding: 20px;
      font-size: 1.35rem;
      font-weight: 700;
      border: none;
      border-radius: 12px;
      cursor: pointer;
      color: #fff;
      transition: transform 0.08s ease, opacity 0.15s ease;
    }
    .toggle-btn:active { transform: scale(0.99); }
    .toggle-btn.is-on { background: var(--on); }
    .toggle-btn.is-off { background: var(--off); }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
    }
    .card h2 {
      margin: 0 0 10px 0;
      font-size: 0.9rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }
    .row {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 6px 0;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .row:last-child { border-bottom: none; }
    .label { color: var(--muted); }
    .value { text-align: right; font-weight: 500; }
    .actions {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }
    .btn {
      padding: 12px 16px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--text);
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }
    .btn:hover { border-color: var(--accent); }
    .btn.danger:hover { border-color: var(--danger); color: #ff7b72; }
    .error-banner {
      display: none;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid var(--danger);
      background: rgba(248, 81, 73, 0.12);
      color: #ff7b72;
      font-size: 0.9rem;
    }
    ul.completed {
      margin: 0;
      padding-left: 18px;
      color: var(--text);
    }
    .muted { color: var(--muted); }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>SO-101 Proactive Assistant</h1>
      <div class="badges">
        <span id="phase-badge" class="badge phase-off">OFF</span>
        <span id="dry-badge" class="badge dry">DRY-RUN</span>
      </div>
    </header>

    <button id="toggle-btn" class="toggle-btn is-off" type="button">
      ASSISTANT OFF — CLICK TO TURN ON
    </button>

    <div id="error-banner" class="error-banner"></div>

    <section class="card">
      <h2>Assembly Progress</h2>
      <div class="row"><span class="label">Manifest</span><span id="manifest-name" class="value">—</span></div>
      <div class="row"><span class="label">Current Step</span><span id="current-step" class="value">—</span></div>
      <div class="row"><span class="label">Next Needed Item</span><span id="needed-item" class="value">—</span></div>
      <div class="row"><span class="label">Held Item</span><span id="held-item" class="value">None</span></div>
      <div class="row"><span class="label">Last Event</span><span id="last-event" class="value">—</span></div>
    </section>

    <section class="card">
      <h2>Last VLM Decision</h2>
      <div class="row"><span class="label">Provider / Model</span><span id="model-info" class="value">—</span></div>
      <div class="row"><span class="label">Action</span><span id="decision-action" class="value">—</span></div>
      <div class="row"><span class="label">Confidence</span><span id="decision-confidence" class="value">—</span></div>
      <div class="row"><span class="label">Hand Outstretched</span><span id="decision-hand" class="value">—</span></div>
      <div class="row"><span class="label">Reason</span><span id="decision-reason" class="value">—</span></div>
      <div class="row"><span class="label">Checked At</span><span id="checked-at" class="value">—</span></div>
    </section>

    <section class="card">
      <h2>Completed Steps</h2>
      <ul id="completed-list" class="completed"><li class="muted">None yet</li></ul>
    </section>

    <div class="actions">
      <button id="skip-btn" class="btn" type="button">Skip Step</button>
      <button id="reset-btn" class="btn danger" type="button">Reset Session</button>
    </div>
  </main>

  <script>
    const els = {
      phaseBadge: document.getElementById("phase-badge"),
      dryBadge: document.getElementById("dry-badge"),
      toggleBtn: document.getElementById("toggle-btn"),
      errorBanner: document.getElementById("error-banner"),
      manifestName: document.getElementById("manifest-name"),
      currentStep: document.getElementById("current-step"),
      neededItem: document.getElementById("needed-item"),
      heldItem: document.getElementById("held-item"),
      lastEvent: document.getElementById("last-event"),
      modelInfo: document.getElementById("model-info"),
      decisionAction: document.getElementById("decision-action"),
      decisionConfidence: document.getElementById("decision-confidence"),
      decisionHand: document.getElementById("decision-hand"),
      decisionReason: document.getElementById("decision-reason"),
      checkedAt: document.getElementById("checked-at"),
      completedList: document.getElementById("completed-list"),
      skipBtn: document.getElementById("skip-btn"),
      resetBtn: document.getElementById("reset-btn"),
    };

    function render(state) {
      els.phaseBadge.textContent = state.phase.replaceAll("_", " ");
      els.phaseBadge.className = "badge phase-" + state.phase;
      els.dryBadge.style.display = state.dry_run ? "inline-block" : "none";

      if (state.enabled) {
        els.toggleBtn.className = "toggle-btn is-on";
        els.toggleBtn.textContent = "ASSISTANT ON — CLICK TO TURN OFF";
      } else {
        els.toggleBtn.className = "toggle-btn is-off";
        els.toggleBtn.textContent = "ASSISTANT OFF — CLICK TO TURN ON";
      }

      if (state.last_error) {
        els.errorBanner.style.display = "block";
        els.errorBanner.textContent = state.last_error;
      } else {
        els.errorBanner.style.display = "none";
      }

      els.manifestName.textContent = state.manifest_name || "—";
      if (state.current_step) {
        const idx = state.current_step_index + 1;
        els.currentStep.textContent = `Step ${idx}/${state.total_steps}: ${state.current_step.title}`;
        els.neededItem.textContent = state.current_step.needed_item;
      } else {
        els.currentStep.textContent = "All steps completed";
        els.neededItem.textContent = "None";
      }

      els.heldItem.textContent = state.held_item || "None";
      els.lastEvent.textContent = state.last_event || "—";
      els.modelInfo.textContent = `${state.provider} / ${state.model}`;
      els.checkedAt.textContent = state.last_checked_at || "—";

      const d = state.last_decision;
      if (d) {
        els.decisionAction.textContent = d.action;
        els.decisionConfidence.textContent = `${(d.confidence * 100).toFixed(0)}%`;
        els.decisionHand.textContent = d.hand_outstretched ? "Yes" : "No";
        els.decisionReason.textContent = d.reason;
      } else {
        els.decisionAction.textContent = "—";
        els.decisionConfidence.textContent = "—";
        els.decisionHand.textContent = "—";
        els.decisionReason.textContent = "—";
      }

      els.completedList.innerHTML = "";
      if (state.completed_step_ids && state.completed_step_ids.length > 0) {
        for (const stepId of state.completed_step_ids) {
          const li = document.createElement("li");
          li.textContent = stepId;
          els.completedList.appendChild(li);
        }
      } else {
        const li = document.createElement("li");
        li.className = "muted";
        li.textContent = "None yet";
        els.completedList.appendChild(li);
      }
    }

    async function refresh() {
      try {
        const res = await fetch("/api/status", { cache: "no-store" });
        if (!res.ok) return;
        render(await res.json());
      } catch (_) {}
    }

    async function postAction(path) {
      const res = await fetch(path, { method: "POST" });
      if (res.ok) {
        render(await res.json());
      }
    }

    els.toggleBtn.addEventListener("click", () => postAction("/api/toggle"));
    els.skipBtn.addEventListener("click", () => postAction("/api/skip"));
    els.resetBtn.addEventListener("click", () => postAction("/api/reset"));

    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""


class ProactiveRunner:
    def __init__(
        self,
        *,
        manifest: AssemblyManifest,
        station_url: str = DEFAULT_STATION_URL,
        cameras: Sequence[str] | None = None,
        provider: Provider = "gemini",
        model: str | None = None,
        interval: float = DEFAULT_INTERVAL,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        port: int = DEFAULT_PORT,
        dry_run: bool = True,
        min_frame_delta: float = DEFAULT_MIN_FRAME_DELTA,
        capture_fn: CaptureFn | None = None,
        decide_fn: DecideFn | None = None,
        station: StationClient | None = None,
    ) -> None:
        if not dry_run:
            raise NotImplementedError(ITERATION_2_NOT_IMPLEMENTED)
        if interval <= 0:
            raise ValueError("interval must be positive")
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError("min_confidence must be between 0.0 and 1.0")

        self.manifest = manifest
        self.station_url = station_url
        self.cameras = list(cameras) if cameras else None
        self.provider: Provider = provider
        self.model = model
        self.interval = interval
        self.min_confidence = min_confidence
        self.port = port
        self.dry_run = dry_run
        self.min_frame_delta = min_frame_delta

        self._capture_fn: CaptureFn = capture_fn or capture_frames
        self._decide_fn: DecideFn = decide_fn or decide_with_vlm
        self._injected_station = station

        self.session: AssistantSession = AssistantSession()
        self._last_frames: dict[str, bytes] | None = None
        self._last_error: str | None = None
        self._last_event: str | None = None
        self._last_checked_at: str | None = None
        self._wake_event = asyncio.Event()
        self._stop_event = asyncio.Event()

    def toggle(self, on: bool | None = None) -> dict[str, object]:
        target = (not self.session.enabled) if on is None else on
        self.session = self.session.toggle(target)
        if target:
            self._last_frames = None
        self._wake_event.set()
        log.info(
            "Assistant toggled %s (phase=%s)",
            "ON" if self.session.enabled else "OFF",
            self.session.phase,
        )
        return self.status_payload()

    def skip_step(self) -> dict[str, object]:
        self.session = self.session.skip_step(self.manifest)
        self._last_frames = None
        self._wake_event.set()
        log.info(
            "Skipped step -> current_step_index=%d (phase=%s)",
            self.session.current_step_index,
            self.session.phase,
        )
        return self.status_payload()

    def reset(self) -> dict[str, object]:
        self.session = self.session.reset()
        self._last_frames = None
        self._last_error = None
        self._last_event = None
        self._last_checked_at = None
        self._wake_event.set()
        log.info("Assistant session reset")
        return self.status_payload()

    def request_stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def status_payload(self) -> dict[str, object]:
        current_step = self.manifest.step_at(self.session.current_step_index)
        return {
            "enabled": self.session.enabled,
            "phase": self.session.phase,
            "dry_run": self.dry_run,
            "provider": self.provider,
            "model": (self.model or "").strip() or default_model_for(self.provider),
            "manifest_name": self.manifest.name,
            "current_step_index": self.session.current_step_index,
            "total_steps": len(self.manifest.steps),
            "current_step": (
                current_step.model_dump(mode="json")
                if current_step is not None
                else None
            ),
            "held_item": self.session.held_item,
            "completed_step_ids": list(self.session.completed_step_ids),
            "last_decision": (
                self.session.last_decision.model_dump(mode="json")
                if self.session.last_decision is not None
                else None
            ),
            "last_event": self._last_event,
            "last_error": self._last_error,
            "last_checked_at": self._last_checked_at,
            "all_completed": current_step is None,
        }

    async def step_once(self, station: StationClient) -> str | None:
        if not self.session.enabled or self.session.phase not in (
            "watching",
            "holding_for_hand",
        ):
            return None

        if (
            self.session.phase == "watching"
            and self.manifest.step_at(self.session.current_step_index) is None
        ):
            return "completed_all"

        frames = await self._capture_fn(station, self.cameras)
        if not frames:
            self._last_error = "No camera frames available from station"
            log.warning("%s", self._last_error)
            return None

        if not frames_changed(self._last_frames, frames, self.min_frame_delta):
            return None

        system_prompt, user_prompt = build_watcher_prompt(
            self.session, self.manifest, list(frames.keys())
        )
        decision = await self._decide_fn(
            self.provider, self.model, system_prompt, user_prompt, frames
        )
        self._last_frames = dict(frames)
        self._last_checked_at = datetime.now(tz=UTC).isoformat(timespec="seconds")
        self._last_error = None

        if not self.session.enabled:
            return None

        self.session, event = self.session.apply_decision(
            decision, self.manifest, min_confidence=self.min_confidence
        )
        log.info(
            "VLM decision: action=%s confidence=%.2f hand=%s event=%s reason=%s",
            decision.action,
            decision.confidence,
            decision.hand_outstretched,
            event,
            decision.reason,
        )
        self._handle_event(event)
        return event

    def _handle_event(self, event: str | None) -> None:
        if event is None:
            return
        self._last_event = event
        if event.startswith("start_fetch:"):
            item = event.removeprefix("start_fetch:")
            if not self.dry_run:
                raise NotImplementedError(ITERATION_2_NOT_IMPLEMENTED)
            log.info("[DRY-RUN] Would fetch '%s' and hold ready for human", item)
            self.session = self.session.on_fetch_completed()
            self._last_frames = None
        elif event.startswith("start_handover:"):
            item = event.removeprefix("start_handover:")
            if not self.dry_run:
                raise NotImplementedError(ITERATION_2_NOT_IMPLEMENTED)
            log.info(
                "[DRY-RUN] Detected outstretched hand — would hand over '%s' and release",
                item,
            )
            self.session = self.session.on_handover_completed(self.manifest)
            self._last_frames = None
        elif event == "completed_all":
            log.info("All assembly steps in '%s' completed", self.manifest.name)

    async def start_control_server(
        self, host: str = "127.0.0.1"
    ) -> tuple[asyncio.Server, int]:
        async def handle_client(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                parsed = await _parse_http_request(reader)
                if parsed is None:
                    return
                method, path, body = parsed
                status, reason, content_type, payload = _handle_control_request(
                    self, method, path, body
                )
                writer.write(
                    _format_http_response(status, reason, content_type, payload)
                )
                await writer.drain()
            except ValueError as error:
                error_body = json.dumps({"error": str(error)}).encode("utf-8")
                writer.write(
                    _format_http_response(
                        400,
                        "Bad Request",
                        "application/json; charset=utf-8",
                        error_body,
                    )
                )
                with suppress(OSError):
                    await writer.drain()
            except OSError:
                pass
            finally:
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()

        server = await asyncio.start_server(handle_client, host=host, port=self.port)
        sockets = server.sockets or ()
        bound_port = int(sockets[0].getsockname()[1]) if sockets else self.port
        return server, bound_port

    @asynccontextmanager
    async def control_server(
        self, host: str = "127.0.0.1"
    ) -> AsyncGenerator[tuple[asyncio.Server, int]]:
        server, bound_port = await self.start_control_server(host=host)
        try:
            yield server, bound_port
        finally:
            server.close()
            await server.wait_closed()

    async def _sleep_or_wake(self) -> None:
        self._wake_event.clear()
        with suppress(TimeoutError):
            await asyncio.wait_for(self._wake_event.wait(), timeout=self.interval)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        installed_signals: list[signal.Signals] = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.request_stop)
                installed_signals.append(sig)
            except (NotImplementedError, RuntimeError):
                pass

        try:
            async with self.control_server() as (_, bound_port):
                log.info(
                    "Proactive assistant control panel: http://127.0.0.1:%d/",
                    bound_port,
                )
                log.info(
                    "Dry-run=%s provider=%s model=%s interval=%.1fs min_confidence=%.2f",
                    self.dry_run,
                    self.provider,
                    (self.model or "").strip() or default_model_for(self.provider),
                    self.interval,
                    self.min_confidence,
                )
                if self._injected_station is not None:
                    await self._watch_loop(self._injected_station)
                else:
                    async with StationClient(self.station_url) as station:
                        await self._watch_loop(station)
        finally:
            for sig in installed_signals:
                with suppress(NotImplementedError, RuntimeError):
                    loop.remove_signal_handler(sig)

    async def _watch_loop(self, station: StationClient) -> None:
        while not self._stop_event.is_set():
            if self.session.enabled:
                try:
                    await self.step_once(station)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    self._last_error = f"{type(error).__name__}: {error}"
                    log.warning("Watcher tick error: %s", self._last_error)
            if self._stop_event.is_set():
                break
            await self._sleep_or_wake()


async def _parse_http_request(
    reader: asyncio.StreamReader,
) -> tuple[str, str, bytes] | None:
    request_line_bytes = await reader.readline()
    if not request_line_bytes:
        return None
    parts = request_line_bytes.decode("latin-1").strip().split()
    if len(parts) < 2:
        raise ValueError("Malformed HTTP request line")
    method, raw_target = parts[0].upper(), parts[1]
    path = raw_target.partition("?")[0]

    content_length = 0
    while True:
        header_line = await reader.readline()
        if not header_line or header_line in (b"\r\n", b"\n"):
            break
        decoded = header_line.decode("latin-1")
        name, sep, value = decoded.partition(":")
        if sep and name.strip().lower() == "content-length":
            content_length = int(value.strip())
            if content_length < 0 or content_length > _MAX_HTTP_BODY_BYTES:
                raise ValueError("Invalid Content-Length")

    body = await reader.readexactly(content_length) if content_length > 0 else b""
    return method, path, body


def _format_http_response(
    status: int, reason: str, content_type: str, body: bytes
) -> bytes:
    headers = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii")
    return headers + body


def _parse_toggle_body(body: bytes) -> bool | None:
    if not body.strip():
        return None
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON body: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object")
    for key in ("on", "enabled"):
        if key in payload:
            value = payload[key]
            if not isinstance(value, bool):
                raise ValueError(f"Field '{key}' must be a boolean")
            return value
    return None


def _handle_control_request(
    runner: ProactiveRunner, method: str, path: str, body: bytes
) -> tuple[int, str, str, bytes]:
    if method == "GET" and path == "/":
        return (
            200,
            "OK",
            "text/html; charset=utf-8",
            CONTROL_PANEL_HTML.encode("utf-8"),
        )
    if method == "GET" and path == "/api/status":
        payload = json.dumps(runner.status_payload()).encode("utf-8")
        return 200, "OK", "application/json; charset=utf-8", payload
    if method == "POST" and path == "/api/toggle":
        target = _parse_toggle_body(body)
        payload = json.dumps(runner.toggle(target)).encode("utf-8")
        return 200, "OK", "application/json; charset=utf-8", payload
    if method == "POST" and path == "/api/skip":
        payload = json.dumps(runner.skip_step()).encode("utf-8")
        return 200, "OK", "application/json; charset=utf-8", payload
    if method == "POST" and path == "/api/reset":
        payload = json.dumps(runner.reset()).encode("utf-8")
        return 200, "OK", "application/json; charset=utf-8", payload
    not_found = json.dumps({"error": f"Not found: {method} {path}"}).encode("utf-8")
    return 404, "Not Found", "application/json; charset=utf-8", not_found
