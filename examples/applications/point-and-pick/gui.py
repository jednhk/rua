"""Unified Point and Pick web GUI for both the MuJoCo simulator and the real SO-101.

Run from the repository root or `examples/applications/point-and-pick/`:

  uv run --project examples/python --no-sync python examples/applications/point-and-pick/gui.py
  uv run --project examples/python --no-sync python examples/applications/point-and-pick/gui.py --mode sim
  uv run --project examples/python --no-sync python examples/applications/point-and-pick/gui.py --mode real

In default `--mode auto`:
  - If a station is already answering on `--station-url`, attaches to it right
    away and auto-detects simulator (`sim_wrist`) vs real arm (`wrist`),
    selecting the matching calibrations and gripper geometry automatically.
  - Otherwise opens the console ready to launch Sim or Real with one click.

Press Ctrl+C in this terminal to stop the arm safely and close any station
process that this GUI launched.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import webbrowser
from typing import Annotated, Literal

from cyclopts import App, Parameter
from point_and_pick.gui_runtime import GuiController
from point_and_pick.gui_server import GuiServer
from point_and_pick.object_finder import Provider
from point_and_pick.skills.agent_loop import (
    DEFAULT_MODEL,
    DEFAULT_THINKING_LEVEL,
    ThinkingChoice,
)

StartMode = Literal["auto", "sim", "real", "attach"]

command_line = App(help=__doc__, version_flags=())


@command_line.default
def main(
    *,
    mode: Annotated[
        StartMode,
        Parameter(
            help="auto: attach if a station is running else show launcher; "
            "sim/real: launch that station and attach; attach: only connect."
        ),
    ] = "auto",
    host: Annotated[str, Parameter(help="Local bind address.")] = "127.0.0.1",
    port: Annotated[int, Parameter(help="Local HTTP port for the GUI.")] = 8795,
    station_url: Annotated[
        str | None,
        Parameter(
            help="RUA station URL (default: $HEBBIAN_STATION_URL or 127.0.0.1:8792)."
        ),
    ] = None,
    headless: Annotated[
        bool, Parameter(help="When launching sim, hide the MuJoCo 3D window.")
    ] = False,
    phone: Annotated[
        bool,
        Parameter(
            name="--phone",
            negative="--no-phone",
            help="When launching real station, enable LiveKit room for a phone scene camera while keeping direct USB capture for the wrist camera.",
        ),
    ] = True,
    open_browser: Annotated[
        bool,
        Parameter(
            name="--browser",
            negative="--no-browser",
            help="Open the GUI URL in the default browser automatically.",
        ),
    ] = True,
    agent_model: Annotated[
        str, Parameter(help="Control agent LLM model ID (default: gemini-4-carbon).")
    ] = DEFAULT_MODEL,
    thinking_level: Annotated[
        ThinkingChoice,
        Parameter(help="Gemini 4 thinking level for the control agent."),
    ] = DEFAULT_THINKING_LEVEL,
    provider: Annotated[
        Provider, Parameter(help="Vision bounding-box provider.")
    ] = "gemini",
    vision_model: Annotated[
        str | None,
        Parameter(help="Vision model ID for boxes (default: gemini-4-hydrogen)."),
    ] = None,
) -> None:
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(
            _serve(
                mode=mode,
                host=host,
                port=port,
                station_url=station_url,
                headless=headless,
                phone=phone,
                open_browser=open_browser,
                agent_model=agent_model,
                thinking_level=thinking_level,
                provider=provider,
                vision_model=vision_model,
            )
        )


async def _serve(
    *,
    mode: StartMode,
    host: str,
    port: int,
    station_url: str | None,
    headless: bool,
    phone: bool,
    open_browser: bool,
    agent_model: str,
    thinking_level: ThinkingChoice,
    provider: Provider,
    vision_model: str | None,
) -> None:
    controller = GuiController(
        station_url=station_url,
        agent_model=agent_model,
        thinking_level=thinking_level,
        provider=provider,
        vision_model=vision_model,
    )
    server = GuiServer(controller, host=host, port=port)
    await server.start()
    print(f"Point and Pick GUI running at {server.url}", flush=True)
    print("Press Ctrl+C here to stop safely.", flush=True)

    startup_task = asyncio.create_task(
        _bootstrap(controller, mode=mode, headless=headless, phone=phone)
    )
    browser_task = asyncio.create_task(
        _open_browser_if_needed(controller, server.url, enabled=open_browser)
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    try:
        await stop_event.wait()
    finally:
        for task in (startup_task, browser_task):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        print("\nShutting down Point and Pick GUI...", flush=True)
        await controller.shutdown()
        await server.close()
        print(
            "Stopped cleanly. If using a real arm, torque was left on to support it.",
            flush=True,
        )


async def _open_browser_if_needed(
    controller: GuiController, url: str, *, enabled: bool
) -> None:
    if not enabled:
        return
    await asyncio.sleep(1.2)
    if controller.client_seen:
        print(f"Existing browser tab reconnected to {url}", flush=True)
        return
    with contextlib.suppress(Exception):
        webbrowser.open(url)


async def _bootstrap(
    controller: GuiController,
    *,
    mode: StartMode,
    headless: bool,
    phone: bool,
) -> None:
    if mode in ("sim", "real"):
        with contextlib.suppress(Exception):
            await controller.launch_and_connect(mode, headless=headless, phone=phone)
        return
    if mode == "attach":
        with contextlib.suppress(Exception):
            await controller.connect()
        return
    # auto: attach silently if a station is already running; otherwise wait for UI click.
    try:
        await controller.connect(quiet_on_error=True)
    except Exception:
        controller.log(
            "system",
            "No running station found yet. Click 'Start Sim', 'Start Real', or 'Attach'.",
        )


if __name__ == "__main__":
    command_line()
