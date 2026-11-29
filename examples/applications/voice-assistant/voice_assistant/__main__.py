"""Single-command launcher for both the web/arm backend and the LiveKit voice agent."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from .config import load_assistant_config

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_env() -> None:
    root_env = REPO_ROOT / ".env"
    if root_env.is_file():
        load_dotenv(root_env, override=False)
    load_dotenv(override=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the RUA LiveKit + Gemini voice assistant and web console."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional JSON config file for multi-arm/station setup.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Web dashboard port (default: 8796).",
    )
    parser.add_argument(
        "--web-only",
        action="store_true",
        help="Run only the web/arm backend without starting the LiveKit voice worker.",
    )
    parser.add_argument(
        "--agent-only",
        action="store_true",
        help="Run only the LiveKit Gemini voice worker.",
    )
    args = parser.parse_args()

    _load_env()
    env = os.environ.copy()
    app_root = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{app_root}:{existing_pp}" if existing_pp else app_root
    if args.config:
        env["VOICE_ASSISTANT_CONFIG"] = str(Path(args.config).resolve())
    if args.port:
        env["VOICE_ASSISTANT_PORT"] = str(args.port)

    cfg = load_assistant_config(env.get("VOICE_ASSISTANT_CONFIG"))

    if args.web_only:
        from .web_server import main as run_web

        run_web()
        return

    if args.agent_only:
        sys.argv = [sys.argv[0], "start"]
        from .voice_agent import main as run_agent

        run_agent()
        return

    procs: list[subprocess.Popen[bytes]] = []
    try:
        web_proc = subprocess.Popen(
            [sys.executable, "-m", "voice_assistant.web_server"],
            env=env,
        )
        procs.append(web_proc)
        time.sleep(0.8)

        agent_proc = subprocess.Popen(
            [sys.executable, "-m", "voice_assistant.voice_agent", "start"],
            env=env,
        )
        procs.append(agent_proc)

        print(
            f"\nRUA Voice Assistant running!\n"
            f"  Web console : http://{cfg.web_host}:{cfg.web_port}/\n"
            f"  Voice model : {cfg.gemini_live_model} (LiveKit agent '{cfg.livekit_agent_name}')\n"
            f"  Arm control : {cfg.astra_model} via RUA RobotTools\n"
            f"  Press Ctrl+C to stop both processes.\n",
            flush=True,
        )

        while True:
            for p in procs:
                ret = p.poll()
                if ret is not None:
                    raise SystemExit(ret)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
