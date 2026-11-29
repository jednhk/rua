import argparse
import asyncio
import logging
import os
import sys
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import cast

from hebbian_rua.client.environment import load_environment

from .runner import (
    DEFAULT_INTERVAL,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_PORT,
    DEFAULT_STATION_URL,
    ITERATION_2_NOT_IMPLEMENTED,
    ProactiveRunner,
)
from .steps import load_default_manifest, load_manifest
from .watcher import Provider, configured_api_key


def _parse_cameras(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    cameras = [name.strip() for name in raw.split(",") if name.strip()]
    return cameras or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="proactive_assistant",
        description=(
            "Proactive, toggleable SO-101 assembly assistant (Iteration 1 dry-run)."
        ),
    )
    parser.add_argument(
        "--station-url",
        default=DEFAULT_STATION_URL,
        help=f"RUA station HTTP URL (default: {DEFAULT_STATION_URL}).",
    )
    parser.add_argument(
        "--cameras",
        default=None,
        help="Comma-separated station camera names (default: auto-discover all cameras).",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "anthropic", "openai"),
        default="gemini",
        help="VLM provider (default: gemini).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional VLM model override (defaults to fast vision model per provider).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL,
        help=f"Seconds between watcher checks (default: {DEFAULT_INTERVAL}).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help=f"Minimum VLM confidence to act (default: {DEFAULT_MIN_CONFIDENCE}).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to a custom assembly manifest JSON.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Local web control panel port (default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run without physical robot motion (default: --dry-run).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_environment()
    args = build_parser().parse_args(argv)

    if not args.dry_run:
        raise NotImplementedError(ITERATION_2_NOT_IMPLEMENTED)

    provider = cast(Provider, args.provider)
    if configured_api_key(provider, os.environ) is None:
        hint = (
            "GEMINI_API_KEY (or GOOGLE_API_KEY)"
            if provider == "gemini"
            else f"{provider.upper()}_API_KEY"
        )
        print(f"Error: set {hint} in the environment or .env.", file=sys.stderr)
        return 2

    manifest = (
        load_manifest(args.manifest)
        if args.manifest is not None
        else load_default_manifest()
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    runner = ProactiveRunner(
        manifest=manifest,
        station_url=args.station_url,
        cameras=_parse_cameras(args.cameras),
        provider=provider,
        model=args.model,
        interval=args.interval,
        min_confidence=args.min_confidence,
        port=args.port,
        dry_run=args.dry_run,
    )
    with suppress(KeyboardInterrupt):
        asyncio.run(runner.run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
