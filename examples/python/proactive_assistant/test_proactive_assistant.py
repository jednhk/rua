import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pytest

from hebbian_rua import StationClient

from .__main__ import main as cli_main
from .runner import ITERATION_2_NOT_IMPLEMENTED, ProactiveRunner
from .steps import (
    AssemblyManifest,
    AssemblyStep,
    AssistantSession,
    WatcherDecision,
    build_watcher_prompt,
    load_default_manifest,
    load_manifest,
)
from .watcher import Provider, frames_changed, parse_watcher_decision


class _NoHardwareStation:
    """Dummy station that fails loudly if dry-run ever tries to touch hardware."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"Dry-run runner must not call StationClient.{name}")


def _two_step_manifest() -> AssemblyManifest:
    return AssemblyManifest(
        name="test-so101-subset",
        description="Two-step test manifest",
        steps=[
            AssemblyStep(
                id="step-1-base",
                order=1,
                title="Base housing and Motor 1",
                needed_item="STS3215 servo motor 1",
                tinkering_cues=["Human holds the base housing"],
                completion_cues=["Motor 1 is seated in the base"],
                staging_hint="Front-left zone",
            ),
            AssemblyStep(
                id="step-2-shoulder",
                order=2,
                title="Shoulder bracket and Motor 2",
                needed_item="shoulder bracket and motor 2",
                tinkering_cues=["Human aligns motor 1 horn"],
                completion_cues=["Shoulder bracket mounted on motor 1"],
                staging_hint="Center-left zone",
            ),
        ],
    )


async def _http_request(
    port: int, method: str, path: str, body: bytes = b""
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        headers = [
            f"{method} {path} HTTP/1.1",
            f"Host: 127.0.0.1:{port}",
            f"Content-Length: {len(body)}",
            "Connection: close",
            "",
            "",
        ]
        writer.write("\r\n".join(headers).encode("ascii") + body)
        await writer.drain()
        raw = await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()

    head, _, payload = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status_code = int(lines[0].split()[1])
    parsed_headers: dict[str, str] = {}
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if sep:
            parsed_headers[name.strip().lower()] = value.strip()
    return status_code, parsed_headers, payload


def test_load_default_manifest_has_five_ordered_so101_steps() -> None:
    manifest = load_default_manifest()

    assert len(manifest.steps) == 5
    assert [step.order for step in manifest.steps] == [1, 2, 3, 4, 5]
    assert len({step.id for step in manifest.steps}) == 5
    for step in manifest.steps:
        assert step.needed_item.strip()
        assert step.tinkering_cues
        assert step.completion_cues
        assert step.staging_hint.strip()

    assert manifest.step_at(-1) is None
    assert manifest.step_at(0) == manifest.steps[0]
    assert manifest.step_at(4) == manifest.steps[4]
    assert manifest.step_at(5) is None


def test_load_custom_manifest_roundtrip(tmp_path: Path) -> None:
    manifest = _two_step_manifest()
    custom_path = tmp_path / "custom_steps.json"
    custom_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_manifest(custom_path)

    assert loaded == manifest


def test_full_proactive_cycle_from_off_through_handover_to_next_step() -> None:
    manifest = _two_step_manifest()
    fetch_decision = WatcherDecision(
        action="fetch_next",
        current_step_id="step-1-base",
        needed_item="STS3215 servo motor 1",
        hand_outstretched=False,
        confidence=0.85,
        reason="Human picked up the base housing",
    )

    session = AssistantSession()
    assert session.phase == "off"
    assert session.enabled is False

    unchanged, event = session.apply_decision(fetch_decision, manifest)
    assert unchanged == session
    assert event is None

    session = session.toggle(True)
    assert session.enabled is True
    assert session.phase == "watching"

    session, event = session.apply_decision(fetch_decision, manifest)
    assert session.phase == "fetching"
    assert session.held_item == "STS3215 servo motor 1"
    assert event == "start_fetch:STS3215 servo motor 1"

    session = session.on_fetch_completed()
    assert session.phase == "holding_for_hand"
    assert session.held_item == "STS3215 servo motor 1"

    waiting_decision = WatcherDecision(
        action="wait",
        hand_outstretched=False,
        confidence=0.90,
        reason="Human hands are still on the desk",
    )
    session, event = session.apply_decision(waiting_decision, manifest)
    assert session.phase == "holding_for_hand"
    assert event is None

    outstretched_decision = WatcherDecision(
        action="wait",
        hand_outstretched=True,
        confidence=0.80,
        reason="Human is holding out an open hand",
    )
    session, event = session.apply_decision(outstretched_decision, manifest)
    assert session.phase == "handing_over"
    assert event == "start_handover:STS3215 servo motor 1"

    session = session.on_handover_completed(manifest)
    assert session.phase == "watching"
    assert session.enabled is True
    assert session.current_step_index == 1
    assert session.held_item is None
    assert session.completed_step_ids == ["step-1-base"]


def test_holding_for_hand_triggers_on_hand_over_action() -> None:
    manifest = _two_step_manifest()
    session = AssistantSession(
        phase="holding_for_hand",
        enabled=True,
        current_step_index=0,
        held_item="STS3215 servo motor 1",
    )
    decision = WatcherDecision(
        action="hand_over",
        hand_outstretched=False,
        confidence=0.75,
        reason="Human gestured for the motor",
    )

    next_session, event = session.apply_decision(decision, manifest)

    assert next_session.phase == "handing_over"
    assert event == "start_handover:STS3215 servo motor 1"


def test_step_done_advances_and_signals_completed_all_on_last_step() -> None:
    manifest = _two_step_manifest()
    session = AssistantSession(phase="watching", enabled=True, current_step_index=1)
    done_decision = WatcherDecision(
        action="step_done",
        current_step_id="step-2-shoulder",
        confidence=0.92,
        reason="Shoulder bracket is already mounted",
    )

    next_session, event = session.apply_decision(done_decision, manifest)

    assert next_session.current_step_index == 2
    assert next_session.completed_step_ids == ["step-2-shoulder"]
    assert event == "completed_all"


def test_confidence_gating_blocks_below_threshold_and_passes_at_threshold() -> None:
    manifest = _two_step_manifest()
    watching = AssistantSession().toggle(True)

    low_fetch = WatcherDecision(
        action="fetch_next",
        current_step_id="step-1-base",
        needed_item="STS3215 servo motor 1",
        confidence=0.64,
        reason="Uncertain movement near base",
    )
    gated, event = watching.apply_decision(low_fetch, manifest, min_confidence=0.65)
    assert gated.phase == "watching"
    assert gated.held_item is None
    assert gated.last_decision == low_fetch
    assert event is None

    threshold_fetch = low_fetch.model_copy(update={"confidence": 0.65})
    passed, event = watching.apply_decision(
        threshold_fetch, manifest, min_confidence=0.65
    )
    assert passed.phase == "fetching"
    assert event == "start_fetch:STS3215 servo motor 1"

    holding = passed.on_fetch_completed()
    low_handover = WatcherDecision(
        action="hand_over",
        hand_outstretched=True,
        confidence=0.64,
        reason="Possible brief reach",
    )
    gated_hand, hand_event = holding.apply_decision(
        low_handover, manifest, min_confidence=0.65
    )
    assert gated_hand.phase == "holding_for_hand"
    assert hand_event is None

    threshold_handover = low_handover.model_copy(update={"confidence": 0.65})
    passed_hand, hand_event = holding.apply_decision(
        threshold_handover, manifest, min_confidence=0.65
    )
    assert passed_hand.phase == "handing_over"
    assert hand_event == "start_handover:STS3215 servo motor 1"


def test_toggle_off_preserves_progress_and_resumes_holding_for_hand() -> None:
    session = AssistantSession(
        phase="holding_for_hand",
        enabled=True,
        current_step_index=1,
        held_item="shoulder bracket and motor 2",
        completed_step_ids=["step-1-base"],
    )

    paused = session.toggle(False)
    assert paused.enabled is False
    assert paused.phase == "off"
    assert paused.held_item == "shoulder bracket and motor 2"
    assert paused.current_step_index == 1

    resumed = paused.toggle(True)
    assert resumed.enabled is True
    assert resumed.phase == "holding_for_hand"
    assert resumed.toggle(True) == resumed


def test_skip_step_and_reset() -> None:
    manifest = _two_step_manifest()
    holding = AssistantSession(
        phase="holding_for_hand",
        enabled=True,
        current_step_index=0,
        held_item="STS3215 servo motor 1",
    )

    skipped = holding.skip_step(manifest)
    assert skipped.phase == "watching"
    assert skipped.current_step_index == 1
    assert skipped.held_item is None
    assert skipped.completed_step_ids == []

    reset_session = skipped.reset()
    assert reset_session == AssistantSession()
    assert reset_session.phase == "off"
    assert reset_session.enabled is False
    assert reset_session.current_step_index == 0


def test_prompt_tailored_to_watching_holding_and_completed_phases() -> None:
    manifest = _two_step_manifest()

    watching_sys, watching_user = build_watcher_prompt(
        AssistantSession().toggle(True), manifest, ["usb", "wrist"]
    )
    assert "Current phase: watching." in watching_sys
    assert 'action="fetch_next"' in watching_sys
    assert 'Default to "wait"' in watching_sys
    assert "step-1-base" in watching_user
    assert "STS3215 servo motor 1" in watching_user
    assert "Human holds the base housing" in watching_user
    assert "usb, wrist" in watching_user

    holding_session = AssistantSession(
        phase="holding_for_hand",
        enabled=True,
        current_step_index=0,
        held_item="STS3215 servo motor 1",
    )
    holding_sys, holding_user = build_watcher_prompt(holding_session, manifest, ["usb"])
    assert "Current phase: holding_for_hand." in holding_sys
    assert 'action="hand_over"' in holding_sys
    assert "hand_outstretched=true" in holding_sys
    assert 'Do NOT return "fetch_next"' in holding_sys
    assert "STS3215 servo motor 1" in holding_user
    assert "arm/hand" in holding_user

    done_session = AssistantSession(
        phase="watching",
        enabled=True,
        current_step_index=len(manifest.steps),
        completed_step_ids=["step-1-base", "step-2-shoulder"],
    )
    done_sys, done_user = build_watcher_prompt(done_session, manifest, ["usb"])
    assert "already complete" in done_sys
    assert "Return wait." in done_user


def test_parse_watcher_decision_handles_fenced_and_invalid_json() -> None:
    fenced = (
        "```json\n"
        '{"action": "fetch_next", "current_step_id": "step-1-base", '
        '"needed_item": "motor 1", "hand_outstretched": false, '
        '"confidence": 0.88, "reason": "tinkering with base"}\n'
        "```"
    )
    decision = parse_watcher_decision(fenced)
    assert decision.action == "fetch_next"
    assert decision.confidence == pytest.approx(0.88)

    with pytest.raises(ValueError, match="empty response"):
        parse_watcher_decision("   ")

    with pytest.raises(ValueError, match="WatcherDecision schema"):
        parse_watcher_decision(
            '{"action": "unknown", "confidence": 0.5, "reason": "x"}'
        )


def test_frames_changed_detects_identical_changed_and_camera_set_changes() -> None:
    frame_a = b"A" * 1000
    frame_b = b"B" * 1000

    assert frames_changed(None, {"usb": frame_a}) is True
    assert frames_changed({"usb": frame_a}, {}) is False
    assert frames_changed({"usb": frame_a}, {"usb": frame_a}) is False
    assert frames_changed({"usb": frame_a}, {"wrist": frame_a}) is True
    assert frames_changed({"usb": frame_a}, {"usb": frame_b}) is True


def test_no_dry_run_refuses_cleanly_in_runner_and_cli() -> None:
    manifest = _two_step_manifest()

    with pytest.raises(NotImplementedError, match=ITERATION_2_NOT_IMPLEMENTED):
        ProactiveRunner(manifest=manifest, dry_run=False)

    with pytest.raises(NotImplementedError, match=ITERATION_2_NOT_IMPLEMENTED):
        cli_main(["--no-dry-run"])


def test_dry_run_step_once_drives_fetch_and_handover_without_hardware(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        manifest = _two_step_manifest()
        frame_counter = 0
        capture_calls = 0
        decisions = [
            WatcherDecision(
                action="fetch_next",
                current_step_id="step-1-base",
                needed_item="STS3215 servo motor 1",
                hand_outstretched=False,
                confidence=0.9,
                reason="Human picked up base housing",
            ),
            WatcherDecision(
                action="hand_over",
                current_step_id="step-1-base",
                needed_item="STS3215 servo motor 1",
                hand_outstretched=True,
                confidence=0.88,
                reason="Human outstretched hand",
            ),
        ]
        seen_prompts: list[str] = []

        async def fake_capture(
            _station: StationClient, _cameras: Sequence[str] | None
        ) -> dict[str, bytes]:
            nonlocal frame_counter, capture_calls
            frame_counter += 1
            capture_calls += 1
            return {"usb": bytes([frame_counter % 256]) * 512}

        async def fake_decide(
            _provider: Provider,
            _model: str | None,
            system_prompt: str,
            _user_prompt: str,
            _frames: Mapping[str, bytes],
        ) -> WatcherDecision:
            seen_prompts.append(system_prompt)
            return decisions.pop(0)

        runner = ProactiveRunner(
            manifest=manifest,
            capture_fn=fake_capture,
            decide_fn=fake_decide,
            dry_run=True,
        )
        station = cast(StationClient, _NoHardwareStation())

        assert await runner.step_once(station) is None
        assert capture_calls == 0

        runner.toggle(True)
        with caplog.at_level(logging.INFO):
            fetch_event = await runner.step_once(station)
            handover_event = await runner.step_once(station)

        assert fetch_event == "start_fetch:STS3215 servo motor 1"
        assert handover_event == "start_handover:STS3215 servo motor 1"
        assert runner.session.phase == "watching"
        assert runner.session.current_step_index == 1
        assert runner.session.held_item is None
        assert runner.session.completed_step_ids == ["step-1-base"]
        assert "Current phase: watching." in seen_prompts[0]
        assert "Current phase: holding_for_hand." in seen_prompts[1]
        assert "[DRY-RUN] Would fetch 'STS3215 servo motor 1'" in caplog.text
        assert (
            "[DRY-RUN] Detected outstretched hand — would hand over 'STS3215 servo motor 1'"
            in caplog.text
        )

    asyncio.run(scenario())


def test_control_server_http_endpoints() -> None:
    async def scenario() -> None:
        runner = ProactiveRunner(
            manifest=_two_step_manifest(),
            port=0,
            dry_run=True,
        )
        async with runner.control_server() as (_, port):
            status, headers, html = await _http_request(port, "GET", "/")
            assert status == 200
            assert "text/html" in headers["content-type"]
            assert b"/api/toggle" in html

            status, _, body = await _http_request(port, "GET", "/api/status")
            assert status == 200
            initial = json.loads(body)
            assert initial["enabled"] is False
            assert initial["phase"] == "off"
            assert initial["dry_run"] is True
            assert initial["current_step_index"] == 0

            status, _, body = await _http_request(port, "POST", "/api/toggle")
            assert status == 200
            toggled_on = json.loads(body)
            assert toggled_on["enabled"] is True
            assert toggled_on["phase"] == "watching"

            status, _, body = await _http_request(
                port, "POST", "/api/toggle", b'{"on": false}'
            )
            assert status == 200
            toggled_off = json.loads(body)
            assert toggled_off["enabled"] is False
            assert toggled_off["phase"] == "off"

            status, _, body = await _http_request(
                port, "POST", "/api/toggle", b'{"on": true}'
            )
            assert status == 200
            assert json.loads(body)["enabled"] is True

            status, _, body = await _http_request(port, "POST", "/api/skip")
            assert status == 200
            skipped = json.loads(body)
            assert skipped["current_step_index"] == 1
            assert skipped["completed_step_ids"] == []
            assert skipped["phase"] == "watching"

            status, _, body = await _http_request(port, "POST", "/api/reset")
            assert status == 200
            reset = json.loads(body)
            assert reset["enabled"] is False
            assert reset["phase"] == "off"
            assert reset["current_step_index"] == 0

            status, _, _ = await _http_request(
                port, "POST", "/api/toggle", b"{invalid-json"
            )
            assert status == 400

            status, _, _ = await _http_request(port, "GET", "/api/does-not-exist")
            assert status == 404

    asyncio.run(scenario())
