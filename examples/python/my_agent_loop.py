"""A starting point for your own robot agent loop.

Run it from the repository root (simulator or real arm):

    uv run --project examples/python --locked python examples/python/my_agent_loop.py \
        "Wave hello"

Or speak the task into your microphone instead of typing it:

    uv run --project examples/python --locked python examples/python/my_agent_loop.py \
        --voice

With --voice, the robot gets ready while you speak: the script connects, enables
the arm (it holds still) and takes its first look, so the model can start as soon
as you confirm. The arm only moves after you confirm.

Each turn of the loop does four things:
    1. LOOK  - capture arm state and camera images (only when they may have changed)
    2. THINK - send the new messages to the model
    3. ACT   - run the tool calls the model asked for
    4. CHECK - decide whether to finish, stop, or go round again

The safety helpers come from agent_quickstart.py so this file stays short.
Read that file when you want to see how they work.
"""

import argparse
import asyncio
import copy
import io
import json
import threading
import time
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from uuid import uuid4

import numpy as np
import sounddevice as sd  # ty: ignore[import-not-found] - optional, for voice input; not in examples/python
from agent_quickstart import (
    AgentRobotTools,  # SDK robot tools + update_plan, update_notes and finish
    must_stop_after_tools,  # True when an outcome is uncertain and a human should look
    next_observation_revisions,  # decides whether the next turn needs a fresh look
)
from openai import AsyncOpenAI
from openai.types.responses import ResponseInputItemParam

from hebbian_rua import (
    RobotToolCall,
    RobotToolResult,
    RobotToolSpec,
    StationClient,
    filter_sequence_actions,
)
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.environment import load_environment
from hebbian_rua.client.llm.openai import OpenAIRobotTools
from hebbian_rua.client.llm.robot_tools import CallWrapper
from hebbian_rua.client.llm.tool_turn import ModelObservation

# ---------------------------------------------------------------------------
# Settings: change these first.
# ---------------------------------------------------------------------------

MODEL = "gpt-6.2-astra"

# Cameras the model sees. Simulator names start with "sim_"; real cameras use
# the names you gave them (for example "wrist"). Run `rua camera list` to check.
# A REQUIRED camera that goes missing blocks motion. An OPTIONAL one is skipped.
REQUIRED_CAMERAS = ["sim_wrist"]
OPTIONAL_CAMERAS = ["sim_overview"]

# A safety net so a confused model can't loop (and spend) forever.
MAX_TURNS = 30

# The system prompt. The robot's own description is added to it at run time.
#
# Every model turn costs ~5-7 s, so this prompt asks the model to act in as
# few turns as possible: move on the first turn, put all the moves in one
# action_sequence, and skip turns that only plan or preview.
INSTRUCTIONS = (
    "You control an SO-101 robot arm using the robot tools. "
    "Pose targets are in the station world frame: +X is forward, +Y is left, "
    "+Z is up. "
    "Be fast: each turn is slow, so use as few turns as possible. "
    "On your first turn, call action_sequence with every step the task needs "
    "(for example all the poses of a wave) in one sequence. "
    # The station rejects waypoints that reverse direction ("Waypoint 0
    # requires a stop or reversal; use a separate step"), costing a turn.
    "Give each pose its own step with a goal. Don't use waypoints for "
    "back-and-forth motion: a waypoint can't reverse direction. "
    "Choose targets comfortably inside the arm's reach, not at its edge. "
    # The SO-101 arm has 5 joints, so a goal with BOTH a position and a full
    # orientation is often impossible: the solver stops short, the step comes
    # back "limited", and the whole sequence stops. MyRobotTools fills in a
    # reachable orientation for position-only goals (see fill_orientations).
    "The arm has only 5 joints, so it cannot reach every position with every "
    "orientation. In action_sequence goals and waypoints you may give only "
    "position_mm and leave out orientation: a reachable orientation is filled "
    "in for you automatically. Do that unless the task truly needs a specific "
    "gripper orientation (for example grasping an object). Never copy the "
    "current orientation into a target. "
    "Only call preview_pose when you genuinely doubt a pose is reachable. "
    "update_plan and update_notes are optional; only use them for long tasks, "
    "and always in the same turn as a robot action, never on their own. "
    "When the result shows the task is done, call finish alone right away."
)

# Voice input (--voice). Recording starts when you speak and stops when you go quiet.
TRANSCRIBE_MODEL = "gpt-transcribe"  # OpenAI speech-to-text model
SAMPLE_RATE = 16_000  # samples per second, mono; plenty for speech
SILENCE_SECONDS = 1.5  # stop after this much quiet once you've started speaking
MAX_RECORD_SECONDS = 30  # hard limit on recording length
OBSERVATION_REFRESH_SECONDS = 2.0  # while you speak, retake the first look this often
WAIT_FOR_SPEECH_SECONDS = 10  # give up if you don't start talking


# ---------------------------------------------------------------------------
# Voice input: microphone → text
# ---------------------------------------------------------------------------

BLOCK_SECONDS = 0.1  # the microphone is read in 100 ms chunks
CALIBRATION_SECONDS = 0.5  # time spent measuring the room's background noise
MIN_SPEECH_LEVEL = 300.0  # quietest level ever counted as speech (int16 RMS)


class VoiceInputEnded(Exception):
    """Voice input stopped without a task (cancelled, silence, nothing understood).

    A normal exception rather than SystemExit: the voice code runs as a background
    asyncio task, and SystemExit there would skip the cleanup that releases the lease.
    main() turns it into a clean exit.
    """


def loudness(block: np.ndarray) -> float:
    """Root-mean-square level of one audio chunk: a simple measure of loudness."""
    return float(np.sqrt(np.mean(block.astype(np.float64) ** 2)))


def record_until_silence() -> bytes:
    """Record from the default microphone until you stop talking; return WAV bytes.

    This blocks while it listens, so call it with asyncio.to_thread.
    """
    block_size = int(SAMPLE_RATE * BLOCK_SECONDS)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16") as stream:

        def read_block() -> np.ndarray:
            block, _overflowed = stream.read(block_size)
            return block.copy()

        # 1. Measure background noise so speech can be told apart from it.
        noise = [
            loudness(read_block())
            for _ in range(int(CALIBRATION_SECONDS / BLOCK_SECONDS))
        ]
        threshold = max(float(np.median(noise)) * 3, MIN_SPEECH_LEVEL)

        # 2. Wait for the first loud chunk: that's when you start speaking.
        print("Speak now…")
        waited = 0.0
        while True:
            block = read_block()
            if loudness(block) > threshold:
                break
            waited += BLOCK_SECONDS
            if waited >= WAIT_FOR_SPEECH_SECONDS:
                raise VoiceInputEnded(
                    "No speech heard. Check your microphone and try again."
                )
        print("Listening… (stop talking to finish)")

        # 3. Keep recording until there's SILENCE_SECONDS of quiet in a row.
        blocks = [block]
        quiet = 0.0
        while (
            quiet < SILENCE_SECONDS and len(blocks) * BLOCK_SECONDS < MAX_RECORD_SECONDS
        ):
            block = read_block()
            blocks.append(block)
            quiet = quiet + BLOCK_SECONDS if loudness(block) <= threshold else 0.0

    # 4. Package the samples as a WAV file in memory.
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)  # int16 = 2 bytes per sample
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(np.concatenate(blocks).tobytes())
    return buffer.getvalue()


async def transcribe(wav: bytes) -> str:
    """Send the recording to OpenAI and get back the text."""
    async with AsyncOpenAI() as client:
        transcript = await client.audio.transcriptions.create(
            model=TRANSCRIBE_MODEL, file=("task.wav", wav, "audio/wav")
        )
    text = transcript.text.strip()
    if not text:
        raise VoiceInputEnded("Couldn't make out any words. Try again.")
    return text


async def run_in_daemon_thread[T](fn: Callable[..., T], *args: object) -> T:
    """Run a blocking function in a background thread without blocking the loop.

    Like asyncio.to_thread, but the thread is a daemon: if the script has to quit
    (say the station is down) while input() is still waiting, it can exit at once
    instead of hanging until you press Enter.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[T] = loop.create_future()

    def deliver(set_outcome: Callable[[object], None], outcome: object) -> None:
        if not future.done():  # the caller may have given up already
            set_outcome(outcome)

    def worker() -> None:
        try:
            result = fn(*args)
        except Exception as error:
            loop.call_soon_threadsafe(deliver, future.set_exception, error)
        except BaseException:  # e.g. Ctrl+C reaching the thread: treat as cancel
            loop.call_soon_threadsafe(
                deliver, future.set_exception, VoiceInputEnded("Cancelled.")
            )
        else:
            loop.call_soon_threadsafe(deliver, future.set_result, result)

    threading.Thread(target=worker, daemon=True).start()
    return await future


async def task_from_voice() -> str:
    """Record, transcribe, and ask you to confirm before anything moves."""
    while True:
        wav = await run_in_daemon_thread(record_until_silence)
        print("Transcribing…")
        text = await transcribe(wav)
        print(f'Heard: "{text}"')
        prompt = "Run this task? [Y]es / [n]o / [r]e-record: "
        answer = (await run_in_daemon_thread(input, prompt)).strip().lower()
        if answer in ("", "y", "yes"):
            return text
        if answer in ("n", "no"):
            raise VoiceInputEnded("Cancelled.")
        # Anything else (like "r") records again.


# ---------------------------------------------------------------------------
# Your tools: add your own tools here.
# ---------------------------------------------------------------------------


class MyRobotTools(AgentRobotTools):
    """The robot tools the model can call, plus one example tool of your own.

    To add a tool:
      1. Describe it in `tools` (a name, a description and a JSON schema).
      2. Handle it in `run_my_tool`.
      3. Add its name to MY_TOOLS.
    """

    MY_TOOLS = frozenset({"log_message"})

    @property
    def tools(self) -> list[RobotToolSpec]:
        # Everything the parent class offers, plus our own tools.
        return [
            *super().tools,
            RobotToolSpec(
                name="log_message",
                description="Print a short message for the human watching the run.",
                parameters_schema={
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "required": ["message"],
                    "additionalProperties": False,
                },
            ),
        ]

    async def run_my_tool(self, call: RobotToolCall) -> RobotToolResult:
        """Run one of our own tools. These run on your computer, not on the robot."""
        if call.name == "log_message":
            arguments = call.arguments if isinstance(call.arguments, dict) else {}
            message = str(arguments.get("message", ""))
            print(f"[robot says] {message}")
            return RobotToolResult(call, "logged", is_error=False, data="logged")
        raise ValueError(f"No handler for {call.name}")

    async def fill_orientations(self, call: RobotToolCall) -> RobotToolCall:
        """Give position-only targets in an action_sequence a reachable orientation.

        The station needs a full orientation for every pose, but the 5-joint arm
        can't reach every position at every orientation. So for each target with
        only position_mm, ask preview_pose (which runs the solver without moving)
        for the orientation it would choose, and copy it in. Same turn, no extra
        model round trip. Targets the model gave an orientation are left alone.
        """
        if not isinstance(call.arguments, dict):
            return call
        arguments = copy.deepcopy(call.arguments)

        # Find every target dict missing an orientation: step goals and waypoints.
        targets: list[dict] = []
        for step in arguments.get("steps", []):
            if not isinstance(step, dict):
                continue
            for target in [step.get("goal")] + [
                waypoint.get("at")
                for waypoint in step.get("waypoints", [])
                if isinstance(waypoint, dict)
            ]:
                if (
                    isinstance(target, dict)
                    and "position_mm" in target
                    and "orientation" not in target
                ):
                    targets.append(target)
        if not targets:
            return call

        # One preview for all of them. Previews never move the arm, so no
        # revision check is needed.
        preview = RobotToolCall(
            f"{call.call_id}-orientations",
            "preview_pose",
            {"poses": [{"pose": {"position_mm": t["position_mm"]}} for t in targets]},
        )
        [result] = await super().execute([preview])
        answers = (
            result.data.get("results", []) if isinstance(result.data, dict) else []
        )
        for target, answer in zip(targets, answers, strict=False):
            try:
                pose = answer["answer"]["projection"]["outcome"]["pose"]
                target["orientation"] = {"quaternion": pose["quaternion"]}
            except (KeyError, TypeError):
                # No projection (unreachable): leave it, the station will
                # explain the problem to the model.
                pass
        return replace(call, arguments=arguments)

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        # Fill in orientations the model left out (see fill_orientations).
        calls = [
            await self.fill_orientations(call)
            if call.name == "action_sequence"
            else call
            for call in calls
        ]

        # If `finish` is in the batch, let the parent class handle it: it
        # rejects a batch where finish isn't called alone.
        if any(call.name == "finish" for call in calls):
            mine = []
        else:
            mine = [i for i, call in enumerate(calls) if call.name in self.MY_TOOLS]

        # Run our own tools first.
        results: dict[int, RobotToolResult] = {}
        for i in mine:
            results[i] = await self.run_my_tool(calls[i])

        # Send everything else to the parent class. It refuses the batch if the
        # arm moved since the model last looked (the "stale revision" check).
        rest = [i for i in range(len(calls)) if i not in results]
        if rest:
            rest_results = await super().execute(
                [calls[i] for i in rest],
                wrap,
                expected_revision=expected_revision,
                expected_revisions=expected_revisions,
            )
            results.update(zip(rest, rest_results, strict=True))

        # Return results in the same order the model asked for them.
        return [results[i] for i in range(len(calls))]


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


async def agent_loop(
    robot: MyRobotTools,
    task: str,
    instructions: str,
    first_observation: ModelObservation[ResponseInputItemParam] | None = None,
) -> None:
    # The adapter converts between our tools and OpenAI's message format.
    robot_tools = OpenAIRobotTools(robot)

    # Messages to send this turn. OpenAI stores everything earlier, so we
    # send only what's new and link to the previous response.
    pending: list[ResponseInputItemParam] = [{"role": "user", "content": task}]
    previous_response_id: str | None = None
    prompt_cache_key = f"my-agent-{uuid4()}"  # one key per run, see THINK below

    # The arm "revision" the model's current view is based on. None means
    # "we have no up-to-date view, take a new one".
    revisions: Mapping[str, int] | None = None

    # A look taken before the loop started (while you were speaking) saves a
    # camera round trip on turn 1. If the arm moved since, step 1 below sees
    # the revision changed and looks again.
    if first_observation is not None:
        pending.append(first_observation.message)
        revisions = first_observation.revisions

    async with AsyncOpenAI() as client:
        for turn in range(1, MAX_TURNS + 1):
            print(f"--- turn {turn} ---")

            # 1. LOOK: only when the arm may have changed since the last look.
            if revisions is None or await robot.observation_is_stale(revisions):
                observation = await robot_tools.observe(wait_for_recovery=True)
                pending.append(observation.message)
                revisions = observation.revisions

            # 2. THINK: ask the model what to do next.
            response = await client.responses.create(
                model=MODEL,
                instructions=instructions,
                tools=robot_tools.tools,
                input=pending,
                previous_response_id=previous_response_id,
                store=True,
                # Same key every turn of this run, so OpenAI can reuse the
                # already-processed start of the conversation (faster replies).
                prompt_cache_key=prompt_cache_key,
            )
            previous_response_id = response.id
            if response.output_text:
                print(f"[model] {response.output_text}")

            # 3. ACT: run the model's tool calls. Their results become the
            #    next turn's input.
            step = await robot_tools.execute(
                response, expected_revisions=revisions, include_model_output=False
            )
            pending = step.messages
            for result in step.results:
                if result.is_error:
                    # Show why it failed, trimmed to keep the log readable.
                    reason = " ".join(result.text.split())[:300]
                    print(f"[tool] {result.call.name}: error: {reason}")
                else:
                    print(f"[tool] {result.call.name}: ok")

            # 4. CHECK: should we stop?
            if robot.finish_reason is not None:
                print(f"Finished: {robot.finish_reason}")
                return
            if must_stop_after_tools(step.results):
                print("Stopped: a fault or uncertain outcome. Check the arm.")
                return
            if not step.results:
                print("Stopped: the model replied without calling any tools.")
                return

            # Decide whether next turn needs a fresh look (None = look again).
            revisions = next_observation_revisions(revisions, step.results)

        print(f"Stopped: reached MAX_TURNS ({MAX_TURNS}).")


# ---------------------------------------------------------------------------
# Setup: connect, take control, enable the arm, run the loop.
# ---------------------------------------------------------------------------


async def main(task: str | None, voice: bool) -> None:
    load_environment()  # reads OPENAI_API_KEY and others from .env

    # With --voice, start listening in the background right away. Meanwhile,
    # the code below gets the robot ready, so both finish at about the same time.
    voice_task = asyncio.create_task(task_from_voice()) if voice else None
    started = time.monotonic()
    try:
        await run_robot(task, voice_task, started)
    except VoiceInputEnded as reason:
        raise SystemExit(str(reason)) from None  # the lease is already released here
    finally:
        if voice_task is not None and not voice_task.done():
            voice_task.cancel()  # setup failed: stop waiting for your voice


async def run_robot(
    task: str | None,
    voice_task: asyncio.Task[str] | None,
    started: float,
) -> None:
    """Connect, take control, enable the arm, take a first look, run the loop."""
    async with StationClient() as station:  # HEBBIAN_STATION_URL or the local default
        arm_name = await station.resolve_arm_name(None)  # the station's only arm

        # A lease gives this script exclusive control of the station until the
        # `async with` block ends. With --voice the task isn't known yet, so
        # the lease gets a generic label.
        async with station.holding_lease(
            task or "voice command", required_cameras=REQUIRED_CAMERAS
        ) as lease:
            robot = MyRobotTools(
                station,
                lease,
                arm_name,
                REQUIRED_CAMERAS,
                optional_cameras=OPTIONAL_CAMERAS,
            )
            # Hide raw joint moves so the model works in Cartesian poses.
            robot = robot.map_tools(filter_sequence_actions(lambda a: a != "joints"))

            # Add the robot's own description (limits, cameras and so on).
            instructions = (
                INSTRUCTIONS + " Robot context: " + json.dumps(await robot.context())
            )

            # Turn the motors on if they aren't already holding position.
            arm = station.arm(arm_name)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise SystemExit(f"Could not enable the arm: {enabled}")

            # Take the first look now, so turn 1 doesn't have to wait for cameras.
            robot_tools = OpenAIRobotTools(robot)
            observation = await robot_tools.observe(wait_for_recovery=True)
            ready_after = time.monotonic() - started

            if voice_task is not None:
                # Wait for you to finish, retaking the look every few seconds so
                # the model doesn't get images from before you started talking.
                while not voice_task.done():
                    await asyncio.wait(
                        {voice_task}, timeout=OBSERVATION_REFRESH_SECONDS
                    )
                    if not voice_task.done():
                        observation = await robot_tools.observe(wait_for_recovery=True)
                task = voice_task.result()  # raises VoiceInputEnded if you cancelled
                waited = time.monotonic() - started - ready_after
                print(
                    f"Robot was ready after {ready_after:.1f}s; then waited {waited:.1f}s for you."
                )
            assert task is not None  # argparse guarantees a typed task without --voice

            await agent_loop(robot, task, instructions, first_observation=observation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a robot agent on one task.")
    parser.add_argument("task", nargs="?", help='the task, e.g. "Wave hello"')
    parser.add_argument(
        "--voice", action="store_true", help="speak the task into your microphone"
    )
    args = parser.parse_args()
    # Exactly one way of giving the task: typed or spoken.
    if (args.task is None) == (not args.voice):
        parser.error('give a task like "Wave hello" or use --voice (not both)')
    asyncio.run(main(args.task, args.voice))
