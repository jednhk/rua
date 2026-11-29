"""The agent: one model turn (or a few) per event, calling skills through the router.

Runs on its own thread with its own asyncio loop, so the camera loop never
waits for the model. Each event (a gesture, or a typed task) becomes a user
message, with any images attached; the model may call tools for up to
`max_rounds` rounds, and its final text is the reply. The conversation carries
over between events (stored responses), so the model remembers what it did.

The router is passed to RUA's own OpenAI adapter, which only needs `tools`,
`observe` and `execute`. The model is never inside a keepalive or control
path: skills do all motion and checking themselves.
"""

import asyncio
import base64
import threading
from collections.abc import Callable

from point_and_pick.skills.events import AgentEvent, EventQueue
from point_and_pick.skills.router import SkillRouter

DEFAULT_MODEL = "gpt-6-luna"
MAX_ROUNDS = 12
"""Enough for list, look (dry run + move) and pick (dry run + move) with a retry;
six ran out on the way to a pick in the simulator."""

INSTRUCTIONS = """\
You decide what a robot arm next to a person at a desk should do, and you act
only through the tools given. Events arrive when the person gestures or types
a request:
- gesture "pointing": the person pointed; pointed_at names the item, if known.
- gesture "hand_held_out": the person is holding a hand out steadily. Look at
  the hand close-up: its shape says what they expect. An empty open palm facing
  up asks to be given something small or flat; a curved grip is shaped for a
  bottle or cup about that wide; a hand holding something offers it to be taken.
  Use the scene context (what they pointed at or asked about, what they seem to
  be doing) to choose which item, or "none" if nothing fits.
- type "task": a typed request.

Rules:
- Use context_get when you need the current state of the table.
- Each request starts with the arm at the survey pose (high, camera tilted
  down). To find something without picking it, call find_item; it turns the
  base using the workspace survey (the picks do this themselves). For "what's
  on the table?", call observe_workspace (it sweeps the front half).
- Call the chosen top/side pick skill directly once with the target and grip
  settings. It owns target geometry, grasp approach and execution internally with
  immutable settings. Do not call locate first for a pick or supply dry_run
  or plan_id. Turn skills still use dry_run=true, then false with plan_id.
  locate only detects and returns a box; it never starts PD or moves the arm.
  Do not centre the camera or move to a watch pose before picking. No separate
  pose-check call is needed; joint solving and motion protection remain internal.
  Never search the phone after wrist acquisition.
- Never move the arm toward the person. Handing to or taking from a person is a
  decision only for now: say what you would do. Putting a held object down on
  the table or in something is available (the drops below); offer it.
- The picks find the object themselves (observe pose, current view, then the
  shared context, surveying if needed): call the pick directly, without
  find_item first. Use find_item only to look without picking.
- To pick something up, choose the tool from what it is and what is around it
  (look at the wrist image and context_get): track_n_pick_top for low or small
  things the fingers can close on from above (blocks, balls, a mouse);
  track_n_pick_side for tall upright things (bottles, cans, cups), with
  grip_height_mm on the body, below any neck or lid. The fixed jaw doesn't open
  and comes down right beside the object: leave fixed_jaw unset (it keeps the
  wrist camera on top) unless a tall neighbour is close to one side; then set
  it to the side with clear space. Decline, and say why, if the gripper can't
  take it: wider than about 60 mm where it would be held, too heavy, fragile,
  liquid that could spill, or boxed in on both sides.
  width_at_least_mm means the view couldn't measure the width: judge the size
  from the images and context_get instead, not from that number.
- To put down what is held, name where: track_n_drop_top lowers it from above
  (onto the table, a mat, into an open box); track_n_drop_side keeps the
  fingers near level (reaching over a rim or in from the side). Both find the
  target themselves and need something held; drop_height_mm is the release
  height above the target's top (default 40). Target "table" (or ground,
  platform, desk) needs no finding: it is the spot straight ahead of the view;
  give angle_deg to put it to one side ("on the table to the left": +60).
- If the item is in context_get but not in the wrist view, use look_at on it
  (when offered) before picking; else overview_n_turn towards its side.
- After a pick reports stage_reached lifted, the arm is still gripping 6 cm
  up; probably_holding and the wrist image say whether the object came with
  it. Say which, and offer to put it down (track_n_drop_top/side).
- If a result is an error, stop this request and report it. Never retry
  automatically. A protective halt requires inspection before continuing.
- End every event with one short sentence: what you decided or did.
"""


class AgentLoop:
    def __init__(
        self,
        router: SkillRouter,
        model: str = DEFAULT_MODEL,
        instructions: str = INSTRUCTIONS,
        on_reply: Callable[[str], None] = print,
        max_rounds: int = MAX_ROUNDS,
        log: Callable[[str], None] = print,
    ) -> None:
        self.router = router
        self.model = model
        self.instructions = instructions
        self.on_reply = on_reply
        self.max_rounds = max_rounds
        self.log = log
        self._previous: str | None = None
        self._stop = threading.Event()

    async def handle(self, event: AgentEvent) -> str:
        """Run the model on one event until it stops calling tools."""
        from openai import AsyncOpenAI

        from hebbian_rua.client.llm.openai import OpenAIRobotTools

        adapter = OpenAIRobotTools(self.router)  # type: ignore[arg-type]
        revisions = {}
        state_text = ""
        if self.router.robot is not None:
            observation = await self.router.observe()
            revisions = dict(observation.revisions)
            state_text = observation.text
        pending: list = [_event_message(event)]
        if state_text:
            pending.insert(
                0,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Current robot state (locally read data):\n"
                            + state_text,
                        }
                    ],
                },
            )
        async with AsyncOpenAI() as client:
            for _ in range(self.max_rounds):
                response = await client.responses.create(
                    model=self.model,
                    instructions=self.instructions,
                    tools=adapter.tools,
                    input=pending,
                    previous_response_id=self._previous,
                    store=True,
                )
                self._previous = response.id
                turn = await adapter.execute(
                    response, expected_revisions=revisions, include_model_output=False
                )
                if not turn.results:
                    return response.output_text.strip()
                for result in turn.results:
                    flag = (
                        "HALT " if result.halt else "ERROR " if result.is_error else ""
                    )
                    self.log(
                        f"  result {result.call.name} => {flag}{result.text[:300]}"
                    )
                if turn.should_stop:
                    await self._close_turn(
                        client,
                        adapter,
                        turn.messages,
                        "A call halted the arm: "
                        "stop. Say in one sentence what happened.",
                    )
                    return "Stopped: a call halted. Inspect the arm before continuing."
                if any(result.is_error for result in turn.results):
                    return await self._close_turn(
                        client,
                        adapter,
                        turn.messages,
                        "The action failed. Do not retry or call any tools. Briefly report the failure.",
                    )
                pending = turn.messages
            # Out of rounds: hand back the last results first. A conversation
            # left on unanswered tool calls makes the next request fail (seen:
            # "No tool output found for function call").
            summary = await self._close_turn(
                client,
                adapter,
                pending,
                "Out of tool rounds for this request: "
                "don't call tools. Say in one sentence where things stand.",
            )
        return f"Stopped after {self.max_rounds} tool rounds: {summary}"

    async def _close_turn(
        self, client: object, adapter: object, outputs: list, note: str
    ) -> str:
        """Send pending tool outputs with a closing note, tools off; the reply."""
        response = await client.responses.create(  # type: ignore[attr-defined]
            model=self.model,
            instructions=self.instructions,
            tools=adapter.tools,  # type: ignore[attr-defined]
            tool_choice="none",
            input=[*outputs, {"role": "user", "content": note}],
            previous_response_id=self._previous,
            store=True,
        )
        self._previous = response.id
        return response.output_text.strip()

    def start(self, events: EventQueue) -> threading.Thread:
        """Handle events on a background thread until `stop`."""
        thread = threading.Thread(
            target=lambda: asyncio.run(self._serve(events)), daemon=True, name="agent"
        )
        thread.start()
        return thread

    def stop(self) -> None:
        self._stop.set()

    async def _serve(self, events: EventQueue) -> None:
        while not self._stop.is_set():
            event = await asyncio.to_thread(events.get, 0.5)
            if event is None:
                continue
            self.log(f"Agent: handling {event.kind} {event.data.get('gesture', '')}")
            try:
                reply = await self.handle(event)
            except Exception as error:  # keep serving; report the failure
                reply = f"(agent failed: {type(error).__name__}: {error})"
            self.on_reply(reply)


def _event_message(event: AgentEvent) -> dict:
    content: list[dict] = [{"type": "input_text", "text": event.text()}]
    for name, jpeg in event.images.items():
        content.append({"type": "input_text", "text": f"Image: {name}"})
        content.append(
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64,"
                + base64.standard_b64encode(jpeg).decode(),
                "detail": "auto",
            }
        )
    return {"role": "user", "content": content}
