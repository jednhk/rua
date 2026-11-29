# Proactive SO-101 Assembly Assistant (Iteration 1)

A toggleable (`ON` / `OFF`) proactive watcher for assembling an SO-101 arm.
When toggled **ON**, it periodically grabs camera snapshots from a running RUA
station, asks a vision-language model (VLM) whether you have started tinkering
with the current build step, and tracks the full fetch → hold-for-hand →
handover cycle.

> **Dry-run safety (Iteration 1):** The assistant runs in `--dry-run` mode by
> default and **never enables or moves the physical arm**. Passing
> `--no-dry-run` raises `NotImplementedError` until Iteration 2 wires
> `RobotTools` pick and handover motions.

## Prerequisites

1. A running RUA station (default `http://127.0.0.1:8792`) with at least one
   camera streaming.
2. A VLM API key in your environment or `.env` file:
   - `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) for `--provider gemini` (default: `gemini-2.5-flash`)
   - `ANTHROPIC_API_KEY` for `--provider anthropic` (default: `claude-haiku-4-5`)
   - `OPENAI_API_KEY` for `--provider openai` (default: `gpt-4.1-mini`)

## Run

From the repository root:

```sh
uv run --directory examples/python python -m proactive_assistant \
  --provider gemini \
  --station-url http://127.0.0.1:8792
```

### Common flags

| Flag | Default | Description |
| --- | --- | --- |
| `--station-url` | `http://127.0.0.1:8792` | RUA station URL |
| `--cameras` | auto-discover | Comma-separated camera names (e.g. `wrist,overhead`) |
| `--provider` | `gemini` | `gemini`, `anthropic`, or `openai` |
| `--model` | provider default | Override the VLM model ID |
| `--interval` | `3.0` | Seconds between watcher checks |
| `--min-confidence` | `0.65` | Minimum VLM confidence (`0.0`–`1.0`) required to trigger an action |
| `--manifest` | `so101_subset.json` | Optional path to a custom assembly manifest JSON |
| `--port` | `8794` | Port for the local ON/OFF web control panel |
| `--dry-run` / `--no-dry-run` | `--dry-run` | Dry-run mode logs intended robot actions without moving hardware |

Press `Ctrl-C` to shut down cleanly.

## Web ON / OFF Control Panel

While running, open **`http://127.0.0.1:8794/`** in a browser:

- **Big ON / OFF button (`POST /api/toggle`):** Starts the assistant in `OFF`
  mode so nothing runs until you toggle it `ON`. Toggling `OFF` pauses VLM
  checks immediately.
- **Live status (`GET /api/status`):** Shows the current phase (`off`,
  `watching`, `fetching`, `holding_for_hand`, `handing_over`), active step,
  next needed item, held item, completed steps, and the last VLM decision with
  its confidence and reason.
- **Skip step (`POST /api/skip`):** Advances to the next step manually.
- **Reset (`POST /api/reset`):** Resets the session back to Step 1 in `OFF`
  mode.

In `--dry-run` mode:
- Detecting tinkering triggers `[DRY-RUN] Would fetch '<item>' and hold ready for human`
  and transitions immediately to `holding_for_hand` so the VLM starts watching
  for your outstretched hand.
- Detecting an outstretched hand triggers
  `[DRY-RUN] Detected outstretched hand — would hand over '<item>' and release`,
  advances to the next step, and returns to `watching`.

## Customizing `so101_subset.json`

The bundled [`so101_subset.json`](so101_subset.json) defines a focused 5-step
SO-101 assembly subset. Edit it directly—or copy it and pass
`--manifest path/to/my_steps.json`—to match the exact parts laid out on your
desk. Each step entry includes:

- `id` / `order` / `title`: step identifier and display label
- `needed_item`: the next part the robot should fetch when you start this step
- `tinkering_cues`: visual clues that tell the VLM you have begun working on this step
- `completion_cues`: visual clues that tell the VLM this step is complete
- `staging_hint`: where the part sits on the desk for pickup
