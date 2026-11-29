# RUA Voice Assistant (LiveKit + Gemini Live + Astra)

Real-time voice-to-voice assistant for controlling one or more SO-101 robot arms via RUA.

## Architecture

- **Voice Orchestrator (`voice_agent.py`):** Runs on LiveKit Agents with **Gemini Live** (`gemini-3.8-live`) for low-latency speech-to-speech chat.
  - Pure questions ("What is 1 + 1?") are answered directly by voice without touching any arm.
  - Visual questions ("How do I build this?") call `observe_cameras`, fetching fresh JPEG(s) from RUA station camera(s) with **no control lease and no motion** and answering via Gemini Vision (`gemini-4-argon`).
  - Physical tasks ("Pick up the block and move it left") call `command_arm`, dispatching an asynchronous **GPT-6.2 Astra + RUA `RobotTools`** run on the target arm and announcing the result by voice when finished.
  - Safety ("Stop!") calls `stop_arm` for an immediate lease-free hardware stop and Astra cancellation.
- **Web Dashboard (`web_server.py` + `static/index.html`):** Standalone browser console at `http://127.0.0.1:8796/` showing:
  - Live MJPEG camera stream(s) across all connected arms
  - All configured arm cards (ready for 1 or 2+ arms) with live mode, tool XYZ, joints, gripper bar, Astra plan progress, and Enable/Disable/Stop/Run controls
  - Live SSE stream of voice transcripts, Gemini tool calls, and Astra step-by-step actions
  - LiveKit **Tune In (Voice)** / **Mute Mic** controls and an emergency **STOP ALL** button

## Prerequisites

1. A running RUA station (`http://127.0.0.1:8792`) with your SO-101 arm and camera(s).
2. Credentials in the repository root `.env`:
   - `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
   - `GEMINI_API_KEY` (for Gemini Live voice + camera vision)
   - `OPENAI_API_KEY` (for `gpt-6.2-astra` arm control)

## Run

```sh
uv sync --directory examples/applications/voice-assistant
uv run --directory examples/applications/voice-assistant python -m voice_assistant
```

Open `http://127.0.0.1:8796/` and click **Tune In (Voice)**.

### Connecting a Second Arm

- **Same station (bimanual):** If the RUA station serves multiple arms (e.g., `left` and `right`), both are auto-discovered.
- **Two separate stations:** Copy [`arms.example.json`](arms.example.json), update the station URLs/cameras, and run:

```sh
uv run --directory examples/applications/voice-assistant python -m voice_assistant --config arms.json
```
