# Real-Time Multimodal Voice Agent

**Author:** Rakesh Krushna Joshi (25M2026), IIT Bombay

A streaming video-to-speech pipeline that combines live webcam video and microphone audio into a conversational AI agent. The system watches what you show on camera, listens to your questions, and responds with natural speech - all with sub-500ms latency from the moment you stop talking to the first audio byte you hear back (TTFAB). Voice-based barge-in lets you interrupt the agent mid-sentence just by talking.

---

## Table of Contents

1. [Quick Demo Guide (For Judges)](#quick-demo-guide-for-judges)
2. [API Keys Required](#api-keys-required)
3. [System Architecture](#system-architecture)
4. [Measured Performance](#measured-performance)
5. [Setup Instructions](#setup-instructions)
6. [Docker Setup](#docker-setup)
7. [How to Test Each Feature](#how-to-test-each-feature)
8. [Design Decisions](#design-decisions)
9. [Project Structure](#project-structure)
10. [Configuration Reference](#configuration-reference)
11. [Profiling and Metrics](#profiling-and-metrics)
12. [Evaluation Criteria Mapping](#evaluation-criteria-mapping)
13. [TTFAB Optimization History](#ttfab-optimization-history)

---

## Quick Demo Guide (For Judges)

If you want to get the agent running and test it as quickly as possible:

### Step 1 - Get a free Groq API key

Go to [https://console.groq.com](https://console.groq.com), sign up (free), and create an API key from the dashboard. No credit card needed. The free tier allows 30 requests/minute which is more than enough for a demo.

### Step 2 - Clone and run

```bash
git clone <repo-url>
cd multimodal-voice-agent

# create a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# set your API key
cp .env.example .env
# open .env in any text editor and paste your Groq key:
#   GROQ_API_KEY=gsk_your_key_here
#   VLM_BACKEND=groq

# run the server
python main.py
```

### Step 3 - Open in browser

Open **http://localhost:8000** in **Google Chrome** (recommended for echo cancellation). Allow camera and microphone access when prompted. Click **Start Session** and start talking.

### What to try

- **Basic conversation:** Ask "What do you see?" while showing an object to the camera. The agent will describe what it sees and respond with voice.
- **Multi-turn context:** Ask follow-up questions - the agent maintains conversation history (last 6 turns).
- **Barge-in test:** While the agent is speaking, start talking. The agent will immediately stop its response and listen to you. Watch the console for barge-in cancel latency (<1ms).
- **TTFAB measurement:** After each turn, the browser UI shows the measured TTFAB in the "Pipeline Metrics" panel. Target is under 500ms.
- **Latency dashboard:** Open another terminal and run `curl http://localhost:8000/health` to see per-stage latency breakdowns.

### What to look for in the console

The server prints detailed logs for every pipeline stage:

```
[VAD] speech_start
[VAD] speech_end (1.2s of speech collected)
[ASR] trimmed audio: 1.2s → 0.9s (saved 0.3s of silence)
[ASR] transcription in 234ms: "what do you see on camera"
[VLM] first token in 148ms
[VLM] full response in 203ms: "I can see you holding a blue pen..."
[TTS:silero] first chunk in 89ms
[PIPELINE] TTFAB = 412ms
[BARGE-IN] cancelled in 0.8ms        ← (only if you interrupted)
```

When a WebSocket client disconnects, a full profiling summary (median, p95, min, max for every stage) prints to the console.

---

## API Keys Required

This project uses **one API key**: a Groq API key (free tier).

| Service | Purpose | Free Tier? | How to Get |
|---------|---------|-----------|------------|
| **Groq** | ASR (Whisper) + VLM (Qwen vision model) | Yes - 30 req/min | [console.groq.com](https://console.groq.com) → Sign up → API Keys → Create |

No other API keys are needed. TTS (Silero) and VAD (Silero) run entirely locally using PyTorch - no API calls, no account needed.

**Optional fallback:** If you also set `GEMINI_API_KEY` in `.env`, the system can fall back to Google Gemini Flash for VLM inference. This is not required - it exists only as a redundancy measure.

### Setting up the key

Create a `.env` file in the project root (or copy from `.env.example`):

```
GROQ_API_KEY=gsk_your_actual_key_here
VLM_BACKEND=groq
```

The key is loaded from `.env` at startup. It is never logged, never sent anywhere except the Groq API, and `.env` is excluded from version control via `.gitignore`.

---

## System Architecture

```
Browser (webcam + mic)
    │
    ▼  WebSocket (binary: 0x01=audio, 0x02=video)
    │
┌───┴────────────────────────────────────────┐
│              FastAPI Server                 │
│                                            │
│  Audio stream ──► Silero VAD v5            │
│                     │                      │
│                     ▼ (speech_end event)    │
│           ┌─► Audio silence trimmer        │
│           │   (energy-based, strips        │
│           │    leading/trailing silence)    │
│           └─► Groq Whisper API (ASR)       │
│                     │                      │
│  Video frames ──► Visual Buffer            │
│   (keyframe        (rolling deque,         │
│    filtering)       pixel-diff gating)     │
│                     │                      │
│                     ▼                      │
│            Groq VLM (streaming)            │
│           qwen/qwen3.8-27b                │
│              streaming tokens              │
│                     │                      │
│                     ▼                      │
│          Silero TTS v3 (local)             │
│         sentence-level chunking            │
│         ~80-200ms first audio              │
│                     │                      │
│  Barge-In ◄── VAD speech_start event       │
│  Controller    (cancels VLM + TTS)         │
│                     │                      │
└─────────────────────┼──────────────────────┘
                      ▼
              WAV audio chunks to browser
              via Audio() elements
              (Chrome echo-cancels these)
```

### Pipeline Flow (per turn)

1. Browser captures mic audio (16kHz PCM) and webcam frames (640x480 JPEG) and sends them over a single WebSocket connection using a binary protocol (0x01 prefix = audio, 0x02 = video).
2. **Silero VAD** processes audio in 32ms windows. When it detects speech start, it begins accumulating audio. When silence exceeds 600ms, it fires `speech_end`.
3. On `speech_end`, two things happen in parallel:
   - Audio buffer is trimmed (energy-based silence stripping) and sent to **Groq Whisper API** for transcription.
   - The latest keyframe is grabbed from the **Visual Buffer** (which uses pixel-diff gating to keep only meaningfully different frames).
4. The transcript + keyframe are sent to **Groq VLM** (qwen/qwen3.8-27b) for a streaming multimodal response.
5. As VLM tokens stream in, they are grouped into sentences. Each complete sentence is immediately sent to **Silero TTS** for synthesis - the first sentence starts synthesizing while the second is still being generated.
6. TTS audio chunks (WAV format) stream back to the browser and play through `Audio()` elements.
7. If the user starts talking while audio is playing, VAD detects it and triggers **barge-in**: the VLM generation is cancelled, TTS is stopped, and the browser clears its audio queue.

---

## Measured Performance

Profiling session with 7 conversational turns on a standard machine (no GPU):

| Stage | Median | P95 | Notes |
|-------|--------|-----|-------|
| ASR (Groq Whisper) | 245ms | 503ms | With audio trimming (saves ~100-150ms) |
| VLM first token | 149ms | 598ms | First turn slightly higher (cold start) |
| VLM full response | 201ms | 694ms | Capped at 40 tokens for speed |
| TTS first audio (Silero) | 156ms | 218ms | Local PyTorch inference, no network |
| **End-to-end TTFAB** | **366ms** | **771ms** | **Median well under 500ms target** |
| Barge-in cancel | 0.8ms | 1.0ms | Well under 150ms target |

TTFAB = Time from when the user stops speaking to when they hear the first audio byte of the response.

---

## Setup Instructions

### Prerequisites

- Python 3.11 or higher
- A Groq API key (free at [console.groq.com](https://console.groq.com))
- Google Chrome (recommended for best echo cancellation)
- A working webcam and microphone

### Install

```bash
git clone <repo-url>
cd multimodal-voice-agent

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env
```

Edit `.env` and add your Groq API key:

```
GROQ_API_KEY=gsk_your_actual_key_here
VLM_BACKEND=groq
```

### Run

```bash
python main.py
```

The server starts on **http://localhost:8000**. First startup downloads Silero VAD and TTS models (~50MB total) and runs warmup passes - this takes 10-15 seconds. Subsequent starts are faster because models are cached by PyTorch hub.

Open Chrome, navigate to `http://localhost:8000`, allow camera and microphone, and click **Start Session**.

---

## Docker Setup

```bash
cp .env.example .env
# edit .env with your Groq API key

docker-compose up --build
```

Then open `http://localhost:8000` in Chrome. The first build downloads Python packages and model weights. Subsequent builds use Docker layer caching.

The Docker Compose file mounts `./static` as a volume, so frontend changes take effect on browser refresh without rebuilding the container.

---

## How to Test Each Feature

### 1. Voice Activity Detection (Phase 1)

- Start a session and speak. Watch the console for `[VAD] speech_start` and `[VAD] speech_end` logs.
- The browser UI mic indicator turns amber while VAD detects speech.
- Try making short non-speech sounds (clap, cough) - with `MIN_SPEECH_MS=250`, very short bursts are ignored.

### 2. Visual Frame Filtering (Phase 2)

- Point the camera at a static scene and talk. The console shows `[VISUAL] frame rejected (diff=0.02)` - redundant frames are filtered out.
- Move an object in front of the camera. The console shows `[VISUAL] frame accepted (diff=0.15)` - only meaningful visual changes get stored.
- The visual buffer uses Mean Absolute Difference (MAD) on 160x160 downsampled grayscale to decide what constitutes a "new" frame.

### 3. TTFAB Under 500ms (Phase 3)

- After each conversational turn, the browser UI displays the measured TTFAB in the Pipeline Metrics panel on the left sidebar.
- Green number = under 500ms (target met). Red number = over 500ms.
- Run `curl http://localhost:8000/health` for aggregated stats across all turns.
- First turn may be slower (model cold start). Median across a session should be under 500ms.

### 4. Barge-In (Phase 4)

- Wait for the agent to start speaking a long response. While it is speaking, start talking.
- The agent immediately stops speaking. The browser shows "Barge-in: response cancelled" in the chat.
- Watch the console for `[BARGE-IN] cancelled in X.Xms` - should be under 1ms.
- The barge-in controller cancels the VLM generation, TTS synthesis, and browser audio queue simultaneously via `asyncio.gather`.

### 5. Visual Understanding

- Hold up an object (phone, pen, book) to the camera and ask "What do you see?"
- Show different objects across turns - the agent uses fresh keyframes each turn.
- Ask follow-up questions - the conversation history preserves context from previous turns.

---

## Design Decisions

**Pipelined streaming.** VLM tokens feed into TTS sentence-by-sentence. The TTS synthesizer starts speaking the first sentence while the VLM is still generating the second. This overlap between stages is what keeps TTFAB competitive.

**Groq LPU for both ASR and VLM.** Groq's custom LPU hardware delivers first-token latency of 100-200ms for the VLM and around 150-250ms for Whisper transcription. Both run as API calls, keeping the Docker image small and reproducible without GPU dependencies.

**Local Silero TTS instead of network TTS.** The initial implementation used Microsoft edge-tts, which produced high-quality audio but added ~960ms of network latency per utterance. Switching to Silero TTS v3 (a local PyTorch model) reduced TTS latency to ~100-200ms, making sub-500ms TTFAB achievable. Silero reuses the same PyTorch installation already required by Silero VAD.

**Audio trimming before ASR.** VAD speech buffers include padding (configurable SPEECH_PAD_MS) which often results in 4+ seconds of audio for single-word utterances. An energy-based trimmer strips leading and trailing silence before sending to Groq Whisper, cutting ASR time by ~100-150ms.

**Server-side TTS through Audio() elements.** Browser speechSynthesis has lower latency (~50ms) but Chrome's echo cancellation does not work with it - the agent hears and transcribes its own speech, creating a feedback loop. Audio played through HTML Audio() elements is properly echo-cancelled by Chrome, so the microphone stays live for voice-based barge-in without picking up the agent's voice.

**Single keyframe with aggressive compression.** Sending one 256x256 JPEG at quality 30 instead of multiple frames cuts VLM input tokens dramatically. For a conversational agent where the camera view rarely changes mid-utterance, one frame per turn is sufficient.

**Think-tag stripping.** The Qwen vision model sometimes produces `<think>...</think>` reasoning blocks. These are stripped via regex before the response reaches TTS or the browser display - the user only hears and sees the final answer.

---

## Project Structure

```
multimodal-voice-agent/
├── main.py                    # FastAPI server, WebSocket endpoint, /health API
├── config.py                  # All tuneable parameters + .env loader
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container build (python:3.11-slim)
├── docker-compose.yml         # One-command container orchestration
├── .env.example               # Template - copy to .env and add your API key
├── pipeline/
│   ├── vad.py                 # Silero VAD v5 - speech boundary detection
│   ├── asr.py                 # Groq Whisper API + energy-based audio trimming
│   ├── visual_buffer.py       # Keyframe selection with pixel-diff (MAD) gating
│   ├── inference.py           # Groq VLM streaming (qwen/qwen3.8-27b) + think-tag stripping
│   ├── tts.py                 # Silero TTS v3 (primary) + edge-tts (fallback)
│   ├── barge_in.py            # Mid-utterance interruption handler (<1ms cancel)
│   └── orchestrator.py        # Event-driven pipeline coordinator
├── profiling/
│   └── metrics.py             # Latency tracker (median/p95/p99/min/max per stage)
├── static/
│   └── index.html             # Browser client (WebSocket, webcam, mic, audio playback)
└── report/
    └── report.md              # Detailed write-up of approach, results, and challenges
```

---

## Configuration Reference

All tuneable parameters live in `config.py`. The most important ones:

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `GROQ_API_KEY` | (from .env) | Your Groq API key - the only key needed |
| `VLM_BACKEND` | `groq` | VLM provider: `groq` (primary) or `gemini` (fallback) |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Vision-language model on Groq |
| `VAD_THRESHOLD` | 0.45 | Silero confidence cutoff for speech detection |
| `MIN_SILENCE_MS` | 600 | Silence duration (ms) to finalize an utterance |
| `MIN_SPEECH_MS` | 250 | Minimum speech duration to process (filters noise) |
| `SPEECH_PAD_MS` | 300 | Padding around detected speech boundaries |
| `MAX_KEYFRAMES` | 1 | Frames sent to VLM per turn |
| `TARGET_FRAME_SIZE` | 256x256 | Frame resize before JPEG compression |
| `JPEG_QUALITY` | 30 | JPEG compression level (lower = smaller payload) |
| `MAX_OUTPUT_TOKENS` | 40 | VLM response length cap (shorter = faster TTFAB) |
| `TTS_BACKEND` | `silero` | `silero` for local TTS, `edge` for network TTS |
| `SILERO_SPEAKER` | `en_0` | Silero v3 speaker ID (en_0 through en_117) |
| `BARGE_IN_CANCEL_TIMEOUT_MS` | 150 | Maximum cancellation latency budget |

---

## Profiling and Metrics

### Console output

Latency stats print to the console after each turn and when a client disconnects. Example:

```
========== LATENCY REPORT ==========
asr_transcription:  median=245ms  p95=503ms  min=132ms  max=612ms  (n=7)
vlm_ttfab:          median=149ms  p95=598ms  min=98ms   max=687ms  (n=7)
vlm_inference:      median=201ms  p95=694ms  min=145ms  max=801ms  (n=7)
tts_first_chunk:    median=156ms  p95=218ms  min=78ms   max=234ms  (n=7)
pipeline_ttfab:     median=366ms  p95=771ms  min=298ms  max=890ms  (n=7)
barge_in_cancel:    median=0.8ms  p95=1.0ms  min=0.6ms  max=1.1ms  (n=3)
=====================================
```

### Health endpoint

```bash
curl http://localhost:8000/health
```

Returns a JSON summary of all tracked metrics with the same statistics.

---

## Evaluation Criteria Mapping

| Phase | Points | What Was Implemented | How to Verify |
|-------|--------|---------------------|---------------|
| **Phase 1:** Streaming + VAD | 15 | WebSocket binary protocol (0x01 audio, 0x02 video), Silero VAD v5 with configurable thresholds | Watch console logs for `[VAD]` events; browser mic indicator changes |
| **Phase 2:** Visual Filtering | 15 | Mean Absolute Difference (MAD) keyframe gating on 160x160 downsampled grayscale, rolling deque buffer | Move objects in front of camera - console shows accept/reject decisions with diff scores |
| **Phase 3:** Pipelined TTFAB | 25 | Streaming VLM tokens → sentence-chunked Silero TTS, parallel ASR+keyframe grab, audio trimming | Browser shows TTFAB per turn; `curl /health` for aggregates; median 366ms |
| **Phase 4:** Barge-In | 15 | Concurrent cancel flags on VLM + TTS + browser audio queue, voice-triggered detection | Interrupt the agent mid-sentence; console shows cancel latency; 0.8ms measured |
| **Architecture** | 15 | Async event-driven design with decoupled queues, clean component separation, no shared mutable state | Read `pipeline/orchestrator.py` - each component is independently testable |
| **Code Quality** | 15 | This README, Dockerfile, profiling metrics, `.env.example`, report, clean project structure | Clone, follow Quick Demo Guide, everything works from a single `python main.py` |

---

## TTFAB Optimization History

Starting from a naive implementation and iterating toward sub-500ms:

| Change | TTFAB | Improvement |
|--------|-------|-------------|
| Initial pipeline (Gemini + local whisper-base) | ~5000ms | baseline |
| Switch VLM to Groq LPU | ~2100ms | -2900ms |
| Reduce to 1 keyframe, 256x256, JPEG q30 | ~1800ms | -300ms |
| Lower MAX_OUTPUT_TOKENS to 50 (then 40) | ~1350ms | -450ms |
| Switch ASR to Groq Whisper API | ~1100ms | -250ms |
| Replace edge-tts with local Silero TTS v3 | ~400ms | -700ms |
| Add energy-based silence trimming before ASR | **~366ms** | -34ms |

The single biggest win was replacing network-based TTS (edge-tts, ~960ms) with local Silero TTS (~156ms). The second biggest was moving from local Whisper to Groq's hosted Whisper API, which runs on their LPU hardware.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'omegaconf'` | Run `pip install omegaconf` - it is a dependency of Silero TTS |
| WebSocket 404 error | Make sure you activated the virtual environment (`source venv/bin/activate`) |
| First turn slow (~2s TTFAB) | Normal - Silero TTS has a cold start on first synthesis. Subsequent turns will be faster |
| No audio playback | Make sure you are using Chrome. Other browsers may not echo-cancel properly |
| `GROQ_API_KEY not set` error | Create a `.env` file with your key (see [API Keys Required](#api-keys-required)) |
| Camera/mic permission denied | Click the lock icon in Chrome's address bar and allow camera + microphone |

---

## Technology Stack

| Component | Technology | Runs Where |
|-----------|-----------|------------|
| Web Server | FastAPI + Uvicorn | Server (local) |
| Voice Activity Detection | Silero VAD v5 | Server (local PyTorch) |
| Speech-to-Text | Groq Whisper Large v3 Turbo | Groq Cloud API |
| Vision-Language Model | Groq qwen/qwen3.8-27b | Groq Cloud API |
| Text-to-Speech | Silero TTS v3 | Server (local PyTorch) |
| Audio Streaming | WebSocket binary protocol | Browser ↔ Server |
| Video Streaming | WebSocket binary (JPEG) | Browser → Server |
| Frontend | Vanilla HTML/CSS/JS | Browser |
| Containerization | Docker + Docker Compose | Local |
