# VerbaLive — Real-Time Streaming Web App

A real-time streaming speech-to-text web application built with **FastAPI**, **WebSockets**, **AudioWorklet**, **Silero VAD**, and **Whisper Large v3**, supporting both:
- **Local inference** via `faster-whisper` (CTranslate2, auto CUDA GPU / CPU INT8)
- **Cloud OpenAI-compatible APIs** (OpenAI, Groq, vLLM, Speaches, etc.)

## Setup with `uv`

```bash
uv sync
cp .env.example .env
```

## Run the Server

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser.

> **Note:** When `WHISPER_EAGER_LOAD=true` (default), the server eagerly downloads and loads `whisper-large-v3` on startup. To start without loading the local model immediately (e.g. for Cloud API mode or CPU testing), set `WHISPER_EAGER_LOAD=false` or `WHISPER_BACKEND=cloud`.

## Run Tests

```bash
uv run pytest
```
