# VerbaLive — Real-Time Streaming Web App

A real-time streaming speech-to-text web application built with **FastAPI**, **WebSockets**, **AudioWorklet**, **Silero VAD**, and **OpenAI-compatible Whisper APIs** (OpenAI, Groq, omlx, vLLM, Speaches, etc.).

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

## Run Tests

```bash
uv run pytest
```
