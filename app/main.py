from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper.vad import get_vad_model
from pydantic import BaseModel

from app.config import settings
from app.engines import CloudOpenAIEngine, LocalWhisperEngine
from app.languages import get_language_options
from app.streaming import StreamingSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

local_engine = LocalWhisperEngine(
    model_name=settings.whisper_model,
    device=settings.whisper_device,
    compute_type=settings.whisper_compute_type,
)

cloud_engine = CloudOpenAIEngine(
    default_base_url=settings.openai_base_url,
    default_api_key=settings.openai_api_key,
    default_model=settings.openai_model,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload Silero VAD ONNX model
    try:
        await asyncio.to_thread(get_vad_model)
        logger.info("Silero VAD ONNX model ready.")
    except Exception:
        logger.exception("Failed to preload Silero VAD model.")

    # Eagerly load local faster-whisper model if configured
    if settings.whisper_eager_load and settings.whisper_backend == "local":
        try:
            await asyncio.to_thread(local_engine.load)
        except Exception:
            logger.error(
                "Eager model load failed; server will still start and report status via /api/health."
            )
    yield


app = FastAPI(
    title="VerbaLive — Whisper Large v3 Real-Time Streaming",
    version="0.1.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": settings.whisper_backend,
        "local": {
            "model": local_engine.model_name,
            "device": local_engine.device,
            "compute_type": local_engine.compute_type,
            "loaded": local_engine.is_loaded,
            "loading": local_engine.is_loading,
            "error": local_engine.load_error,
        },
        "cloud": {
            "base_url": settings.openai_base_url,
            "model": settings.openai_model,
            "has_api_key": bool(settings.openai_api_key),
        },
    }


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    return {
        "backend": settings.whisper_backend,
        "local_model": settings.whisper_model,
        "local_device": local_engine.device,
        "local_compute_type": local_engine.compute_type,
        "cloud_model": settings.openai_model,
        "openai_base_url": settings.openai_base_url,
        "has_api_key": bool(settings.openai_api_key),
        "vad_threshold": settings.vad_threshold,
        "min_silence_ms": settings.min_silence_ms,
        "partial_interval_ms": settings.partial_interval_ms,
        "max_segment_sec": settings.max_segment_sec,
        "languages": get_language_options(),
    }


class CloudModelsRequest(BaseModel):
    base_url: Optional[str] = None
    api_key: Optional[str] = None


@app.post("/api/cloud/models")
async def list_cloud_models(payload: CloudModelsRequest) -> dict[str, Any]:
    try:
        models = await cloud_engine.list_models(
            base_url=payload.base_url,
            api_key=payload.api_key,
        )
        return {"models": models, "error": None}
    except Exception as exc:
        logger.warning("Failed to list cloud models: %s", exc)
        return {"models": [], "error": str(exc)}


@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket) -> None:
    await websocket.accept()

    async def send_json(payload: dict[str, Any]) -> None:
        await websocket.send_json(payload)

    session = StreamingSession(
        local_engine=local_engine,
        cloud_engine=cloud_engine,
        send_fn=send_json,
    )

    await send_json(
        {
            "type": "ready",
            "backend": session.config.backend,
            "local_loaded": local_engine.is_loaded,
            "device": local_engine.device,
        }
    )

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                await session.process_pcm16(message["bytes"])
            elif "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type")
                if msg_type == "config":
                    session.update_config(data)
                    await send_json(
                        {
                            "type": "config_ack",
                            "backend": session.config.backend,
                            "local_model": session.config.local_model,
                            "cloud_model": session.config.cloud_model,
                            "language": session.config.language or "auto",
                            "task": session.config.task,
                        }
                    )
                elif msg_type == "flush":
                    await session.flush()
                elif msg_type == "ping":
                    await send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()


def run() -> None:
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    run()
