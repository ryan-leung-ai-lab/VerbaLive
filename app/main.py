from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from faster_whisper.vad import get_vad_model
from pydantic import BaseModel

from app.config import settings
from app.engines import CloudOpenAIEngine, LLMTranslator, decode_audio_to_16k_mono
from app.languages import get_language_options, get_target_language_options
from app.streaming import StreamingSession, split_audio_chunks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

cloud_engine = CloudOpenAIEngine(
    default_base_url=settings.openai_base_url,
    default_api_key=settings.openai_api_key,
    default_model=settings.openai_model,
)

llm_translator = LLMTranslator(
    default_base_url=settings.translation_base_url,
    default_api_key=settings.translation_api_key,
    default_model=settings.translation_model,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        await asyncio.to_thread(get_vad_model)
        logger.info("Silero VAD ONNX model ready.")
    except Exception:
        logger.exception("Failed to preload Silero VAD model.")
    yield


app = FastAPI(
    title="VerbaLive — Whisper Real-Time Streaming",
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
        "cloud": {
            "base_url": settings.openai_base_url,
            "model": settings.openai_model,
            "has_api_key": bool(settings.openai_api_key),
        },
        "translation": {
            "base_url": settings.translation_base_url,
            "model": settings.translation_model,
            "has_api_key": bool(settings.translation_api_key),
        },
    }


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    return {
        "cloud_model": settings.openai_model,
        "openai_base_url": settings.openai_base_url,
        "has_api_key": bool(settings.openai_api_key),
        "translation_base_url": settings.translation_base_url,
        "translation_model": settings.translation_model,
        "has_translation_api_key": bool(settings.translation_api_key),
        "vad_threshold": settings.vad_threshold,
        "min_silence_ms": settings.min_silence_ms,
        "partial_interval_ms": settings.partial_interval_ms,
        "max_segment_sec": settings.max_segment_sec,
        "languages": get_language_options(),
        "target_languages": get_target_language_options(),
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


@app.post("/api/transcribe/file")
async def transcribe_uploaded_file(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    target_language: Optional[str] = Form(None),
    cloud_model: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    translation_model: Optional[str] = Form(None),
    translation_base_url: Optional[str] = Form(None),
    translation_api_key: Optional[str] = Form(None),
    vad_threshold: float = Form(settings.vad_threshold),
    min_silence_ms: int = Form(settings.min_silence_ms),
):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    src_lang = language if language and language != "auto" else None
    tgt_lang = target_language if target_language and target_language != "none" else None
    filename = file.filename or "audio.wav"
    content_type = file.content_type

    async def event_stream():
        def sse(payload: dict[str, Any]) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        try:
            audio = await asyncio.to_thread(decode_audio_to_16k_mono, file_bytes)
            duration = round(float(audio.shape[0]) / 16000.0, 2)
            chunks = await asyncio.to_thread(
                split_audio_chunks,
                audio,
                vad_threshold,
                min_silence_ms,
                10.0,
            )
        except Exception as exc:
            logger.warning("PyAV decode failed (%s); falling back to single-shot upload.", exc)
            try:
                result = await cloud_engine.transcribe_file(
                    file_bytes=file_bytes,
                    filename=filename,
                    content_type=content_type,
                    language=src_lang,
                    task="transcribe",
                    model_name=cloud_model or settings.openai_model,
                    base_url=base_url or settings.openai_base_url,
                    api_key=api_key or settings.openai_api_key,
                )
                segs = list(result.segments) or (
                    [{"start": 0.0, "end": round(result.duration, 2), "text": result.text}]
                    if result.text
                    else []
                )
                transcribed_items: list[tuple[str, str, Optional[str]]] = []
                for idx, seg in enumerate(segs, start=1):
                    seg_id = f"file-{idx}"
                    yield sse(
                        {
                            "type": "segment",
                            "segment_id": seg_id,
                            "start": seg["start"],
                            "end": seg["end"],
                            "text": seg["text"],
                            "language": result.language,
                        }
                    )
                    if seg["text"]:
                        transcribed_items.append((seg_id, seg["text"], result.language))

                if tgt_lang and transcribed_items:
                    total_t = len(transcribed_items)
                    yield sse({"type": "progress", "phase": "translate", "percent": 0})
                    for t_idx, (seg_id, seg_text, seg_lang) in enumerate(transcribed_items, start=1):
                        try:
                            translated = await llm_translator.translate(
                                text=seg_text,
                                target_language=tgt_lang,
                                source_language=seg_lang or src_lang,
                                model_name=translation_model or settings.translation_model,
                                base_url=translation_base_url or settings.translation_base_url,
                                api_key=translation_api_key or settings.translation_api_key,
                            )
                            if translated:
                                yield sse(
                                    {
                                        "type": "translation",
                                        "segment_id": seg_id,
                                        "translated_text": translated,
                                        "target_language": tgt_lang,
                                    }
                                )
                        except Exception as t_exc:
                            yield sse({"type": "error", "message": str(t_exc)})
                        yield sse(
                            {
                                "type": "progress",
                                "phase": "translate",
                                "percent": int(round((t_idx / total_t) * 100)),
                            }
                        )
                yield sse({"type": "done", "duration": round(result.duration, 2), "language": result.language})
            except Exception as f_exc:
                yield sse({"type": "error", "message": str(f_exc)})
                yield sse({"type": "done", "duration": 0.0, "language": None})
            return

        total_chunks = len(chunks)
        detected_lang: Optional[str] = src_lang
        if total_chunks == 0:
            yield sse({"type": "done", "duration": duration, "language": detected_lang})
            return

        transcribed_items = []
        for idx, (start_sec, end_sec, chunk) in enumerate(chunks, start=1):
            try:
                result = await cloud_engine.transcribe(
                    audio=chunk,
                    language=src_lang,
                    task="transcribe",
                    model_name=cloud_model or settings.openai_model,
                    base_url=base_url or settings.openai_base_url,
                    api_key=api_key or settings.openai_api_key,
                )
                if result.language:
                    detected_lang = result.language
                if result.text:
                    seg_id = f"file-{idx}"
                    seg_lang = result.language or detected_lang
                    yield sse(
                        {
                            "type": "segment",
                            "segment_id": seg_id,
                            "start": start_sec,
                            "end": end_sec,
                            "text": result.text,
                            "language": seg_lang,
                        }
                    )
                    transcribed_items.append((seg_id, result.text, seg_lang))
            except Exception as c_exc:
                logger.warning("Chunk %d/%d transcription error: %s", idx, total_chunks, c_exc)
                yield sse({"type": "error", "message": str(c_exc)})

            percent = int(round((idx / total_chunks) * 100))
            yield sse({"type": "progress", "phase": "transcribe", "percent": percent})

        if tgt_lang and transcribed_items:
            total_t = len(transcribed_items)
            yield sse({"type": "progress", "phase": "translate", "percent": 0})
            for t_idx, (seg_id, seg_text, seg_lang) in enumerate(transcribed_items, start=1):
                try:
                    translated = await llm_translator.translate(
                        text=seg_text,
                        target_language=tgt_lang,
                        source_language=seg_lang or src_lang,
                        model_name=translation_model or settings.translation_model,
                        base_url=translation_base_url or settings.translation_base_url,
                        api_key=translation_api_key or settings.translation_api_key,
                    )
                    if translated:
                        yield sse(
                            {
                                "type": "translation",
                                "segment_id": seg_id,
                                "translated_text": translated,
                                "target_language": tgt_lang,
                            }
                        )
                except Exception as t_exc:
                    yield sse({"type": "error", "message": str(t_exc)})
                yield sse(
                    {
                        "type": "progress",
                        "phase": "translate",
                        "percent": int(round((t_idx / total_t) * 100)),
                    }
                )

        yield sse({"type": "done", "duration": duration, "language": detected_lang})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket) -> None:
    await websocket.accept()

    async def send_json(payload: dict[str, Any]) -> None:
        await websocket.send_json(payload)

    session = StreamingSession(
        cloud_engine=cloud_engine,
        translator=llm_translator,
        send_fn=send_json,
    )

    await send_json(
        {
            "type": "ready",
            "cloud_model": session.config.cloud_model,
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
                            "cloud_model": session.config.cloud_model,
                            "language": session.config.language or "auto",
                            "target_language": session.config.target_language or "none",
                            "translation_model": session.config.translation_model,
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
