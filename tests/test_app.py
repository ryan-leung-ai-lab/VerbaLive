from __future__ import annotations

import io
import wave
from unittest.mock import AsyncMock, MagicMock

import numpy as np
from fastapi.testclient import TestClient

from app.engines import CloudOpenAIEngine, pcm_float32_to_wav_bytes
from app.main import app
from app.streaming import StreamingVAD


def test_pcm_float32_to_wav_bytes():
    audio = np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, 8000, dtype=np.float32))
    wav_bytes = pcm_float32_to_wav_bytes(audio, sample_rate=16000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000


def test_streaming_vad_frame():
    vad = StreamingVAD()
    silence = np.zeros(512, dtype=np.float32)
    prob = vad.process_frame(silence)
    assert 0.0 <= prob <= 1.0
    assert prob < 0.3


def test_health_and_config_endpoints():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert "cloud" in data
        assert "local" not in data

        cfg = client.get("/api/config")
        assert cfg.status_code == 200
        cfg_data = cfg.json()
        assert "cloud_model" in cfg_data
        assert "target_languages" in cfg_data
        assert cfg_data["target_languages"][0]["code"] == "none"

        idx = client.get("/")
        assert idx.status_code == 200
        assert "VerbaLive" in idx.text


def test_websocket_config_and_ping():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/transcribe") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert "cloud_model" in ready

            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"

            ws.send_json(
                {
                    "type": "config",
                    "language": "zh",
                    "target_language": "ja",
                    "cloud_model": "whisper-large-v3-asr-fp16",
                    "translation_model": "qwen2.5-7b-instruct",
                }
            )
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["language"] == "zh"
            assert ack["target_language"] == "ja"
            assert ack["cloud_model"] == "whisper-large-v3-asr-fp16"
            assert ack["translation_model"] == "qwen2.5-7b-instruct"


def test_cloud_engine_mock():
    import asyncio

    engine = CloudOpenAIEngine(
        default_base_url="https://api.openai.com/v1",
        default_api_key="test-key",
        default_model="whisper-large-v3",
    )
    mock_resp = MagicMock()
    mock_resp.text = "Hello streaming world"
    mock_resp.language = "en"
    mock_resp.segments = [{"start": 0.0, "end": 1.2, "text": "Hello streaming world"}]

    mock_client = MagicMock()
    mock_client.audio.transcriptions.create = AsyncMock(return_value=mock_resp)
    engine._clients[("https://api.openai.com/v1", "test-key")] = mock_client

    audio = np.zeros(16000, dtype=np.float32)
    result = asyncio.run(engine.transcribe(audio, language="en"))
    assert result.text == "Hello streaming world"
    assert result.language == "en"
    assert len(result.segments) == 1


def test_supported_languages_complete():
    from faster_whisper.tokenizer import _LANGUAGE_CODES
    from app.languages import WHISPER_LANGUAGES

    assert set(WHISPER_LANGUAGES.keys()) == set(_LANGUAGE_CODES)
    assert WHISPER_LANGUAGES["ne"] == "Nepali"
    assert WHISPER_LANGUAGES["th"] == "Thai"

    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        codes = {item["code"] for item in cfg["languages"]}
        assert "auto" in codes
        assert "ne" in codes
        assert "th" in codes
        assert len(codes) == len(_LANGUAGE_CODES) + 1


def test_cloud_models_endpoint(monkeypatch):
    from app import main as app_main

    monkeypatch.setattr(
        app_main.cloud_engine,
        "list_models",
        AsyncMock(return_value=["whisper-large-v3-asr-fp16", "whisper-large-v3"]),
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/cloud/models",
            json={"base_url": "http://localhost:28894/v1", "api_key": "not-needed"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["error"] is None
        assert data["models"] == ["whisper-large-v3-asr-fp16", "whisper-large-v3"]


def test_streaming_session_partial_and_final_with_translation():
    import asyncio
    from app.engines import LLMTranslator, TranscriptionResult
    from app.streaming import StreamingSession

    sent: list[dict] = []

    async def fake_send(payload: dict) -> None:
        sent.append(payload)

    engine = CloudOpenAIEngine("http://localhost:28894/v1", "not-needed", "whisper-large-v3-asr-fp16")
    engine.transcribe = AsyncMock(
        return_value=TranscriptionResult(text="hello world", language="en", duration=1.0)
    )

    translator = LLMTranslator("http://localhost:28894/v1", "not-needed", "qwen2.5-7b-instruct")
    translator.translate = AsyncMock(return_value="こんにちは世界")

    session = StreamingSession(cloud_engine=engine, translator=translator, send_fn=fake_send)
    session.update_config({"target_language": "ja"})
    session._is_speaking = True
    audio = np.zeros(16000, dtype=np.float32)

    asyncio.run(session._run_partial(1, audio))
    asyncio.run(session._run_final(1, audio, 0.0, 1.0))

    assert any(
        m["type"] == "partial" and m["text"] == "hello world" and m["translated_text"] == "こんにちは世界"
        for m in sent
    )
    assert any(
        m["type"] == "final" and m["text"] == "hello world" and m["translated_text"] == "こんにちは世界"
        for m in sent
    )


def test_transcribe_uploaded_file_endpoint(monkeypatch):
    import json
    from app import main as app_main

    async def fake_transcribe_stream(**_kwargs):
        yield {"type": "partial", "text": "Testing", "language": "en"}
        yield {
            "type": "done",
            "text": "Testing file upload.",
            "language": "en",
            "duration": 1.0,
            "segments": [{"start": 0.0, "end": 1.0, "text": "Testing file upload."}],
        }

    async def fake_translate_stream(**_kwargs):
        yield "測試"
        yield "檔案上傳。"

    monkeypatch.setattr(app_main.cloud_engine, "transcribe_file_stream", fake_transcribe_stream)
    monkeypatch.setattr(app_main.llm_translator, "translate_stream", fake_translate_stream)

    wav_bytes = pcm_float32_to_wav_bytes(np.zeros(16000, dtype=np.float32), sample_rate=16000)

    with TestClient(app) as client:
        res = client.post(
            "/api/transcribe/file",
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
            data={"language": "en", "target_language": "zh"},
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")

        events = [
            json.loads(line[6:])
            for line in res.text.splitlines()
            if line.startswith("data: ")
        ]
        partial_idx = next(i for i, e in enumerate(events) if e["type"] == "partial")
        seg_idx = next(i for i, e in enumerate(events) if e["type"] == "segment")
        delta_idx = next(i for i, e in enumerate(events) if e["type"] == "translation_delta")
        trans_idx = next(i for i, e in enumerate(events) if e["type"] == "translation")

        assert partial_idx < seg_idx < delta_idx < trans_idx
        assert events[partial_idx]["text"] == "Testing"
        assert events[seg_idx]["text"] == "Testing file upload."
        assert events[trans_idx]["segment_id"] == events[seg_idx]["segment_id"]
        assert events[trans_idx]["translated_text"] == "測試檔案上傳。"
        assert any(e["type"] == "done" for e in events)
