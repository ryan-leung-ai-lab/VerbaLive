from __future__ import annotations

import os
import wave
import io
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Disable eager model download/load during unit tests
os.environ["WHISPER_EAGER_LOAD"] = "false"

from app.engines import CloudOpenAIEngine, pcm_float32_to_wav_bytes, resolve_device_and_compute
from app.main import app
from app.streaming import StreamingSession, StreamingVAD


def test_pcm_float32_to_wav_bytes():
    audio = np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, 8000, dtype=np.float32))
    wav_bytes = pcm_float32_to_wav_bytes(audio, sample_rate=16000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000


def test_resolve_device_and_compute():
    dev, comp = resolve_device_and_compute("cpu", "auto")
    assert dev == "cpu"
    assert comp == "int8"

    dev2, comp2 = resolve_device_and_compute("cuda", "auto")
    assert dev2 == "cuda"
    assert comp2 == "float16"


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
        assert "local" in data
        assert "cloud" in data

        cfg = client.get("/api/config")
        assert cfg.status_code == 200
        assert cfg.json()["local_model"] == "large-v3"

        idx = client.get("/")
        assert idx.status_code == 200
        assert "VerbaLive" in idx.text


def test_websocket_config_and_ping():
    with TestClient(app) as client:
        with client.websocket_connect("/ws/transcribe") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"

            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"

            ws.send_json(
                {
                    "type": "config",
                    "backend": "cloud",
                    "language": "zh",
                    "cloud_model": "whisper-large-v3-asr-fp16",
                    "local_model": "large-v3-turbo",
                }
            )
            ack = ws.receive_json()
            assert ack["type"] == "config_ack"
            assert ack["backend"] == "cloud"
            assert ack["language"] == "zh"
            assert ack["cloud_model"] == "whisper-large-v3-asr-fp16"
            assert ack["local_model"] == "large-v3-turbo"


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
