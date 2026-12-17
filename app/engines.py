from __future__ import annotations

import asyncio
import io
import logging
import threading
import wave
from dataclasses import dataclass, field
from typing import Any, Optional

import ctranslate2
import httpx
import numpy as np
from faster_whisper import WhisperModel
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    language: Optional[str] = None
    duration: float = 0.0
    segments: list[dict[str, Any]] = field(default_factory=list)


def pcm_float32_to_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert float32 mono PCM [-1.0, 1.0] to 16-bit WAV bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def resolve_device_and_compute(device: str, compute_type: str) -> tuple[str, str]:
    """Resolve 'auto' device and compute_type for CTranslate2."""
    resolved_device = device
    if resolved_device == "auto":
        try:
            cuda_count = ctranslate2.get_cuda_device_count()
        except Exception:
            cuda_count = 0
        resolved_device = "cuda" if cuda_count > 0 else "cpu"

    resolved_compute = compute_type
    if resolved_compute == "auto":
        resolved_compute = "float16" if resolved_device == "cuda" else "int8"

    return resolved_device, resolved_compute


class LocalWhisperEngine:
    """Local faster-whisper inference engine with thread-safe model management."""

    def __init__(
        self,
        model_name: str = "large-v3",
        device: str = "auto",
        compute_type: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.device, self.compute_type = resolve_device_and_compute(device, compute_type)
        self._model: Optional[WhisperModel] = None
        self._lock = threading.Lock()
        self.is_loading = False
        self.load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, model_name: Optional[str] = None) -> WhisperModel:
        target_model = model_name or self.model_name
        with self._lock:
            if self._model is not None and target_model == self.model_name:
                return self._model

            self.is_loading = True
            self.load_error = None
            try:
                logger.info(
                    "Loading local faster-whisper model '%s' on device='%s' (compute_type='%s')...",
                    target_model,
                    self.device,
                    self.compute_type,
                )
                model = WhisperModel(
                    target_model,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                self._model = model
                self.model_name = target_model
                logger.info("Local Whisper model '%s' loaded successfully.", target_model)
                return model
            except Exception as exc:
                self.load_error = str(exc)
                logger.exception("Failed to load local Whisper model '%s'", target_model)
                raise
            finally:
                self.is_loading = False

    def _transcribe_sync(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        task: str = "transcribe",
        model_name: Optional[str] = None,
        is_partial: bool = False,
    ) -> TranscriptionResult:
        model = self.load(model_name)
        beam_size = 1 if is_partial else 5
        segments_iter, info = model.transcribe(
            audio,
            language=language or None,
            task=task,
            beam_size=beam_size,
            best_of=1 if is_partial else 5,
            vad_filter=False,
            condition_on_previous_text=not is_partial,
            without_timestamps=is_partial,
        )
        segments_list = []
        texts = []
        for seg in segments_iter:
            text = seg.text.strip()
            if text:
                texts.append(text)
                segments_list.append(
                    {
                        "start": round(float(seg.start), 3),
                        "end": round(float(seg.end), 3),
                        "text": text,
                    }
                )
        return TranscriptionResult(
            text=" ".join(texts).strip(),
            language=getattr(info, "language", language),
            duration=float(len(audio)) / 16000.0,
            segments=segments_list,
        )

    async def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        task: str = "transcribe",
        model_name: Optional[str] = None,
        is_partial: bool = False,
    ) -> TranscriptionResult:
        return await asyncio.to_thread(
            self._transcribe_sync,
            audio,
            language,
            task,
            model_name,
            is_partial,
        )


class CloudOpenAIEngine:
    """OpenAI-compatible REST API transcription/translation engine."""

    def __init__(self, default_base_url: str, default_api_key: str, default_model: str) -> None:
        self.default_base_url = default_base_url
        self.default_api_key = default_api_key
        self.default_model = default_model
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}

    def _get_client(self, base_url: Optional[str], api_key: Optional[str]) -> AsyncOpenAI:
        url = (base_url or self.default_base_url).strip()
        key = (api_key or self.default_api_key).strip()
        if not key:
            raise ValueError("OpenAI-compatible API key is required for Cloud mode.")
        cache_key = (url, key)
        if cache_key not in self._clients:
            self._clients[cache_key] = AsyncOpenAI(
                api_key=key,
                base_url=url,
                timeout=30.0,
            )
        return self._clients[cache_key]

    async def list_models(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> list[str]:
        url = (base_url or self.default_base_url).strip().rstrip("/")
        if url.endswith("/v1"):
            models_url = f"{url}/models"
        else:
            models_url = f"{url}/v1/models"

        key = (api_key or self.default_api_key or "").strip()
        headers = {"Authorization": f"Bearer {key}"} if key else {}

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(models_url, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

        raw_items = payload.get("data") if isinstance(payload, dict) else payload
        if raw_items is None and isinstance(payload, dict):
            raw_items = payload.get("models", [])

        models: list[str] = []
        for item in raw_items or []:
            if isinstance(item, str):
                models.append(item)
            elif isinstance(item, dict):
                model_id = item.get("id") or item.get("name") or item.get("model")
                if model_id:
                    models.append(str(model_id))
        return sorted(dict.fromkeys(models))

    async def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        task: str = "transcribe",
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> TranscriptionResult:
        client = self._get_client(base_url, api_key)
        model = (model_name or self.default_model).strip()
        wav_bytes = pcm_float32_to_wav_bytes(audio, sample_rate=16000)
        audio_file = ("audio.wav", wav_bytes, "audio/wav")

        if task == "translate":
            resp = await client.audio.translations.create(
                model=model,
                file=audio_file,
                response_format="verbose_json",
            )
        else:
            kwargs: dict[str, Any] = {
                "model": model,
                "file": audio_file,
                "response_format": "verbose_json",
            }
            if language:
                kwargs["language"] = language
            try:
                resp = await client.audio.transcriptions.create(**kwargs)
            except Exception as exc:
                # Some OpenAI-compatible servers only support "json" response_format
                if "response_format" in str(exc).lower():
                    kwargs["response_format"] = "json"
                    resp = await client.audio.transcriptions.create(**kwargs)
                else:
                    raise

        text = getattr(resp, "text", "") or ""
        detected_lang = getattr(resp, "language", language)
        raw_segments = getattr(resp, "segments", None) or []
        segments_list = []
        for seg in raw_segments:
            seg_text = (getattr(seg, "text", None) or (seg.get("text") if isinstance(seg, dict) else "") or "").strip()
            if seg_text:
                seg_start = getattr(seg, "start", None) if not isinstance(seg, dict) else seg.get("start", 0.0)
                seg_end = getattr(seg, "end", None) if not isinstance(seg, dict) else seg.get("end", 0.0)
                segments_list.append(
                    {
                        "start": round(float(seg_start or 0.0), 3),
                        "end": round(float(seg_end or 0.0), 3),
                        "text": seg_text,
                    }
                )

        return TranscriptionResult(
            text=text.strip(),
            language=detected_lang,
            duration=float(len(audio)) / 16000.0,
            segments=segments_list,
        )
