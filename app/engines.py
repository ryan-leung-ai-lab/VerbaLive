from __future__ import annotations

import io
import logging
import wave
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

import av
import httpx
import numpy as np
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


def decode_audio_to_16k_mono(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded audio/video bytes into 16kHz mono float32 PCM [-1.0, 1.0]."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(file_bytes)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in uploaded file.")
        for frame in container.decode(audio_stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if arr.size:
                    chunks.append(arr)
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1).astype(np.float32, copy=False)
            if arr.size:
                chunks.append(arr)
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(chunks)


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
            raise ValueError("OpenAI-compatible API key is required.")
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
        wav_bytes = pcm_float32_to_wav_bytes(audio, sample_rate=16000)
        result = await self.transcribe_file(
            file_bytes=wav_bytes,
            filename="audio.wav",
            content_type="audio/wav",
            language=language,
            task=task,
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
        )
        result.duration = float(len(audio)) / 16000.0
        return result

    async def transcribe_file(
        self,
        file_bytes: bytes,
        filename: str = "audio.wav",
        content_type: Optional[str] = None,
        language: Optional[str] = None,
        task: str = "transcribe",
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> TranscriptionResult:
        client = self._get_client(base_url, api_key)
        model = (model_name or self.default_model).strip()
        audio_file = (filename or "audio.wav", file_bytes, content_type or "application/octet-stream")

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
            if language and language != "auto":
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
        duration = float(getattr(resp, "duration", 0.0) or 0.0)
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
            duration=duration,
            segments=segments_list,
        )

    async def transcribe_file_stream(
        self,
        file_bytes: bytes,
        filename: str = "audio.wav",
        content_type: Optional[str] = None,
        language: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Transcribe an uploaded audio file in one batch, streaming partial text when supported."""
        client = self._get_client(base_url, api_key)
        model = (model_name or self.default_model).strip()
        audio_file = (filename or "audio.wav", file_bytes, content_type or "application/octet-stream")

        kwargs: dict[str, Any] = {
            "model": model,
            "file": audio_file,
            "stream": True,
        }
        if language and language != "auto":
            kwargs["language"] = language

        try:
            stream = await client.audio.transcriptions.create(**kwargs)
            # If provider ignored stream=True and returned a single Transcription object
            if not hasattr(stream, "__aiter__"):
                text = (getattr(stream, "text", "") or "").strip()
                yield {
                    "type": "done",
                    "text": text,
                    "language": getattr(stream, "language", language),
                    "duration": float(getattr(stream, "duration", 0.0) or 0.0),
                    "segments": [],
                }
                return

            full_text = ""
            detected_lang = language
            async for event in stream:
                ev_type = getattr(event, "type", None) or (event.get("type") if isinstance(event, dict) else None)
                delta = getattr(event, "delta", None) if not isinstance(event, dict) else event.get("delta")
                text_val = getattr(event, "text", None) if not isinstance(event, dict) else event.get("text")

                if ev_type == "transcript.text.delta" or (delta and ev_type != "transcript.text.done"):
                    full_text += str(delta or "")
                    if full_text.strip():
                        yield {
                            "type": "partial",
                            "text": full_text.strip(),
                            "language": detected_lang,
                        }
                elif ev_type == "transcript.text.done":
                    if text_val:
                        full_text = str(text_val)
                elif text_val:
                    full_text = str(text_val)
                    if full_text.strip():
                        yield {
                            "type": "partial",
                            "text": full_text.strip(),
                            "language": detected_lang,
                        }

            yield {
                "type": "done",
                "text": full_text.strip(),
                "language": detected_lang,
                "duration": 0.0,
                "segments": [],
            }
        except Exception as exc:
            logger.info("Streaming transcription not supported or failed (%s); falling back to single-batch request.", exc)
            result = await self.transcribe_file(
                file_bytes=file_bytes,
                filename=filename,
                content_type=content_type,
                language=language,
                task="transcribe",
                model_name=model_name,
                base_url=base_url,
                api_key=api_key,
            )
            yield {
                "type": "done",
                "text": result.text,
                "language": result.language,
                "duration": result.duration,
                "segments": result.segments,
            }


class LLMTranslator:
    """OpenAI-compatible LLM chat completion translator."""

    def __init__(self, default_base_url: str, default_api_key: str, default_model: str) -> None:
        self.default_base_url = default_base_url
        self.default_api_key = default_api_key
        self.default_model = default_model
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}

    def _get_client(self, base_url: Optional[str], api_key: Optional[str]) -> AsyncOpenAI:
        url = (base_url or self.default_base_url).strip()
        key = (api_key or self.default_api_key or "not-needed").strip()
        cache_key = (url, key)
        if cache_key not in self._clients:
            self._clients[cache_key] = AsyncOpenAI(
                api_key=key,
                base_url=url,
                timeout=30.0,
            )
        return self._clients[cache_key]

    async def translate(
        self,
        text: str,
        target_language: str,
        source_language: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> str:
        from app.languages import WHISPER_LANGUAGES

        cleaned = text.strip()
        if not cleaned:
            return ""

        model = (model_name or self.default_model).strip()
        if not model:
            raise ValueError("Translation LLM model is not configured. Please select one in Settings.")

        target_name = WHISPER_LANGUAGES.get(target_language, target_language)
        source_hint = (
            f" from {WHISPER_LANGUAGES.get(source_language, source_language)}"
            if source_language and source_language != "auto"
            else ""
        )
        system_prompt = (
            f"You are a professional translator. Translate the user's text{source_hint} "
            f"into {target_name}. Output ONLY the translated text without any explanation, "
            "notes, or surrounding quotes."
        )

        client = self._get_client(base_url, api_key)
        resp = await client.chat.completions.create(
            model=model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": cleaned},
            ],
        )
        content = resp.choices[0].message.content if resp.choices else ""
        return (content or "").strip()

    async def translate_stream(
        self,
        text: str,
        target_language: str,
        source_language: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> AsyncIterator[str]:
        from app.languages import WHISPER_LANGUAGES

        cleaned = text.strip()
        if not cleaned:
            return

        model = (model_name or self.default_model).strip()
        if not model:
            raise ValueError("Translation LLM model is not configured. Please select one in Settings.")

        target_name = WHISPER_LANGUAGES.get(target_language, target_language)
        source_hint = (
            f" from {WHISPER_LANGUAGES.get(source_language, source_language)}"
            if source_language and source_language != "auto"
            else ""
        )
        system_prompt = (
            f"You are a professional translator. Translate the user's text{source_hint} "
            f"into {target_name}. Output ONLY the translated text without any explanation, "
            "notes, or surrounding quotes."
        )

        client = self._get_client(base_url, api_key)
        stream = await client.chat.completions.create(
            model=model,
            temperature=0.1,
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": cleaned},
            ],
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
