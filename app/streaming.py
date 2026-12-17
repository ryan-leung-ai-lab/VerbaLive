from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

import numpy as np
from faster_whisper.vad import get_vad_model

from app.config import settings
from app.engines import CloudOpenAIEngine, LLMTranslator, TranscriptionResult

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512
VAD_CONTEXT_SAMPLES = 64
PRE_ROLL_FRAMES = 10  # 10 * 32ms = 320ms


class StreamingVAD:
    """Stateful frame-by-frame Silero VAD using faster-whisper's bundled ONNX model."""

    def __init__(self) -> None:
        self._vad = get_vad_model()
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype="float32")
        self._c = np.zeros((1, 1, 128), dtype="float32")
        self._context = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype="float32")

    def process_frame(self, frame: np.ndarray) -> float:
        """Process a single 512-sample float32 frame and return speech probability."""
        if frame.shape[0] != VAD_FRAME_SAMPLES:
            raise ValueError(f"Expected {VAD_FRAME_SAMPLES} samples, got {frame.shape[0]}")
        frame_2d = frame.reshape(1, VAD_FRAME_SAMPLES).astype("float32", copy=False)
        inp = np.concatenate([self._context, frame_2d], axis=1)
        output, self._h, self._c = self._vad.session.run(
            None,
            {"input": inp, "h": self._h, "c": self._c},
        )
        self._context = frame_2d[:, -VAD_CONTEXT_SAMPLES:]
        return float(np.asarray(output).item())


def split_audio_chunks(
    audio: np.ndarray,
    vad_threshold: float = 0.5,
    min_silence_ms: int = 600,
    max_segment_sec: float = 10.0,
) -> list[tuple[float, float, np.ndarray]]:
    """Split 16kHz mono float32 audio into (start_sec, end_sec, chunk) segments using Silero VAD."""
    if audio.size == 0:
        return []

    vad = StreamingVAD()
    min_silence_samples = int(min_silence_ms * SAMPLE_RATE / 1000)
    max_segment_samples = int(max_segment_sec * SAMPLE_RATE)

    pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
    speech_chunks: list[np.ndarray] = []
    speech_samples = 0
    is_speaking = False
    silence_samples = 0
    segment_start_sec = 0.0
    total_samples = 0

    segments: list[tuple[float, float, np.ndarray]] = []
    pad = (-audio.shape[0]) % VAD_FRAME_SAMPLES
    padded = np.pad(audio, (0, pad)) if pad else audio

    for offset in range(0, padded.shape[0], VAD_FRAME_SAMPLES):
        frame = padded[offset : offset + VAD_FRAME_SAMPLES]
        prob = vad.process_frame(frame)
        total_samples += VAD_FRAME_SAMPLES
        is_speech = prob >= vad_threshold

        if not is_speaking:
            pre_roll.append(frame)
            if is_speech:
                is_speaking = True
                silence_samples = 0
                speech_chunks = list(pre_roll)
                speech_samples = sum(c.shape[0] for c in speech_chunks)
                segment_start_sec = max(0.0, (total_samples - speech_samples) / SAMPLE_RATE)
        else:
            speech_chunks.append(frame)
            speech_samples += VAD_FRAME_SAMPLES
            if is_speech:
                silence_samples = 0
            else:
                silence_samples += VAD_FRAME_SAMPLES

            if silence_samples >= min_silence_samples or speech_samples >= max_segment_samples:
                chunk = np.concatenate(speech_chunks)
                if chunk.shape[0] >= int(0.25 * SAMPLE_RATE):
                    end_sec = min(total_samples / SAMPLE_RATE, audio.shape[0] / SAMPLE_RATE)
                    segments.append((round(segment_start_sec, 2), round(end_sec, 2), chunk))
                speech_chunks = []
                speech_samples = 0
                is_speaking = False
                silence_samples = 0
                pre_roll.clear()

    if is_speaking and speech_chunks:
        chunk = np.concatenate(speech_chunks)
        if chunk.shape[0] >= int(0.25 * SAMPLE_RATE):
            end_sec = audio.shape[0] / SAMPLE_RATE
            segments.append((round(segment_start_sec, 2), round(end_sec, 2), chunk))

    # Fallback: if VAD found no speech (e.g. very quiet audio), split into fixed 10s chunks
    if not segments and audio.shape[0] >= int(0.25 * SAMPLE_RATE):
        step = int(max_segment_sec * SAMPLE_RATE)
        for start in range(0, audio.shape[0], step):
            end = min(start + step, audio.shape[0])
            if end - start >= int(0.25 * SAMPLE_RATE):
                segments.append((round(start / SAMPLE_RATE, 2), round(end / SAMPLE_RATE, 2), audio[start:end]))

    return segments


@dataclass
class StreamConfig:
    language: Optional[str] = None
    target_language: Optional[str] = None
    cloud_model: str = settings.openai_model
    base_url: str = settings.openai_base_url
    api_key: str = settings.openai_api_key
    translation_model: str = settings.translation_model
    translation_base_url: str = settings.translation_base_url
    translation_api_key: str = settings.translation_api_key
    vad_threshold: float = settings.vad_threshold
    min_silence_ms: int = settings.min_silence_ms
    partial_interval_ms: int = settings.partial_interval_ms
    max_segment_sec: float = settings.max_segment_sec


SendFn = Callable[[dict[str, Any]], Awaitable[None]]


class StreamingSession:
    """Manages real-time audio buffering, VAD segmentation, and partial/final transcription."""

    def __init__(
        self,
        cloud_engine: CloudOpenAIEngine,
        send_fn: SendFn,
        config: Optional[StreamConfig] = None,
        translator: Optional[LLMTranslator] = None,
    ) -> None:
        self.cloud_engine = cloud_engine
        self.translator = translator or LLMTranslator(
            default_base_url=settings.translation_base_url,
            default_api_key=settings.translation_api_key,
            default_model=settings.translation_model,
        )
        self.send_fn = send_fn
        self.config = config or StreamConfig()
        self.vad = StreamingVAD()

        self._pending_samples = np.empty(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_FRAMES)
        self._speech_chunks: list[np.ndarray] = []
        self._speech_sample_count = 0

        self._is_speaking = False
        self._silence_samples = 0
        self._segment_id = 1
        self._total_samples_received = 0
        self._segment_start_sec = 0.0

        self._last_partial_time = 0.0
        self._partial_in_flight = False
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False

    def update_config(self, data: dict[str, Any]) -> None:
        if "language" in data:
            lang = data["language"]
            self.config.language = lang if lang and lang != "auto" else None
        if "target_language" in data:
            target = data["target_language"]
            self.config.target_language = target if target and target != "none" else None
        if "cloud_model" in data and data["cloud_model"]:
            self.config.cloud_model = str(data["cloud_model"]).strip()
        if "base_url" in data and data["base_url"]:
            self.config.base_url = str(data["base_url"]).strip()
        if "api_key" in data and data["api_key"] is not None:
            key = str(data["api_key"]).strip()
            if key:
                self.config.api_key = key
        if "translation_model" in data and data["translation_model"] is not None:
            self.config.translation_model = str(data["translation_model"]).strip()
        if "translation_base_url" in data and data["translation_base_url"]:
            self.config.translation_base_url = str(data["translation_base_url"]).strip()
        if "translation_api_key" in data and data["translation_api_key"] is not None:
            tkey = str(data["translation_api_key"]).strip()
            if tkey:
                self.config.translation_api_key = tkey
        if "vad_threshold" in data:
            self.config.vad_threshold = float(data["vad_threshold"])
        if "min_silence_ms" in data:
            self.config.min_silence_ms = int(data["min_silence_ms"])
        if "partial_interval_ms" in data:
            self.config.partial_interval_ms = int(data["partial_interval_ms"])
        if "max_segment_sec" in data:
            self.config.max_segment_sec = float(data["max_segment_sec"])

    async def process_pcm16(self, pcm_bytes: bytes) -> None:
        """Ingest raw 16-bit signed little-endian PCM mono 16kHz bytes."""
        if self._closed or not pcm_bytes:
            return

        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self._pending_samples = (
            np.concatenate([self._pending_samples, samples])
            if self._pending_samples.size
            else samples
        )

        while self._pending_samples.shape[0] >= VAD_FRAME_SAMPLES:
            frame = self._pending_samples[:VAD_FRAME_SAMPLES]
            self._pending_samples = self._pending_samples[VAD_FRAME_SAMPLES:]
            await self._handle_vad_frame(frame)

    async def _handle_vad_frame(self, frame: np.ndarray) -> None:
        prob = self.vad.process_frame(frame)
        self._total_samples_received += VAD_FRAME_SAMPLES
        is_speech_frame = prob >= self.config.vad_threshold

        if not self._is_speaking:
            self._pre_roll.append(frame)
            if is_speech_frame:
                self._is_speaking = True
                self._silence_samples = 0
                pre_roll_frames = list(self._pre_roll)
                self._speech_chunks = pre_roll_frames
                self._speech_sample_count = sum(c.shape[0] for c in pre_roll_frames)
                self._segment_start_sec = max(
                    0.0,
                    (self._total_samples_received - self._speech_sample_count) / SAMPLE_RATE,
                )
                self._last_partial_time = time.monotonic()
                await self._safe_send({"type": "vad", "is_speech": True, "prob": round(prob, 3)})
        else:
            self._speech_chunks.append(frame)
            self._speech_sample_count += VAD_FRAME_SAMPLES

            if is_speech_frame:
                self._silence_samples = 0
            else:
                self._silence_samples += VAD_FRAME_SAMPLES

            min_silence_samples = int(self.config.min_silence_ms * SAMPLE_RATE / 1000)
            max_segment_samples = int(self.config.max_segment_sec * SAMPLE_RATE)

            if (
                self._silence_samples >= min_silence_samples
                or self._speech_sample_count >= max_segment_samples
            ):
                await self._finalize_current_segment()
            else:
                # Trigger periodic partial transcription if enough audio & time elapsed
                now = time.monotonic()
                elapsed_ms = (now - self._last_partial_time) * 1000.0
                min_partial_samples = int(0.45 * SAMPLE_RATE)
                if (
                    not self._partial_in_flight
                    and self._speech_sample_count >= min_partial_samples
                    and elapsed_ms >= self.config.partial_interval_ms
                ):
                    self._last_partial_time = now
                    audio_snapshot = np.concatenate(self._speech_chunks)
                    seg_id = self._segment_id
                    self._spawn_task(self._run_partial(seg_id, audio_snapshot))

    async def _finalize_current_segment(self) -> None:
        if not self._speech_chunks:
            self._is_speaking = False
            self._silence_samples = 0
            return

        audio = np.concatenate(self._speech_chunks)
        seg_id = self._segment_id
        start_sec = self._segment_start_sec
        end_sec = self._total_samples_received / SAMPLE_RATE

        self._segment_id += 1
        self._speech_chunks = []
        self._speech_sample_count = 0
        self._is_speaking = False
        self._silence_samples = 0
        self._pre_roll.clear()

        await self._safe_send({"type": "vad", "is_speech": False, "prob": 0.0})

        # Ignore ultra-short blips (< 250ms)
        if audio.shape[0] < int(0.25 * SAMPLE_RATE):
            return

        self._spawn_task(self._run_final(seg_id, audio, start_sec, end_sec))

    async def flush(self) -> None:
        """Flush any remaining buffered speech as a final segment."""
        if self._pending_samples.size > 0 and self._is_speaking:
            self._speech_chunks.append(self._pending_samples)
            self._speech_sample_count += self._pending_samples.shape[0]
            self._pending_samples = np.empty(0, dtype=np.float32)
        await self._finalize_current_segment()

    async def close(self) -> None:
        self._closed = True
        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)

    def _spawn_task(self, coro: Awaitable[Any]) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        return await self.cloud_engine.transcribe(
            audio=audio,
            language=self.config.language,
            task="transcribe",
            model_name=self.config.cloud_model,
            base_url=self.config.base_url,
            api_key=self.config.api_key,
        )

    async def _maybe_translate(
        self, text: str, source_language: Optional[str]
    ) -> tuple[Optional[str], Optional[str]]:
        if not self.config.target_language or not text:
            return None, None
        try:
            translated = await self.translator.translate(
                text=text,
                target_language=self.config.target_language,
                source_language=source_language or self.config.language,
                model_name=self.config.translation_model,
                base_url=self.config.translation_base_url,
                api_key=self.config.translation_api_key,
            )
            return translated or None, None
        except Exception as exc:
            logger.warning("Translation error: %s", exc)
            return None, str(exc)

    async def _run_partial(self, segment_id: int, audio: np.ndarray) -> None:
        self._partial_in_flight = True
        try:
            result = await self._transcribe(audio)
            # Only send if we're still on the same active segment
            if not self._closed and self._is_speaking and segment_id == self._segment_id and result.text:
                translated_text, translate_err = await self._maybe_translate(
                    result.text, result.language
                )
                payload: dict[str, Any] = {
                    "type": "partial",
                    "segment_id": segment_id,
                    "text": result.text,
                    "language": result.language,
                }
                if translated_text:
                    payload["translated_text"] = translated_text
                    payload["target_language"] = self.config.target_language
                await self._safe_send(payload)
                if translate_err:
                    await self._safe_send({"type": "error", "message": translate_err})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Partial transcription error: %s", exc)
            await self._safe_send({"type": "error", "message": str(exc)})
        finally:
            self._partial_in_flight = False

    async def _run_final(
        self,
        segment_id: int,
        audio: np.ndarray,
        start_sec: float,
        end_sec: float,
    ) -> None:
        try:
            result = await self._transcribe(audio)
            if not self._closed and result.text:
                translated_text, translate_err = await self._maybe_translate(
                    result.text, result.language
                )
                payload: dict[str, Any] = {
                    "type": "final",
                    "segment_id": segment_id,
                    "text": result.text,
                    "language": result.language,
                    "start": round(start_sec, 2),
                    "end": round(end_sec, 2),
                }
                if translated_text:
                    payload["translated_text"] = translated_text
                    payload["target_language"] = self.config.target_language
                await self._safe_send(payload)
                if translate_err:
                    await self._safe_send({"type": "error", "message": translate_err})
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.exception("Final transcription error")
            await self._safe_send({"type": "error", "message": str(exc)})

    async def _safe_send(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        try:
            await self.send_fn(payload)
        except Exception:
            pass
