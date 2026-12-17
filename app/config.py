from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Backend selection: "local" (faster-whisper) or "cloud" (OpenAI-compatible API)
    whisper_backend: str = "local"

    # Local faster-whisper settings
    whisper_model: str = "large-v3"
    whisper_device: str = "auto"  # auto, cuda, cpu
    whisper_compute_type: str = "auto"  # auto, float16, int8, int8_float16
    whisper_eager_load: bool = True

    # OpenAI-compatible Cloud API settings
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "whisper-large-v3"

    # Streaming & VAD defaults
    vad_threshold: float = 0.5
    min_silence_ms: int = 600
    partial_interval_ms: int = 900
    max_segment_sec: float = 25.0

    # Server
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
