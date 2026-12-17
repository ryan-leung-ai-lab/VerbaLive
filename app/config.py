from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI-compatible ASR API settings
    openai_base_url: str = "http://localhost:28894/v1"
    openai_api_key: str = "not-needed"
    openai_model: str = "whisper-large-v3-asr-fp16"

    # OpenAI-compatible Translation LLM settings
    translation_base_url: str = "http://localhost:28894/v1"
    translation_api_key: str = "not-needed"
    translation_model: str = ""

    # Streaming & VAD defaults
    vad_threshold: float = 0.5
    min_silence_ms: int = 600
    partial_interval_ms: int = 900
    max_segment_sec: float = 25.0

    # Server
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
