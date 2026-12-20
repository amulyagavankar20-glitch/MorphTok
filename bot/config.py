"""Settings read from environment variables (see .env.example)."""
import os
from dataclasses import dataclass


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    stt_base_url: str
    stt_api_key: str
    stt_model: str
    stt_language: str
    tts_provider: str  # "browser" (default), "edge" or "none"
    tts_voice: str

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env

        def need(name):
            value = env.get(name, "").strip()
            if not value:
                raise ConfigError(f"missing environment variable {name} (see .env.example)")
            return value

        base = need("LLM_BASE_URL").rstrip("/")
        key = need("LLM_API_KEY")
        return cls(
            llm_base_url=base,
            llm_api_key=key,
            llm_model=need("LLM_MODEL"),
            stt_base_url=env.get("STT_BASE_URL", base).rstrip("/"),
            stt_api_key=env.get("STT_API_KEY", key),
            stt_model=env.get("STT_MODEL", "").strip(),
            stt_language=env.get("STT_LANGUAGE", "hi"),
            tts_provider=env.get("TTS_PROVIDER", "browser").strip().lower(),
            tts_voice=env.get("TTS_VOICE", "hi-IN-SwaraNeural"),
        )
