"""Entry point: uvicorn bot.app:build_app --factory --env-file .env"""
from bot.agent import Agent
from bot.backend import MockBackend
from bot.config import Settings
from bot.llm import LLMClient
from bot.server import create_app
from bot.speech import Transcriber


def build_app():
    settings = Settings.from_env()
    llm = LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    transcriber = None
    if settings.stt_model:
        transcriber = Transcriber(settings.stt_base_url, settings.stt_api_key,
                                  settings.stt_model, settings.stt_language)
    return create_app(Agent(llm, MockBackend()), transcriber, settings.tts_provider, settings.tts_voice)
