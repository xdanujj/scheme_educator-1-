"""
Application configuration.

All secrets and environment-specific values are loaded from environment
variables (via a local .env file in development). Nothing is hardcoded.

NOTE ON MODEL NAMES
--------------------
The product spec names three logical LLM roles: "Qwen" (Planner),
"FinanceParam" (Finance Educator), and "KakushIN" (Personalization).
"Qwen" maps to a real, publicly available model family (Alibaba's Qwen
series, reachable through providers such as DashScope or Together AI).
"FinanceParam" and "KakushIN" are not publicly documented model APIs, so
they are treated here as *logical roles* pointing at configurable model
endpoints/identifiers. This lets you bind each role to whichever real,
licensed model backs that name in your infrastructure, without baking an
unverifiable model id into the code. Swap the values in your .env file.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App ---
    app_name: str = "Scheme Educator Microservice"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"

    # --- LLM Provider Endpoints (generic OpenAI/Anthropic-compatible chat APIs) ---
    # Planner role -> Qwen
    planner_llm_base_url: str = "https://api.example-qwen-provider.com/v1"
    planner_llm_api_key: str = ""
    planner_llm_model: str = "qwen2.5-14b-instruct"

    # Finance Educator role -> FinanceParam (configurable logical endpoint)
    educator_llm_base_url: str = "https://api.example-financeparam-provider.com/v1"
    educator_llm_api_key: str = ""
    educator_llm_model: str = "financeparam-default"

    # Personalization role -> KakushIN (configurable logical endpoint)
    personalizer_llm_base_url: str = "https://api.example-kakushin-provider.com/v1"
    personalizer_llm_api_key: str = ""
    personalizer_llm_model: str = "kakushin-default"

    # --- LLM call behavior ---
    llm_timeout_seconds: float = 20.0
    llm_max_retries: int = 2

    # --- External APIs ---
    mfapi_base_url: str = "https://api.mfapi.in/mf"
    mfapi_timeout_seconds: float = 10.0

    # --- Bhashini (future integration; disabled by default) ---
    bhashini_enabled: bool = False
    bhashini_base_url: str = ""
    bhashini_api_key: str = ""

    # --- Local data ---
    myscheme_data_path: str = "data/myscheme.json"

    # --- Chat history ---
    max_history_messages: int = 20


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor so we parse the environment only once."""
    return Settings()
