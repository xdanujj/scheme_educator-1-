"""
Unified, async LLM client.

The Planner (Qwen), Finance Educator (FinanceParam), and Personalizer
(KakushIN) roles are each backed by a configurable OpenAI-compatible chat
completions endpoint (base_url + api_key + model). This module provides one
small client class plus three pre-configured instances (one per role) so
agents never deal with HTTP/JSON plumbing directly.

If a role's API key is not configured, calls raise LLMProviderError early
with a clear message instead of attempting a network call that cannot
succeed.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import orjson

from config import Settings, get_settings
from utils.exceptions import LLMProviderError, LLMTimeoutError
from utils.logger import setup_logger

logger = setup_logger(__name__)


class LLMClient:
    """Thin async wrapper around an OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        role: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_retries: int,
    ) -> None:
        self.role = role
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """
        Call the chat completions endpoint and parse the assistant's reply
        as JSON. Returns the parsed dict.

        Raises:
            LLMProviderError: missing config, non-2xx response, or the
                model's reply was not valid JSON after retries.
            LLMTimeoutError: the call did not complete within the timeout.
        """
        if not self.api_key:
            raise LLMProviderError(
                f"No API key configured for LLM role '{self.role}'. "
                f"Set the corresponding *_LLM_API_KEY environment variable.",
                context={"role": self.role},
            )

        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 2):  # initial try + retries
            try:
                raw_text = await self._call_once(
                    messages, temperature=temperature, max_tokens=max_tokens
                )
                return self._parse_json_response(raw_text)
            except httpx.TimeoutException as exc:
                last_error = exc
                logger.warning(
                    "LLM call timed out (role=%s, attempt=%s/%s)",
                    self.role,
                    attempt,
                    self.max_retries + 1,
                )
            except (httpx.HTTPStatusError, httpx.HTTPError) as exc:
                last_error = exc
                logger.warning(
                    "LLM call failed (role=%s, attempt=%s/%s): %s",
                    self.role,
                    attempt,
                    self.max_retries + 1,
                    exc,
                )
            except ValueError as exc:
                # JSON parse failure - retrying with a fresh call sometimes helps
                last_error = exc
                logger.warning(
                    "LLM returned non-JSON response (role=%s, attempt=%s/%s): %s",
                    self.role,
                    attempt,
                    self.max_retries + 1,
                    exc,
                )

            if attempt <= self.max_retries:
                await asyncio.sleep(0.5 * attempt)  # simple backoff

        if isinstance(last_error, httpx.TimeoutException):
            raise LLMTimeoutError(
                f"LLM role '{self.role}' timed out after {self.max_retries + 1} attempts.",
                context={"role": self.role},
            ) from last_error

        raise LLMProviderError(
            f"LLM role '{self.role}' failed after {self.max_retries + 1} attempts: {last_error}",
            context={"role": self.role},
        ) from last_error

    async def _call_once(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Make a single HTTP call and return the raw assistant text content."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                f"Unexpected response shape from LLM role '{self.role}'.",
                context={"role": self.role, "raw_response": data},
            ) from exc

    @staticmethod
    def _parse_json_response(raw_text: str) -> dict[str, Any]:
        """Parse the model's text output as JSON, tolerating code fences."""
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            # Strip ```json ... ``` or ``` ... ``` fences
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        try:
            return orjson.loads(cleaned)
        except orjson.JSONDecodeError as exc:
            raise ValueError(f"Could not parse model output as JSON: {exc}") from exc


def _build_client(role: str, settings: Settings) -> LLMClient:
    role_config = {
        "planner": (
            settings.planner_llm_base_url,
            settings.planner_llm_api_key,
            settings.planner_llm_model,
        ),
        "educator": (
            settings.educator_llm_base_url,
            settings.educator_llm_api_key,
            settings.educator_llm_model,
        ),
        "personalizer": (
            settings.personalizer_llm_base_url,
            settings.personalizer_llm_api_key,
            settings.personalizer_llm_model,
        ),
    }
    base_url, api_key, model = role_config[role]
    return LLMClient(
        role=role,
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def get_planner_llm() -> LLMClient:
    """Factory for the Planner (Qwen) LLM client."""
    return _build_client("planner", get_settings())


def get_educator_llm() -> LLMClient:
    """Factory for the Finance Educator (FinanceParam) LLM client."""
    return _build_client("educator", get_settings())


def get_personalizer_llm() -> LLMClient:
    """Factory for the Personalizer (KakushIN) LLM client.

    Also reused by the Responsible AI agent, since safety review is a
    lightweight text-rewriting task that does not need its own dedicated
    model role in the spec's tech stack.
    """
    return _build_client("personalizer", get_settings())
