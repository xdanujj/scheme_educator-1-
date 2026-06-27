"""
Personalizer Agent.

Adapts the safety-reviewed answer's presentation (wording, language,
accessibility) to the user's profile. Does not change factual meaning and
does not introduce advice. Backed by the KakushIN LLM role.
"""

from __future__ import annotations

from typing import Any

from services.llm import LLMClient, get_personalizer_llm
from services.prompts import build_personalizer_prompt
from utils.exceptions import LLMProviderError, LLMTimeoutError
from utils.logger import setup_logger

logger = setup_logger(__name__)


class PersonalizerOutput:
    """Typed wrapper around the final personalized answer."""

    def __init__(self, answer: str, next_topics: list[str]) -> None:
        self.answer = answer
        self.next_topics = next_topics

    def to_dict(self) -> dict[str, Any]:
        return {"answer": self.answer, "next_topics": self.next_topics}


def _sanitize_output(
    raw: dict[str, Any], fallback_answer: str, fallback_topics: list[str]
) -> PersonalizerOutput:
    answer = raw.get("answer", "")
    if not isinstance(answer, str) or not answer.strip():
        answer = fallback_answer

    next_topics = raw.get("next_topics", fallback_topics)
    if not isinstance(next_topics, list):
        next_topics = fallback_topics
    next_topics = [t for t in next_topics if isinstance(t, str)]

    return PersonalizerOutput(answer=answer, next_topics=next_topics)


async def run_personalizer(
    reviewed_answer: str,
    next_topics: list[str],
    user_profile: dict[str, Any],
    *,
    llm_client: LLMClient | None = None,
) -> PersonalizerOutput:
    """
    Run the Personalizer agent.

    On LLM failure, gracefully degrades to returning the already
    safety-reviewed answer unchanged, rather than blocking the response —
    personalization is a presentation layer, not a correctness gate.
    """
    client = llm_client or get_personalizer_llm()
    messages = build_personalizer_prompt(reviewed_answer, next_topics, user_profile)

    try:
        raw_output = await client.chat_json(messages, temperature=0.3, max_tokens=900)
    except LLMTimeoutError:
        logger.error("Personalizer LLM timed out; returning reviewed answer unchanged.")
        return PersonalizerOutput(answer=reviewed_answer, next_topics=next_topics)
    except LLMProviderError as exc:
        logger.error(
            "Personalizer LLM provider error: %s; returning reviewed answer unchanged.", exc
        )
        return PersonalizerOutput(answer=reviewed_answer, next_topics=next_topics)

    return _sanitize_output(
        raw_output, fallback_answer=reviewed_answer, fallback_topics=next_topics
    )
