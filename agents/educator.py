"""
Finance Educator Agent.

Explains government schemes and financial concepts using simple language,
grounded in structured tool data when available. Never gives investment
advice. Backed by the FinanceParam LLM role.
"""

from __future__ import annotations

from typing import Any

from services.llm import LLMClient, get_educator_llm
from services.prompts import build_finance_educator_prompt
from utils.exceptions import LLMProviderError, LLMTimeoutError
from utils.logger import setup_logger

logger = setup_logger(__name__)


class EducatorOutput:
    """Typed wrapper around the Finance Educator's draft answer."""

    def __init__(self, answer: str, next_topics: list[str]) -> None:
        self.answer = answer
        self.next_topics = next_topics

    def to_dict(self) -> dict[str, Any]:
        return {"answer": self.answer, "next_topics": self.next_topics}


_FALLBACK_ANSWER = (
    "I'm having trouble generating a detailed explanation right now. "
    "Please rephrase your question or ask about a specific scheme, SIP, "
    "EMI, retirement, or CAGR and I'll do my best to explain it simply."
)


def _fallback_output() -> EducatorOutput:
    return EducatorOutput(answer=_FALLBACK_ANSWER, next_topics=[])


def _sanitize_output(raw: dict[str, Any]) -> EducatorOutput:
    answer = raw.get("answer", "")
    if not isinstance(answer, str) or not answer.strip():
        answer = _FALLBACK_ANSWER

    next_topics = raw.get("next_topics", [])
    if not isinstance(next_topics, list):
        next_topics = []
    next_topics = [t for t in next_topics if isinstance(t, str)]

    return EducatorOutput(answer=answer, next_topics=next_topics)


async def run_finance_educator(
    user_message: str,
    planner_output: dict[str, Any],
    tool_data: dict[str, Any],
    user_profile: dict[str, Any],
    chat_history: list[dict[str, Any]],
    *,
    llm_client: LLMClient | None = None,
) -> EducatorOutput:
    """Run the Finance Educator agent and return its draft answer."""
    client = llm_client or get_educator_llm()
    messages = build_finance_educator_prompt(
        user_message=user_message,
        planner_output=planner_output,
        tool_data=tool_data,
        user_profile=user_profile,
        chat_history=chat_history,
    )

    try:
        raw_output = await client.chat_json(messages, temperature=0.3, max_tokens=900)
    except LLMTimeoutError:
        logger.error("Finance Educator LLM timed out; returning fallback answer.")
        return _fallback_output()
    except LLMProviderError as exc:
        logger.error("Finance Educator LLM provider error: %s; returning fallback answer.", exc)
        return _fallback_output()

    return _sanitize_output(raw_output)
