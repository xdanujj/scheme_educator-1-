"""
Responsible AI Agent.

Reviews the Finance Educator's draft answer and rewrites it whenever it
contains buy/sell recommendations, guaranteed-return claims, or other
investment advice — converting such content into neutral educational
language. This agent uses the Personalizer (KakushIN) LLM role for the
rewrite itself (a lightweight text-safety task), but ALSO applies a
deterministic pattern-based check as a safety net that runs regardless of
whether the LLM call succeeds, since this is a hard product requirement
("the system should not generate financial advice") and must not silently
fail open if the LLM is unavailable.
"""

from __future__ import annotations

import re
from typing import Any

from services.llm import LLMClient, get_personalizer_llm
from services.prompts import build_responsible_ai_prompt
from utils.exceptions import LLMProviderError, LLMTimeoutError
from utils.logger import setup_logger

logger = setup_logger(__name__)


class ResponsibleAIOutput:
    """Typed wrapper around the safety-reviewed answer."""

    def __init__(self, answer: str, was_rewritten: bool, issues_found: list[str]) -> None:
        self.answer = answer
        self.was_rewritten = was_rewritten
        self.issues_found = issues_found

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "was_rewritten": self.was_rewritten,
            "issues_found": self.issues_found,
        }


# Deterministic safety-net patterns. Intentionally conservative (a few
# false positives are acceptable; false negatives on advice language are
# not, given the product's hard constraint against financial advice).
_ADVICE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("buy_recommendation", re.compile(r"\byou should (buy|purchase|invest in)\b", re.IGNORECASE)),
    ("sell_recommendation", re.compile(r"\byou should (sell|exit|redeem)\b", re.IGNORECASE)),
    ("guaranteed_return", re.compile(r"\bguarantee[sd]?\b.{0,30}\breturns?\b", re.IGNORECASE)),
    ("directive_invest", re.compile(r"\bi recommend (buying|investing|selling)\b", re.IGNORECASE)),
]


def _detect_advice_patterns(text: str) -> list[str]:
    """Return the list of issue labels matched in the given text."""
    return [label for label, pattern in _ADVICE_PATTERNS if pattern.search(text)]


def _strip_advice_language(text: str) -> str:
    """
    Best-effort deterministic neutralization, used only when the LLM-based
    rewrite is unavailable. This is intentionally simple; the LLM path is
    the primary mechanism for high-quality rewrites.
    """
    text = re.sub(
        r"\byou should (buy|purchase|invest in)\b",
        "one option some people consider is",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\byou should (sell|exit|redeem)\b",
        "one option some people consider is exiting",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bguarantee[sd]?\b.{0,30}\breturns?\b",
        "historically observed (not guaranteed) returns",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bi recommend (buying|investing|selling)\b",
        "this is general information about",
        text,
        flags=re.IGNORECASE,
    )
    return text


async def run_responsible_ai(
    draft_answer: str,
    *,
    llm_client: LLMClient | None = None,
) -> ResponsibleAIOutput:
    """
    Run the Responsible AI safety check/rewrite.

    Always applies the deterministic check. If the LLM rewrite succeeds,
    its output is used (assuming it still passes the deterministic check
    afterward — if not, we fall back to deterministic stripping so we never
    return advice-flagged content).
    """
    deterministic_issues = _detect_advice_patterns(draft_answer)

    if not deterministic_issues:
        # Still run the LLM check for nuanced advice the regex can't catch,
        # but only if we have something to gain; on failure, the original
        # (already clean-by-pattern) answer is a safe fallback.
        client = llm_client or get_personalizer_llm()
        messages = build_responsible_ai_prompt(draft_answer)
        try:
            raw_output = await client.chat_json(messages, temperature=0.0, max_tokens=900)
            answer = raw_output.get("answer", draft_answer)
            was_rewritten = bool(raw_output.get("was_rewritten", False))
            issues = raw_output.get("issues_found", [])
            if not isinstance(issues, list):
                issues = []

            # Re-check the LLM's own output before trusting it.
            post_check_issues = _detect_advice_patterns(answer)
            if post_check_issues:
                logger.warning(
                    "LLM rewrite still contains flagged patterns %s; applying "
                    "deterministic stripping.",
                    post_check_issues,
                )
                answer = _strip_advice_language(answer)
                was_rewritten = True
                issues = list(set(issues) | set(post_check_issues))

            return ResponsibleAIOutput(
                answer=answer, was_rewritten=was_rewritten, issues_found=issues
            )
        except (LLMTimeoutError, LLMProviderError) as exc:
            logger.warning(
                "Responsible AI LLM check failed (%s); answer had no deterministic "
                "issues, returning as-is.",
                exc,
            )
            return ResponsibleAIOutput(answer=draft_answer, was_rewritten=False, issues_found=[])

    # Deterministic issues were found — this MUST be fixed regardless of
    # LLM availability, since "no financial advice" is a hard constraint.
    logger.warning("Deterministic safety check found issues: %s", deterministic_issues)

    client = llm_client or get_personalizer_llm()
    messages = build_responsible_ai_prompt(draft_answer)
    try:
        raw_output = await client.chat_json(messages, temperature=0.0, max_tokens=900)
        answer = raw_output.get("answer", draft_answer)
        post_check_issues = _detect_advice_patterns(answer)
        if post_check_issues:
            answer = _strip_advice_language(answer)
        return ResponsibleAIOutput(
            answer=answer,
            was_rewritten=True,
            issues_found=list(set(deterministic_issues) | set(post_check_issues)),
        )
    except (LLMTimeoutError, LLMProviderError) as exc:
        logger.warning(
            "Responsible AI LLM rewrite failed (%s); applying deterministic "
            "stripping as a safety net.",
            exc,
        )
        safe_answer = _strip_advice_language(draft_answer)
        return ResponsibleAIOutput(
            answer=safe_answer, was_rewritten=True, issues_found=deterministic_issues
        )
