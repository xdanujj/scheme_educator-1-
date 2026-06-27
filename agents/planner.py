"""
Planner Agent.

Decides which tools should execute for a given user message. The planner
NEVER answers the user's question — it only produces an execution plan.
Backed by the Qwen LLM role.
"""

from __future__ import annotations

from typing import Any

from services.llm import LLMClient, get_planner_llm
from services.prompts import build_planner_prompt
from utils.exceptions import LLMProviderError, LLMTimeoutError
from utils.logger import setup_logger

logger = setup_logger(__name__)

_VALID_TOOLS = {"government", "finance", "calculator"}


class PlannerOutput:
    """Typed wrapper around the planner's decision for clarity at call sites."""

    def __init__(self, tools: list[str], reason: str, needs_personalization: bool) -> None:
        self.tools = tools
        self.reason = reason
        self.needs_personalization = needs_personalization

    def to_dict(self) -> dict[str, Any]:
        return {
            "tools": self.tools,
            "reason": self.reason,
            "needs_personalization": self.needs_personalization,
        }


def _fallback_plan(reason: str) -> PlannerOutput:
    """
    Conservative fallback used if the planner LLM is unavailable or returns
    something unusable. Defaults to running no tools and always
    personalizing, so the pipeline can still produce a safe, generic
    educational answer downstream rather than failing the whole request.
    """
    return PlannerOutput(tools=[], reason=reason, needs_personalization=True)


def _sanitize_plan(raw: dict[str, Any]) -> PlannerOutput:
    """Validate and coerce the LLM's raw JSON output into a safe PlannerOutput."""
    raw_tools = raw.get("tools", [])
    if not isinstance(raw_tools, list):
        raw_tools = []

    tools = [t for t in raw_tools if isinstance(t, str) and t in _VALID_TOOLS]
    # De-duplicate while preserving order.
    seen: set[str] = set()
    deduped_tools = []
    for tool in tools:
        if tool not in seen:
            deduped_tools.append(tool)
            seen.add(tool)

    reason = raw.get("reason", "")
    if not isinstance(reason, str):
        reason = str(reason)

    needs_personalization = bool(raw.get("needs_personalization", True))

    return PlannerOutput(
        tools=deduped_tools, reason=reason, needs_personalization=needs_personalization
    )


async def run_planner(
    user_message: str,
    user_profile: dict[str, Any],
    chat_history: list[dict[str, Any]],
    *,
    llm_client: LLMClient | None = None,
) -> PlannerOutput:
    """
    Run the Planner agent.

    Returns a safe PlannerOutput even on LLM failure (graceful degradation),
    so a single agent's outage doesn't take down the whole /chat endpoint.
    """
    client = llm_client or get_planner_llm()
    messages = build_planner_prompt(user_message, user_profile, chat_history)

    try:
        raw_output = await client.chat_json(messages, temperature=0.0, max_tokens=400)
    except LLMTimeoutError:
        logger.error("Planner LLM timed out; falling back to no-tool plan.")
        return _fallback_plan("planner_timeout_fallback")
    except LLMProviderError as exc:
        logger.error("Planner LLM provider error: %s; falling back to no-tool plan.", exc)
        return _fallback_plan("planner_provider_error_fallback")

    plan = _sanitize_plan(raw_output)
    logger.info(
        "Planner decided tools=%s needs_personalization=%s",
        plan.tools,
        plan.needs_personalization,
    )
    return plan
