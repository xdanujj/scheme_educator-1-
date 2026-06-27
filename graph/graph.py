"""
LangGraph workflow definition.

Implements:

    START -> planner -> tool_router -> {government, finance, calculator}*
          -> finance_educator -> responsible_ai -> personalizer -> END

The router dynamically dispatches only the tools selected by the planner.
Selected tools run concurrently (they are independent of each other) and
their results are merged before the Finance Educator runs.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.educator import run_finance_educator
from agents.personalizer import run_personalizer
from agents.planner import run_planner
from agents.responsible_ai import run_responsible_ai
from graph.state import GraphState
from tools.calculator import run_calculator_tool
from tools.finance import run_finance_tool
from tools.government import run_government_tool
from utils.exceptions import SchemeEducatorError
from utils.logger import setup_logger

logger = setup_logger(__name__)


# --- Node implementations ---


async def planner_node(state: GraphState) -> dict[str, Any]:
    """Run the Planner agent and store its decision in state."""
    plan = await run_planner(
        user_message=state["user_message"],
        user_profile=state["user_profile"],
        chat_history=state.get("chat_history", []),
    )
    return {"planner_output": plan.to_dict()}


async def _run_single_tool(
    tool_name: str, query: str
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Run one tool, returning (name, result_or_none, error_message_or_none)."""
    try:
        if tool_name == "government":
            result = await run_government_tool(query)
        elif tool_name == "finance":
            result = await run_finance_tool(query)
        elif tool_name == "calculator":
            result = await run_calculator_tool(query)
        else:
            return tool_name, None, f"Unknown tool '{tool_name}'"
        return tool_name, result, None
    except SchemeEducatorError as exc:
        logger.error("Tool '%s' failed: %s", tool_name, exc.message)
        return tool_name, None, exc.message
    except Exception as exc:  # noqa: BLE001 - defensive boundary around external calls
        logger.exception("Unexpected error running tool '%s'", tool_name)
        return tool_name, None, f"Unexpected error: {exc}"


async def tool_router_node(state: GraphState) -> dict[str, Any]:
    """
    Dynamically execute only the tools selected by the planner, concurrently.

    Populates `tool_data` with successful results keyed by tool name, and
    `tool_errors` with error messages for any tool that failed. A tool
    failure never aborts the graph — the Finance Educator is told about
    missing data and can still answer from general knowledge.
    """
    selected_tools = state.get("planner_output", {}).get("tools", [])
    query = state["user_message"]

    if not selected_tools:
        return {"tool_data": {}, "tool_errors": {}}

    results = await asyncio.gather(*(_run_single_tool(tool, query) for tool in selected_tools))

    tool_data: dict[str, Any] = {}
    tool_errors: dict[str, str] = {}

    for tool_name, result, error in results:
        if error is not None:
            tool_errors[tool_name] = error
        else:
            tool_data[tool_name] = result

    return {"tool_data": tool_data, "tool_errors": tool_errors}


async def finance_educator_node(state: GraphState) -> dict[str, Any]:
    """Run the Finance Educator agent using planner output + tool data."""
    educator_result = await run_finance_educator(
        user_message=state["user_message"],
        planner_output=state.get("planner_output", {}),
        tool_data={
            "results": state.get("tool_data", {}),
            "errors": state.get("tool_errors", {}),
        },
        user_profile=state["user_profile"],
        chat_history=state.get("chat_history", []),
    )
    return {"educator_output": educator_result.to_dict()}


async def responsible_ai_node(state: GraphState) -> dict[str, Any]:
    """Run the Responsible AI safety review on the Finance Educator's draft."""
    draft_answer = state.get("educator_output", {}).get("answer", "")
    review_result = await run_responsible_ai(draft_answer)
    return {"responsible_ai_output": review_result.to_dict()}


async def personalizer_node(state: GraphState) -> dict[str, Any]:
    """
    Run the Personalizer agent (always, for consistent presentation), then
    set the final answer/next_topics for the response.
    """
    reviewed_answer = state.get("responsible_ai_output", {}).get("answer", "")
    next_topics = state.get("educator_output", {}).get("next_topics", [])

    personalized = await run_personalizer(
        reviewed_answer=reviewed_answer,
        next_topics=next_topics,
        user_profile=state["user_profile"],
    )

    return {
        "personalizer_output": personalized.to_dict(),
        "final_answer": personalized.answer,
        "final_next_topics": personalized.next_topics,
    }


# --- Graph construction ---


def build_graph():
    """
    Build and compile the LangGraph workflow.

    Returns a compiled graph whose `.ainvoke(state)` runs the full
    pipeline asynchronously.
    """
    graph = StateGraph(GraphState)

    graph.add_node("planner", planner_node)
    graph.add_node("tool_router", tool_router_node)
    graph.add_node("finance_educator", finance_educator_node)
    graph.add_node("responsible_ai", responsible_ai_node)
    graph.add_node("personalizer", personalizer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "tool_router")
    graph.add_edge("tool_router", "finance_educator")
    graph.add_edge("finance_educator", "responsible_ai")
    graph.add_edge("responsible_ai", "personalizer")
    graph.add_edge("personalizer", END)

    return graph.compile()


# Module-level compiled graph singleton, built once at import time.
_compiled_graph = None


def get_compiled_graph():
    """Lazily build and cache the compiled graph."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
