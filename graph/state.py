"""
Shared state schema for the LangGraph workflow.

LangGraph passes a single state dict between nodes. Each node reads what
it needs and returns a partial update that gets merged into the state.
"""

from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    # --- Input ---
    user_id: str
    user_message: str
    user_profile: dict[str, Any]
    chat_history: list[dict[str, Any]]

    # --- Planner stage ---
    planner_output: dict[str, Any]
    # shape: {"tools": [...], "reason": str, "needs_personalization": bool}

    # --- Tool stage ---
    tool_data: dict[str, Any]
    # shape: {"government": {...}, "finance": {...}, "calculator": {...}}
    tool_errors: dict[str, str]
    # tool_name -> error message, populated on partial tool failure

    # --- Finance Educator stage ---
    educator_output: dict[str, Any]
    # shape: {"answer": str, "next_topics": [...]}

    # --- Responsible AI stage ---
    responsible_ai_output: dict[str, Any]
    # shape: {"answer": str, "was_rewritten": bool, "issues_found": [...]}

    # --- Personalizer stage ---
    personalizer_output: dict[str, Any]
    # shape: {"answer": str, "next_topics": [...]}

    # --- Final ---
    final_answer: str
    final_next_topics: list[str]
