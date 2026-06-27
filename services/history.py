"""
In-memory chat history.

Per the spec, history is in-memory for now (no database). The public
surface (add_message / get_history / clear_history) is intentionally small
so this can later be backed by Redis/Postgres without changing callers.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from typing import Deque

from utils.helpers import now_iso


class ChatHistoryService:
    """Async-safe in-memory chat history, capped per-user."""

    def __init__(self, max_messages: int = 20) -> None:
        self._max_messages = max_messages
        self._history: dict[str, Deque[dict]] = defaultdict(
            lambda: deque(maxlen=self._max_messages)
        )
        self._lock = asyncio.Lock()

    async def add_message(self, user_id: str, role: str, content: str) -> None:
        """Append a message to a user's history. role is 'user' or 'assistant'."""
        async with self._lock:
            self._history[user_id].append(
                {"role": role, "content": content, "timestamp": now_iso()}
            )

    async def get_history(self, user_id: str) -> list[dict]:
        """Return the user's recent history, oldest first."""
        async with self._lock:
            return list(self._history.get(user_id, []))

    async def clear_history(self, user_id: str) -> None:
        """Erase a user's chat history."""
        async with self._lock:
            self._history.pop(user_id, None)


# Module-level singleton so all requests share the same in-memory store
# within this process.
_history_service = ChatHistoryService()


def get_history_service() -> ChatHistoryService:
    """FastAPI-dependency-friendly accessor for the shared history service."""
    return _history_service
