"""Small, reusable, side-effect-free utility functions used across the app."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import orjson


def now_iso() -> str:
    """Current UTC timestamp in ISO-8601 format."""
    return datetime.utcnow().isoformat() + "Z"


def to_json_bytes(data: Any) -> bytes:
    """Serialize Python data to JSON bytes using orjson (fast path)."""
    return orjson.dumps(data)


def from_json_bytes(raw: bytes | str) -> Any:
    """Deserialize JSON bytes/str using orjson."""
    return orjson.loads(raw)


def normalize_text(text: str) -> str:
    """Lowercase, trim, and collapse internal whitespace for fuzzy matching."""
    return re.sub(r"\s+", " ", text.strip().lower())


def safe_float(value: Any, default: float = 0.0) -> float:
    """Best-effort float conversion that never raises."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a numeric value into [low, high]."""
    return max(low, min(high, value))


def truncate(text: str, max_len: int = 4000) -> str:
    """Truncate text to a maximum length, adding an ellipsis if cut."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


def chunk_list(items: list[Any], size: int) -> list[list[Any]]:
    """Split a list into chunks of at most `size` elements."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    return [items[i : i + size] for i in range(0, len(items), size)]
