"""
Government Scheme Tool.

Reads the local MyScheme JSON dataset and answers structured queries about
schemes: search, eligibility, benefits, documents, and official links.
This tool does NOT call an LLM and does NOT add any explanation — it
returns structured data only, as specified.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from pathlib import Path
from typing import Any

import orjson

from config import get_settings
from utils.exceptions import SchemeNotFoundError
from utils.helpers import normalize_text
from utils.logger import setup_logger

logger = setup_logger(__name__)


@lru_cache
def _load_schemes() -> list[dict[str, Any]]:
    """Load and cache the local scheme dataset from disk."""
    settings = get_settings()
    data_path = Path(settings.myscheme_data_path)
    if not data_path.is_absolute():
        data_path = Path(__file__).resolve().parent.parent / data_path

    if not data_path.exists():
        logger.error("MyScheme dataset not found at %s", data_path)
        return []

    raw = data_path.read_bytes()
    parsed = orjson.loads(raw)
    return parsed.get("schemes", [])


# Generic words that appear across almost every scheme description and
# would otherwise dominate matching without adding any real signal.
_STOPWORDS = {
    "scheme", "schemes", "for", "the", "and", "with", "what", "which",
    "tell", "about", "give", "show", "find", "search", "government",
    "yojana", "plan", "plans", "india", "indian",
}


def _query_score(scheme: dict[str, Any], query_terms: list[str]) -> int:
    """
    Relevance score = number of distinct query terms found in the scheme's
    combined text, weighted higher for name/tag matches than summary
    matches, so a query like "pension" ranks pension schemes above
    insurance schemes that merely mention "retirement" in passing.
    """
    name_and_tags = normalize_text(
        scheme.get("name", "") + " " + scheme.get("category", "") + " "
        + " ".join(scheme.get("tags", []))
    )
    summary = normalize_text(scheme.get("summary", ""))

    score = 0
    for term in query_terms:
        if term in name_and_tags:
            score += 2
        elif term in summary:
            score += 1
    return score


async def search_schemes(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search schemes by free-text query, ranked by relevance score."""
    # Dataset load is sync/cached, but we keep this function async so it
    # composes cleanly with the rest of the async pipeline.
    schemes = await asyncio.to_thread(_load_schemes)

    normalized_query = normalize_text(query)
    query_terms = [
        term for term in normalized_query.split()
        if len(term) > 2 and term not in _STOPWORDS
    ]

    if not query_terms:
        return []

    scored = [(s, _query_score(s, query_terms)) for s in schemes]
    matches_with_scores = [(s, score) for s, score in scored if score > 0]
    matches_with_scores.sort(key=lambda pair: pair[1], reverse=True)
    matches = [s for s, _ in matches_with_scores]

    results = matches[:limit]

    return [
        {
            "id": s["id"],
            "name": s["name"],
            "category": s["category"],
            "summary": s["summary"],
            "tags": s.get("tags", []),
        }
        for s in results
    ]


async def get_scheme_details(scheme_id: str) -> dict[str, Any]:
    """Fetch full structured details for a single scheme by id."""
    schemes = await asyncio.to_thread(_load_schemes)
    for scheme in schemes:
        if scheme["id"] == scheme_id:
            return scheme

    raise SchemeNotFoundError(
        f"No scheme found with id '{scheme_id}'.", context={"scheme_id": scheme_id}
    )


async def get_eligibility(scheme_id: str) -> dict[str, Any]:
    """Return only the eligibility section for a scheme."""
    scheme = await get_scheme_details(scheme_id)
    return {"id": scheme["id"], "name": scheme["name"], "eligibility": scheme["eligibility"]}


async def get_benefits(scheme_id: str) -> dict[str, Any]:
    """Return only the benefits section for a scheme."""
    scheme = await get_scheme_details(scheme_id)
    return {"id": scheme["id"], "name": scheme["name"], "benefits": scheme["benefits"]}


async def get_documents(scheme_id: str) -> dict[str, Any]:
    """Return only the required-documents section for a scheme."""
    scheme = await get_scheme_details(scheme_id)
    return {
        "id": scheme["id"],
        "name": scheme["name"],
        "documents_required": scheme["documents_required"],
    }


async def get_official_link(scheme_id: str) -> dict[str, Any]:
    """Return only the official link for a scheme."""
    scheme = await get_scheme_details(scheme_id)
    return {"id": scheme["id"], "name": scheme["name"], "official_link": scheme["official_link"]}


async def run_government_tool(query: str) -> dict[str, Any]:
    """
    Entry point used by the LangGraph node.

    Searches for relevant schemes based on the free-text query and returns
    full structured details for the top matches, so the Finance Educator
    has eligibility/benefits/documents/links available without a second
    round trip.
    """
    matches = await search_schemes(query, limit=3)
    detailed = []
    for match in matches:
        try:
            detailed.append(await get_scheme_details(match["id"]))
        except SchemeNotFoundError:
            continue  # Defensive: dataset/index mismatch should not crash the request

    return {
        "query": query,
        "result_count": len(detailed),
        "schemes": detailed,
    }
