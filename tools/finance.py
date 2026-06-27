"""
Finance Tool.

Wraps the public MFAPI (https://www.mfapi.in/) to fetch mutual fund NAV
data, derive simple trend information, and compute CAGR between two NAV
points. Returns structured JSON only — no explanation, no LLM.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import httpx

from config import get_settings
from utils.exceptions import MFAPIError, MFAPITimeoutError
from utils.helpers import safe_float
from utils.logger import setup_logger

logger = setup_logger(__name__)

_DATE_FORMAT = "%d-%m-%Y"  # MFAPI returns dates like "28-06-2024"


async def _fetch_scheme_data(scheme_code: str) -> dict[str, Any]:
    """Call MFAPI for a given scheme code and return the raw JSON payload."""
    settings = get_settings()
    url = f"{settings.mfapi_base_url.rstrip('/')}/{scheme_code}"

    try:
        async with httpx.AsyncClient(timeout=settings.mfapi_timeout_seconds) as client:
            response = await client.get(url)
            response.raise_for_status()
            return response.json()
    except httpx.TimeoutException as exc:
        raise MFAPITimeoutError(
            f"MFAPI request timed out for scheme code '{scheme_code}'.",
            context={"scheme_code": scheme_code},
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise MFAPIError(
            f"MFAPI returned an error for scheme code '{scheme_code}': "
            f"HTTP {exc.response.status_code}.",
            context={"scheme_code": scheme_code, "status_code": exc.response.status_code},
        ) from exc
    except httpx.HTTPError as exc:
        raise MFAPIError(
            f"MFAPI request failed for scheme code '{scheme_code}': {exc}",
            context={"scheme_code": scheme_code},
        ) from exc


def _parse_nav_date(date_str: str) -> datetime:
    return datetime.strptime(date_str, _DATE_FORMAT)


async def search_scheme_by_name(fund_name: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search MFAPI's scheme directory by fund name."""
    settings = get_settings()
    search_url = "https://api.mfapi.in/mf/search"

    try:
        async with httpx.AsyncClient(timeout=settings.mfapi_timeout_seconds) as client:
            response = await client.get(search_url, params={"q": fund_name})
            response.raise_for_status()
            results = response.json()
    except httpx.TimeoutException as exc:
        raise MFAPITimeoutError(
            f"MFAPI search timed out for fund name '{fund_name}'.",
            context={"fund_name": fund_name},
        ) from exc
    except httpx.HTTPError as exc:
        raise MFAPIError(
            f"MFAPI search failed for fund name '{fund_name}': {exc}",
            context={"fund_name": fund_name},
        ) from exc

    return results[:limit] if isinstance(results, list) else []


async def get_current_nav(scheme_code: str) -> dict[str, Any]:
    """Return the latest available NAV for a scheme code."""
    data = await _fetch_scheme_data(scheme_code)
    nav_history = data.get("data", [])

    if not nav_history:
        raise MFAPIError(
            f"No NAV data available for scheme code '{scheme_code}'.",
            context={"scheme_code": scheme_code},
        )

    latest = nav_history[0]
    return {
        "scheme_code": scheme_code,
        "scheme_name": data.get("meta", {}).get("scheme_name"),
        "nav": safe_float(latest.get("nav")),
        "date": latest.get("date"),
    }


async def get_historical_nav(scheme_code: str, num_points: int = 30) -> dict[str, Any]:
    """Return the most recent `num_points` NAV entries for a scheme code."""
    data = await _fetch_scheme_data(scheme_code)
    nav_history = data.get("data", [])[:num_points]

    return {
        "scheme_code": scheme_code,
        "scheme_name": data.get("meta", {}).get("scheme_name"),
        "history": [
            {"date": entry.get("date"), "nav": safe_float(entry.get("nav"))}
            for entry in nav_history
        ],
    }


def _compute_cagr(start_value: float, end_value: float, years: float) -> float:
    """Compound Annual Growth Rate, as a percentage."""
    if start_value <= 0 or years <= 0:
        return 0.0
    return (((end_value / start_value) ** (1 / years)) - 1) * 100


async def get_cagr(scheme_code: str, years: int = 3) -> dict[str, Any]:
    """
    Approximate CAGR for a scheme over the given number of years, using the
    latest NAV and the NAV closest to `years` ago found in MFAPI's history.
    """
    data = await _fetch_scheme_data(scheme_code)
    nav_history = data.get("data", [])

    if len(nav_history) < 2:
        raise MFAPIError(
            f"Not enough NAV history to compute CAGR for scheme code '{scheme_code}'.",
            context={"scheme_code": scheme_code},
        )

    latest_entry = nav_history[0]
    latest_date = _parse_nav_date(latest_entry["date"])
    latest_nav = safe_float(latest_entry.get("nav"))

    target_date = latest_date.replace(year=latest_date.year - years)

    closest_entry = min(
        nav_history,
        key=lambda entry: abs((_parse_nav_date(entry["date"]) - target_date).days),
    )
    closest_nav = safe_float(closest_entry.get("nav"))
    actual_years = abs((latest_date - _parse_nav_date(closest_entry["date"])).days) / 365.25

    cagr_percent = _compute_cagr(closest_nav, latest_nav, actual_years) if actual_years > 0 else 0.0

    return {
        "scheme_code": scheme_code,
        "scheme_name": data.get("meta", {}).get("scheme_name"),
        "start_date": closest_entry.get("date"),
        "start_nav": closest_nav,
        "end_date": latest_entry.get("date"),
        "end_nav": latest_nav,
        "approx_years": round(actual_years, 2),
        "cagr_percent": round(cagr_percent, 2),
    }


def _derive_trend(history: list[dict[str, Any]]) -> str:
    """Classify a simple up/down/flat trend from a chronological NAV list."""
    if len(history) < 2:
        return "insufficient_data"

    start_nav = history[-1]["nav"]  # oldest of the slice (history is newest-first)
    end_nav = history[0]["nav"]  # most recent

    if start_nav <= 0:
        return "insufficient_data"

    change_percent = ((end_nav - start_nav) / start_nav) * 100
    if change_percent > 1:
        return "upward"
    if change_percent < -1:
        return "downward"
    return "flat"


async def get_trend(scheme_code: str, num_points: int = 30) -> dict[str, Any]:
    """Return a simple trend classification over the recent NAV window."""
    historical = await get_historical_nav(scheme_code, num_points=num_points)
    trend = _derive_trend(historical["history"])

    return {
        "scheme_code": scheme_code,
        "scheme_name": historical["scheme_name"],
        "window_points": len(historical["history"]),
        "trend": trend,
    }


_SCHEME_CODE_PATTERN = re.compile(r"\b\d{5,7}\b")


def _extract_scheme_code(query: str) -> str | None:
    """Best-effort extraction of an explicit MFAPI scheme code from free text."""
    match = _SCHEME_CODE_PATTERN.search(query)
    return match.group(0) if match else None


async def run_finance_tool(query: str) -> dict[str, Any]:
    """
    Entry point used by the LangGraph node.

    If the query contains an explicit MFAPI scheme code, fetch current NAV,
    trend, and CAGR for it directly. Otherwise, search by name and surface
    candidate matches for the Finance Educator / user to disambiguate,
    since MFAPI requires a scheme code for actual NAV data.
    """
    scheme_code = _extract_scheme_code(query)

    if scheme_code:
        current = await get_current_nav(scheme_code)
        trend = await get_trend(scheme_code)
        cagr = await get_cagr(scheme_code)
        return {
            "query": query,
            "resolved_scheme_code": scheme_code,
            "current_nav": current,
            "trend": trend,
            "cagr": cagr,
        }

    candidates = await search_scheme_by_name(query, limit=5)
    return {
        "query": query,
        "resolved_scheme_code": None,
        "candidate_funds": candidates,
        "note": (
            "No specific scheme code was found in the query. Returning name-based "
            "candidates; a scheme code is required to fetch NAV/CAGR/trend."
        ),
    }
