"""LangChain @tool for fetching real remote job postings from Jobicy's free public API."""

from __future__ import annotations

import time
from typing import Any, Optional
import requests
from langchain_core.tools import tool

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

JOBICY_API_URL = "https://jobicy.com/api/jobs"

# Jobicy only supports broad country/region slugs for `geo`, not city names.
SUPPORTED_JOBICY_GEOS = {
    "usa", "uk", "canada", "europe", "germany", "france", "spain",
    "australia", "apac", "latam", "emea", "brazil", "mexico",
}


@tool
def search_jobicy_jobs(
    title: str,
    location: str = "",
    count: int = 25,
    cursor: Optional[str] = None,
) -> dict[str, Any]:
    """Search real remote job postings using Jobicy's free public Jobs API.

    Note: Jobicy primarily indexes remote jobs; geographic filtering is best-effort.

    Args:
        title: Job title or keywords to search for (e.g., "Data Analyst").
        location: Optional geographic region/country filter (e.g., "USA", "Europe").
        count: Number of results per page (1 to 50).
        cursor: Optional pagination cursor (`nextCursor` from previous response).

    Returns:
        Dictionary with keys: "ok" (bool), "jobs" (list of raw job dicts),
        "next_cursor" (optional str), "error" (optional error message).
    """
    settings = get_settings()
    params: dict[str, Any] = {
        "count": max(1, min(count, 50)),
        "tag": title,
    }
    loc_lower = (location or "").strip().lower()
    if loc_lower in SUPPORTED_JOBICY_GEOS:
        params["geo"] = loc_lower
    if cursor:
        params["cursor"] = cursor

    max_attempts = 3
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(
                JOBICY_API_URL,
                params=params,
                timeout=settings.api_timeout_seconds,
                headers={"Accept": "application/json", "User-Agent": "TalentMarketScout/1.0"},
            )

            if resp.status_code == 200:
                data = resp.json()
                jobs = data.get("jobs") or []
                next_cursor = data.get("nextCursor")
                logger.info(
                    "Jobicy fetched %d postings for tag='%s', geo='%s', cursor=%s",
                    len(jobs),
                    title,
                    location,
                    cursor,
                )
                return {
                    "ok": True,
                    "jobs": jobs,
                    "next_cursor": next_cursor,
                    "error": None,
                }

            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = f"Jobicy HTTP {resp.status_code}: {resp.text[:200]}"
                logger.warning("Attempt %d/%d failed: %s", attempt, max_attempts, last_error)
                if attempt < max_attempts:
                    time.sleep(1.0 * attempt)
                continue

            last_error = f"Jobicy HTTP {resp.status_code}: {resp.text[:200]}"
            logger.error("Jobicy non-retryable error: %s", last_error)
            break

        except requests.Timeout:
            last_error = f"Jobicy API request timed out after {settings.api_timeout_seconds}s"
            logger.warning("Attempt %d/%d timed out", attempt, max_attempts)
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)
        except requests.RequestException as exc:
            last_error = f"Jobicy API request error: {exc}"
            logger.exception("Request error calling Jobicy API")
            break
        except ValueError as exc:
            last_error = f"Jobicy API invalid JSON response: {exc}"
            logger.error(last_error)
            break

    return {"ok": False, "jobs": [], "next_cursor": None, "error": last_error}
