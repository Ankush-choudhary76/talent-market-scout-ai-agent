"""LangChain @tool for fetching real job postings from the Adzuna Jobs API."""

from __future__ import annotations

import time
from typing import Any
import httpx
from langchain_core.tools import tool

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"


@tool
def search_adzuna_jobs(
    title: str,
    location: str,
    country: str = "in",
    page: int = 1,
    results_per_page: int = 25,
    max_days_old: int = 30,
) -> dict[str, Any]:
    """Search real job postings using the Adzuna Jobs API.

    Args:
        title: Job title or keywords to search for (e.g., "Data Analyst").
        location: City, state, or region (e.g., "Bangalore", "Texas").
        country: 2-letter Adzuna country code ("in", "us", "gb", "ca", "au", "de", "sg").
        page: 1-based page number for pagination.
        results_per_page: Number of results per page (max 50).
        max_days_old: Maximum age of postings in days.

    Returns:
        Dictionary with keys: "ok" (bool), "results" (list of raw job dicts),
        "count" (total available), "error" (optional error message).
    """
    settings = get_settings()
    if (
        not settings.adzuna_app_id or not settings.adzuna_app_key
        or settings.adzuna_app_id.startswith("your_") or settings.adzuna_app_key.startswith("your_")
    ):
        return {
            "ok": False,
            "results": [],
            "count": 0,
            "error": (
                "Adzuna API credentials missing. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
            ),
        }

    country_code = (country or settings.adzuna_default_country or "in").lower()
    per_page = max(1, min(results_per_page, 50))
    url = f"{ADZUNA_BASE_URL}/{country_code}/search/{page}"
    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": title,
        "where": location,
        "results_per_page": per_page,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }

    max_attempts = 3
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        try:
            with httpx.Client(timeout=settings.api_timeout_seconds) as client:
                resp = client.get(url, params=params)

            if resp.status_code == 200:
                data = resp.json()
                results = data.get("results", [])
                count = data.get("count", len(results))
                logger.info(
                    "Adzuna fetched %d postings (total=%s) for title='%s', location='%s', page=%d",
                    len(results),
                    count,
                    title,
                    location,
                    page,
                )
                return {"ok": True, "results": results, "count": count, "error": None}

            if resp.status_code in (429, 500, 502, 503, 504):
                last_error = f"Adzuna HTTP {resp.status_code}"
                logger.warning("Attempt %d/%d failed: %s", attempt, max_attempts, last_error)
                if attempt < max_attempts:
                    time.sleep(1.0 * attempt)
                continue

            last_error = f"Adzuna HTTP {resp.status_code}"
            logger.error("Adzuna non-retryable error: %s", last_error)
            break

        except httpx.TimeoutException:
            last_error = f"Adzuna API request timed out after {settings.api_timeout_seconds}s"
            logger.warning("Attempt %d/%d timed out", attempt, max_attempts)
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)
        except Exception as exc:
            last_error = f"Adzuna API error: {type(exc).__name__}"
            logger.warning("Unexpected error calling Adzuna API: %s", type(exc).__name__)
            break

    return {"ok": False, "results": [], "count": 0, "error": last_error}
