"""Modular job fetching, normalization, and cursor-based pagination service."""

from __future__ import annotations

import hashlib
from typing import Any
from app.schemas.market_brief import JobPosting
from app.tools.adzuna_tool import search_adzuna_jobs
from app.tools.jobicy_tool import search_jobicy_jobs
from app.utils.logging import get_logger
from app.utils.normalization import deduplicate_postings, infer_currency_for_country

logger = get_logger(__name__)


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _normalize_salary_period(raw_period: Any) -> str:
    if not raw_period:
        return "unknown"
    p = str(raw_period).strip().lower()
    if p in ("year", "yearly", "annual", "annually"):
        return "annual"
    if p in ("month", "monthly"):
        return "monthly"
    if p in ("hour", "hourly"):
        return "hourly"
    return "unknown"


def normalize_jobicy_record(raw: dict[str, Any]) -> JobPosting:
    """Convert a raw Jobicy API result dict into a normalized JobPosting."""
    posting_id = str(raw.get("id") or "")
    if not posting_id:
        seed = f"{raw.get('jobTitle', '')}|{raw.get('url', '')}"
        posting_id = hashlib.md5(seed.encode("utf-8")).hexdigest()[:12]

    sal_min = _parse_float(raw.get("salaryMin"))
    sal_max = _parse_float(raw.get("salaryMax"))
    sal_currency = raw.get("salaryCurrency") or ("USD" if (sal_min or sal_max) else None)
    sal_period = _normalize_salary_period(raw.get("salaryPeriod"))
    if (sal_min is not None or sal_max is not None) and sal_period == "unknown":
        # Jobicy's salaryMin/salaryMax are annual when period is omitted, but we never assume
        sal_period = "unknown"

    job_type_raw = raw.get("jobType")
    if isinstance(job_type_raw, list):
        employment_type = ", ".join(str(x) for x in job_type_raw if x) or None
    else:
        employment_type = str(job_type_raw) if job_type_raw else None

    return JobPosting(
        posting_id=posting_id,
        title=str(raw.get("jobTitle") or "Untitled Role").strip(),
        company=str(raw.get("companyName") or "Unknown").strip() or "Unknown",
        location=str(raw.get("jobGeo") or "Remote").strip() or "Remote",
        description=str(raw.get("jobDescription") or raw.get("jobExcerpt") or "").strip(),
        salary_min=sal_min,
        salary_max=sal_max,
        salary_currency=str(sal_currency).upper() if sal_currency else None,
        salary_period=sal_period,  # type: ignore[arg-type]
        salary_is_predicted=False,
        posted_date=raw.get("pubDate"),
        url=raw.get("url"),
        source="jobicy",
        employment_type=employment_type,
    )


def normalize_adzuna_record(raw: dict[str, Any], country_code: str) -> JobPosting:
    """Convert a raw Adzuna API result dict into a normalized JobPosting."""
    posting_id = str(raw.get("id") or "")
    if not posting_id:
        seed = f"{raw.get('title', '')}|{raw.get('redirect_url', '')}"
        posting_id = hashlib.md5(seed.encode("utf-8")).hexdigest()[:12]

    company_obj = raw.get("company") or {}
    company = (
        company_obj.get("display_name", "Unknown")
        if isinstance(company_obj, dict)
        else str(company_obj or "Unknown")
    )
    loc_obj = raw.get("location") or {}
    location = (
        loc_obj.get("display_name", "Unknown")
        if isinstance(loc_obj, dict)
        else str(loc_obj or "Unknown")
    )
    salary_min = _parse_float(raw.get("salary_min"))
    salary_max = _parse_float(raw.get("salary_max"))
    salary_period = "annual" if (salary_min is not None or salary_max is not None) else "unknown"
    currency = infer_currency_for_country(country_code)

    return JobPosting(
        posting_id=posting_id,
        title=str(raw.get("title") or "Untitled Role").strip(),
        company=company.strip() or "Unknown",
        location=location.strip() or "Unknown",
        description=str(raw.get("description") or "").strip(),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=currency if (salary_min is not None or salary_max is not None) else None,
        salary_period=salary_period,  # type: ignore[arg-type]
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        posted_date=raw.get("created"),
        url=raw.get("redirect_url"),
        source="adzuna",
        employment_type=raw.get("contract_type") or raw.get("contract_time"),
    )


def fetch_postings_for_titles(
    titles: list[str],
    location: str,
    country_code: str = "us",
    target_postings: int = 50,
    max_days_old: int = 30,
    provider: str = "jobicy",
) -> tuple[list[JobPosting], list[str], list[str]]:
    """Fetch and deduplicate postings across titles using modular provider dispatch.

    Currently supports `jobicy` (with `nextCursor` pagination). Designed so
    additional providers (e.g., Greenhouse, Lever) can be plugged in cleanly.

    Returns:
        (unique_postings, queries_executed, errors)
    """
    if provider == "adzuna":
        collected: list[JobPosting] = []
        queries_executed: list[str] = []
        errors: list[str] = []
        for title in titles:
            if len(deduplicate_postings(collected)) >= target_postings:
                break
            for page in range(1, 4):
                q_label = f"adzuna: title='{title}' | loc='{location}' | page={page}"
                queries_executed.append(q_label)
                resp = search_adzuna_jobs.invoke(
                    {
                        "title": title,
                        "location": location,
                        "country": country_code,
                        "page": page,
                        "results_per_page": 25,
                        "max_days_old": max_days_old,
                    }
                )
                if not resp.get("ok"):
                    errors.append(f"{q_label}: {resp.get('error') or 'Unknown Adzuna error'}")
                    break
                raw_results = resp.get("results") or []
                if not raw_results:
                    break
                for raw in raw_results:
                    collected.append(normalize_adzuna_record(raw, country_code))
                if len(raw_results) < 25 or len(deduplicate_postings(collected)) >= target_postings:
                    break
        return deduplicate_postings(collected), queries_executed, errors

    if provider != "jobicy":
        return [], [], [f"Unsupported job provider: {provider}"]

    collected: list[JobPosting] = []
    queries_executed: list[str] = []
    errors: list[str] = []

    per_page = 25
    max_pages_per_title = 3

    for title in titles:
        if len(deduplicate_postings(collected)) >= target_postings:
            break

        cursor: str | None = None
        for page_num in range(1, max_pages_per_title + 1):
            query_label = f"jobicy: tag='{title}' | geo='{location}' | page={page_num}"
            queries_executed.append(query_label)

            resp = search_jobicy_jobs.invoke(
                {
                    "title": title,
                    "location": location,
                    "count": per_page,
                    "cursor": cursor,
                }
            )

            if not resp.get("ok"):
                err = resp.get("error") or "Unknown Jobicy API error"
                errors.append(f"{query_label}: {err}")
                break

            raw_jobs = resp.get("jobs") or []
            if not raw_jobs:
                break

            for raw in raw_jobs:
                collected.append(normalize_jobicy_record(raw))

            cursor = resp.get("next_cursor")
            if not cursor or len(deduplicate_postings(collected)) >= target_postings:
                break

    unique = deduplicate_postings(collected)
    logger.info("Jobicy fetched %d raw postings -> %d unique postings", len(collected), len(unique))
    return unique, queries_executed, errors
