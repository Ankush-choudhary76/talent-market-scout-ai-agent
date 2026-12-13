"""Salary normalization and statistical analysis service."""

from __future__ import annotations

import pandas as pd
from app.schemas.market_brief import JobPosting, SalaryStatistics

PERIOD_MULTIPLIERS: dict[str, float] = {
    "annual": 1.0,
    "monthly": 12.0,
    "hourly": 2080.0,
}


def _annualize_salary(posting: JobPosting) -> float | None:
    """Return annualized midpoint salary if period is known and values are valid."""
    if posting.salary_period not in PERIOD_MULTIPLIERS:
        return None

    low = posting.salary_min
    high = posting.salary_max
    if low is None and high is None:
        return None

    if low is not None and high is not None:
        if low <= 0 and high <= 0:
            return None
        mid = (low + high) / 2.0
    else:
        mid = low if low is not None else high

    if mid is None or mid <= 0:
        return None

    return mid * PERIOD_MULTIPLIERS[posting.salary_period]


def analyse_salaries(
    postings: list[JobPosting],
    target_currency: str = "INR",
) -> SalaryStatistics:
    """Compute salary statistics in a single currency and annual period.

    Excludes postings with missing or unknown salary periods and discloses
    the exact observation count.
    """
    total = len(postings)
    if total == 0:
        return SalaryStatistics(
            currency=target_currency,
            period="annual",
            observation_count=0,
            total_postings=0,
            disclosure_rate_pct=0.0,
            excluded_count=0,
            notes="No job postings available for salary analysis.",
        )

    valid_salaries: list[float] = []
    excluded = 0

    for p in postings:
        if p.salary_currency and p.salary_currency.upper() != target_currency.upper():
            excluded += 1
            continue
        ann = _annualize_salary(p)
        if ann is None:
            excluded += 1
            continue
        valid_salaries.append(ann)

    obs_count = len(valid_salaries)
    disclosure_rate = round((obs_count / total) * 100.0, 1)

    if obs_count == 0:
        return SalaryStatistics(
            currency=target_currency,
            period="annual",
            observation_count=0,
            total_postings=total,
            disclosure_rate_pct=0.0,
            excluded_count=excluded,
            notes=(
                f"None of the {total} postings disclosed a usable {target_currency} "
                "salary with a known period."
            ),
        )

    series = pd.Series(valid_salaries, dtype="float64")
    return SalaryStatistics(
        currency=target_currency,
        period="annual",
        observation_count=obs_count,
        total_postings=total,
        disclosure_rate_pct=disclosure_rate,
        min_salary=round(float(series.min()), 2),
        max_salary=round(float(series.max()), 2),
        median_salary=round(float(series.median()), 2),
        p25_salary=round(float(series.quantile(0.25)), 2),
        p75_salary=round(float(series.quantile(0.75)), 2),
        excluded_count=excluded,
        notes=(
            f"Based on {obs_count} of {total} postings ({disclosure_rate}% disclosure). "
            f"{excluded} postings excluded due to missing or unknown salary period."
        ),
    )
