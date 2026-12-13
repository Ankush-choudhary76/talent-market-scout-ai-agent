"""Tests for salary normalization and statistical calculations."""

from app.schemas.market_brief import JobPosting
from app.services.salary_analyser import analyse_salaries


def test_salary_normalization_and_percentiles():
    postings = [
        JobPosting(posting_id="1", title="DA", salary_min=1000000, salary_max=1000000, salary_currency="INR", salary_period="annual"),
        JobPosting(posting_id="2", title="DA", salary_min=100000, salary_max=100000, salary_currency="INR", salary_period="monthly"),  # 1,200,000
        JobPosting(posting_id="3", title="DA", salary_min=500, salary_max=500, salary_currency="INR", salary_period="hourly"),  # 1,040,000
        JobPosting(posting_id="4", title="DA", salary_min=500000, salary_max=500000, salary_currency="INR", salary_period="unknown"),  # excluded
        JobPosting(posting_id="5", title="DA"),  # missing, excluded
    ]
    stats = analyse_salaries(postings, target_currency="INR")
    assert stats.observation_count == 3
    assert stats.excluded_count == 2
    assert stats.disclosure_rate_pct == 60.0
    assert stats.min_salary == 1000000.0
    assert stats.median_salary == 1040000.0
    assert stats.max_salary == 1200000.0
    assert stats.p25_salary is not None
    assert stats.p75_salary is not None


def test_salary_empty_postings():
    stats = analyse_salaries([], target_currency="USD")
    assert stats.observation_count == 0
    assert stats.disclosure_rate_pct == 0.0
