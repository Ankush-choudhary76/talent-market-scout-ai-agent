"""Tests for Pydantic schemas and validation."""

import pytest
from pydantic import ValidationError
from app.schemas.market_brief import (
    DemandSummary,
    HiringOutlook,
    HiringRequest,
    MarketBrief,
    MarketRecommendation,
    RunNotes,
    SalaryStatistics,
)


def test_hiring_request_valid():
    req = HiringRequest(role="Data Analyst", location="Bangalore")
    assert req.role == "Data Analyst"
    assert req.target_postings == 50


def test_hiring_request_empty_role_fails():
    with pytest.raises(ValidationError):
        HiringRequest(role="", location="Bangalore")


def test_market_brief_validation():
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary="Strong demand for Data Analysts in Bangalore.",
        demand=DemandSummary(total_postings=10, unique_employers=5),
        salary_statistics=SalaryStatistics(
            currency="INR",
            observation_count=5,
            total_postings=10,
            disclosure_rate_pct=50.0,
            min_salary=600000,
            max_salary=1500000,
            median_salary=1000000,
            p25_salary=800000,
            p75_salary=1200000,
        ),
        top_skills=[],
        insights=[],
        recommendations=MarketRecommendation(
            suggested_job_title="Data Analyst",
            recommended_salary_band="INR 800,000 - 1,200,000",
        ),
        hiring_outlook=HiringOutlook(rating="Favourable", explanation="Balanced market."),
        run_notes=RunNotes(original_request="Data Analyst, Bangalore"),
    )
    assert brief.hiring_outlook.rating == "Favourable"
    assert brief.model_dump_json()
