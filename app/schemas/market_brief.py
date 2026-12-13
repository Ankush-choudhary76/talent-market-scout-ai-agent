"""Pydantic schemas for Talent Market Scout inputs, intermediate artifacts, and final MarketBrief."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """Normalized hiring request from the user."""

    role: str = Field(..., min_length=1, description="Target job role or title")
    location: str = Field(..., min_length=1, description="Target city, state, or country")
    seniority: Optional[str] = Field(None, description="e.g., Junior, Mid, Senior, Lead")
    employment_type: Optional[str] = Field(None, description="e.g., Full-time, Contract, Part-time")
    work_mode: Optional[str] = Field(None, description="Remote, Hybrid, or On-site")
    currency: Optional[str] = Field(None, description="Preferred reporting currency, e.g. INR, USD, GBP")
    target_postings: int = Field(50, ge=5, le=500, description="Target number of postings to collect")


class ClarificationResponse(BaseModel):
    """Result of request clarity evaluation."""

    is_clear: bool = Field(..., description="Whether the request is specific enough to search")
    reason: str = Field(..., description="Explanation of why the request is clear or ambiguous")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 targeted clarification questions if ambiguous",
    )


class SearchPlan(BaseModel):
    """Structured search plan for querying job boards."""

    primary_title: str = Field(..., description="Primary job title to search")
    alternative_titles: list[str] = Field(
        default_factory=list, description="Alternative or related job titles"
    )
    location: str = Field(..., description="Normalized location string")
    country_code: str = Field("in", description="Adzuna 2-letter country code (in, us, gb, etc.)")
    seniority: Optional[str] = None
    employment_type: Optional[str] = None
    date_range_days: int = Field(30, ge=1, le=90, description="Max age of postings in days")
    target_postings: int = Field(50, ge=5, le=500)
    search_strategy: str = Field(..., description="Brief explanation of the search approach")


class JobPosting(BaseModel):
    """Normalized job posting record."""

    posting_id: str = Field(..., description="Unique identifier from source or hash")
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[Literal["annual", "monthly", "hourly", "unknown"]] = "unknown"
    salary_is_predicted: bool = False
    posted_date: Optional[str] = None
    url: Optional[str] = None
    source: str = "adzuna"
    employment_type: Optional[str] = None


class SalaryStatistics(BaseModel):
    """Normalized compensation statistics in a single currency and period."""

    currency: str = Field(..., description="Reporting currency, e.g., INR, USD, GBP")
    period: Literal["annual"] = "annual"
    observation_count: int = Field(..., ge=0, description="Number of usable salary observations")
    total_postings: int = Field(..., ge=0)
    disclosure_rate_pct: float = Field(..., ge=0.0, le=100.0)
    min_salary: Optional[float] = None
    max_salary: Optional[float] = None
    median_salary: Optional[float] = None
    p25_salary: Optional[float] = None
    p75_salary: Optional[float] = None
    excluded_count: int = Field(0, ge=0, description="Postings with missing or unusable salary")
    notes: str = ""


class SkillFrequency(BaseModel):
    """Frequency of a normalized skill across unique job postings."""

    skill: str
    category: Literal["technical", "soft", "domain"] = "technical"
    count: int = Field(..., ge=1)
    percentage: float = Field(..., ge=0.0, le=100.0)
    sample_posting_ids: list[str] = Field(default_factory=list)


class EmployerDemand(BaseModel):
    """Posting volume for an employer."""

    company: str
    posting_count: int = Field(..., ge=1)
    share_pct: float = Field(..., ge=0.0, le=100.0)


class DemandSummary(BaseModel):
    """Demand and volume metrics."""

    total_postings: int = Field(..., ge=0)
    unique_employers: int = Field(..., ge=0)
    recent_7d_count: int = Field(0, ge=0)
    recent_30d_count: int = Field(0, ge=0)
    top_employers: list[EmployerDemand] = Field(default_factory=list)


class MarketInsight(BaseModel):
    """Evidence-backed market insight."""

    finding: str
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    supporting_postings_count: int = Field(..., ge=0)
    evidence_ids: list[str] = Field(
        default_factory=list, description="Sample posting IDs supporting this finding"
    )
    explanation: str


class MarketRecommendation(BaseModel):
    """Actionable hiring recommendation grounded in collected data."""

    suggested_job_title: str
    recommended_salary_band: str
    top_skills_to_highlight: list[str] = Field(default_factory=list)
    hiring_recommendations: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """Overall market difficulty classification."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    explanation: str = Field(..., description="One-line explanation citing observed indicators")


class RunNotes(BaseModel):
    """Audit trail and operational metadata for the run."""

    original_request: str
    clarification_questions: list[str] = Field(default_factory=list)
    clarification_answers: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    unique_postings_analysed: int = 0
    search_retries: int = 0
    assumptions: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    api_errors_or_limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Scout report."""

    role: str
    location: str
    summary: str = Field(..., description="2-3 sentences describing the job market")
    demand: DemandSummary
    salary_statistics: SalaryStatistics
    top_skills: list[SkillFrequency] = Field(default_factory=list)
    insights: list[MarketInsight] = Field(default_factory=list)
    recommendations: MarketRecommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
