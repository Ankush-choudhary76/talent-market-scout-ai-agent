"""LangGraph typed state schema for Talent Market Scout."""

from __future__ import annotations

from typing import Any, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """Typed state passed between LangGraph nodes."""

    # Input & clarification
    raw_input: str
    hiring_request: dict[str, Any]
    is_clear: bool
    clarity_reason: str
    clarification_questions: list[str]
    clarification_answers: list[str]

    # Search planning & fetching
    search_plan: dict[str, Any]
    search_queries_executed: list[str]
    raw_postings_count: int
    job_postings: list[dict[str, Any]]
    search_retries: int
    api_errors: list[str]

    # Sufficiency & batching
    is_sufficient: bool
    batch_results: list[dict[str, Any]]

    # Analysis results
    demand_summary: dict[str, Any]
    salary_statistics: dict[str, Any]
    top_skills: list[dict[str, Any]]

    # Final outputs
    market_brief: dict[str, Any]
    markdown_report: str
    json_report: str
