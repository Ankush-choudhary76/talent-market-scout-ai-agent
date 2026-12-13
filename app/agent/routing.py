"""Conditional routing functions for the Talent Market Scout StateGraph."""

from __future__ import annotations

from typing import Literal
from app.agent.state import AgentState
from app.config import get_settings


def route_after_clarity(
    state: AgentState,
) -> Literal["clarify_request", "create_search_plan"]:
    """Route to human-in-the-loop clarification if request is ambiguous, else plan search."""
    if state.get("is_clear", False):
        return "create_search_plan"
    return "clarify_request"


def route_after_sufficiency(
    state: AgentState,
) -> Literal["broaden_search", "analyse_market"]:
    """Route to broaden_search if postings are insufficient and retries remain, else analyse."""
    settings = get_settings()
    if state.get("is_sufficient", False):
        return "analyse_market"
    retries = state.get("search_retries", 0)
    if retries < settings.max_broadening_retries:
        return "broaden_search"
    return "analyse_market"
