"""LangGraph StateGraph definition with MemorySaver checkpointing."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    analyse_market,
    broaden_search,
    check_request_clarity,
    clarify_request,
    create_search_plan,
    evaluate_posting_count,
    fetch_job_postings,
    generate_market_brief,
    intake_request,
)
from app.agent.routing import route_after_clarity, route_after_sufficiency
from app.agent.state import AgentState


def build_graph(checkpointer: MemorySaver | None = None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake_request", intake_request)
    builder.add_node("check_request_clarity", check_request_clarity)
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("create_search_plan", create_search_plan)
    builder.add_node("fetch_job_postings", fetch_job_postings)
    builder.add_node("evaluate_posting_count", evaluate_posting_count)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_market", analyse_market)
    builder.add_node("generate_market_brief", generate_market_brief)

    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "check_request_clarity")
    builder.add_conditional_edges(
        "check_request_clarity",
        route_after_clarity,
        {
            "clarify_request": "clarify_request",
            "create_search_plan": "create_search_plan",
        },
    )
    builder.add_edge("clarify_request", "create_search_plan")
    builder.add_edge("create_search_plan", "fetch_job_postings")
    builder.add_edge("fetch_job_postings", "evaluate_posting_count")
    builder.add_conditional_edges(
        "evaluate_posting_count",
        route_after_sufficiency,
        {
            "broaden_search": "broaden_search",
            "analyse_market": "analyse_market",
        },
    )
    builder.add_edge("broaden_search", "fetch_job_postings")
    builder.add_edge("analyse_market", "generate_market_brief")
    builder.add_edge("generate_market_brief", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=memory)
