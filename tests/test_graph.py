"""Tests for LangGraph StateGraph, interrupt/resume, checkpointing, and retry routing."""

from unittest.mock import patch
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agent.graph import build_graph
from app.schemas.market_brief import JobPosting


def _make_mock_postings(count: int) -> list[JobPosting]:
    return [
        JobPosting(
            posting_id=f"job_{i}",
            title="Data Analyst",
            company=f"Company_{i % 10}",
            location="Bangalore",
            description="Looking for SQL, Python, Power BI, and Communication skills.",
            salary_min=800000 + (i * 10000),
            salary_max=1200000 + (i * 10000),
            salary_currency="INR",
            salary_period="annual",
            posted_date="2026-12-10T10:00:00Z",
            url=f"https://example.com/job/{i}",
        )
        for i in range(count)
    ]


def test_clear_request_without_interruption(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    from app.config import get_settings
    get_settings.cache_clear()

    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "test-clear-1"}}

    with patch(
        "app.agent.nodes.fetch_postings_for_titles",
        return_value=(_make_mock_postings(20), ["Data Analyst | Bangalore"], []),
    ):
        result = graph.invoke({"raw_input": "Data Analyst, Bangalore"}, config=config)

    snap = graph.get_state(config)
    assert not snap.next
    assert result["market_brief"]["role"] == "Data Analyst"
    assert result["market_brief"]["demand"]["total_postings"] == 20
    assert "Data Analyst" in result["markdown_report"]
    assert result["json_report"]


def test_ambiguous_request_interrupt_and_resume(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    from app.config import get_settings
    get_settings.cache_clear()

    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "test-ambig-1"}}

    # 1. Invoke ambiguous request -> should pause at clarify_request
    graph.invoke({"raw_input": "Engineer, Texas"}, config=config)
    snap = graph.get_state(config)
    assert snap.next == ("clarify_request",)

    # 2. Resume on same thread_id with Command(resume=...)
    with patch(
        "app.agent.nodes.fetch_postings_for_titles",
        return_value=(_make_mock_postings(18), ["Backend Engineer | Texas"], []),
    ):
        resumed = graph.invoke(
            Command(resume={"role": "Backend Engineer", "answers": ["Backend Python"]}),
            config=config,
        )

    snap_after = graph.get_state(config)
    assert not snap_after.next
    assert resumed["market_brief"]["role"] == "Backend Engineer"
    assert resumed["market_brief"]["run_notes"]["clarification_answers"] == ["Backend Python"]


def test_max_two_broadening_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    from app.config import get_settings
    get_settings.cache_clear()

    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "test-retries-1"}}

    # Return only 3 postings (<15 threshold) every time
    with patch(
        "app.agent.nodes.fetch_postings_for_titles",
        return_value=(_make_mock_postings(3), ["Niche Role | SmallTown"], []),
    ):
        result = graph.invoke({"raw_input": "Niche Quantum Analyst, SmallTown"}, config=config)

    assert result["search_retries"] == 2
    assert result["market_brief"]["run_notes"]["search_retries"] == 2
    assert result["market_brief"]["demand"]["total_postings"] == 3


def test_llm_tool_calling_loop_with_tool_node(monkeypatch):
    """Verify genuine LLM tool-calling loop using ToolNode."""
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from app.agent.nodes import fetch_job_postings

    monkeypatch.setenv("OPENAI_API_KEY", "")
    from app.config import get_settings
    get_settings.cache_clear()

    ai_call_1 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_jobicy_jobs",
                "args": {"title": "Data Analyst", "location": "Bangalore", "count": 10},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )
    ai_call_2 = AIMessage(content="Done fetching jobs.")

    fake_llm_bound = MagicMock()
    fake_llm_bound.invoke.side_effect = [ai_call_1, ai_call_2]
    fake_llm = MagicMock()
    fake_llm.bind_tools.return_value = fake_llm_bound

    mock_http_resp = MagicMock()
    mock_http_resp.status_code = 200
    mock_http_resp.json.return_value = {
        "jobs": [
            {
                "id": 777,
                "jobTitle": "Data Analyst",
                "companyName": "RemoteCo",
                "jobGeo": "Anywhere",
                "jobExcerpt": "SQL and Python",
                "url": "https://jobicy.com/jobs/777",
            }
        ],
        "nextCursor": None,
    }

    state = {
        "search_plan": {
            "primary_title": "Data Analyst",
            "alternative_titles": ["BI Analyst"],
            "location": "Bangalore",
            "country_code": "in",
            "date_range_days": 30,
            "target_postings": 20,
            "search_strategy": "Test",
        }
    }

    with patch("app.agent.nodes.get_llm", return_value=fake_llm), patch(
        "requests.get", return_value=mock_http_resp
    ):
        out = fetch_job_postings(state)

    assert len(out["job_postings"]) == 1
    assert out["job_postings"][0]["posting_id"] == "777"
    assert "jobicy(llm)" in out["search_queries_executed"][0]


def test_empty_and_failed_api_results(monkeypatch):
    """Verify graceful handling of empty results and API errors."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    from app.config import get_settings
    get_settings.cache_clear()

    graph = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": "test-empty-1"}}

    with patch(
        "app.agent.nodes.fetch_postings_for_titles",
        return_value=([], ["Data Analyst | Bangalore"], ["Jobicy HTTP 500"]),
    ):
        result = graph.invoke({"raw_input": "Data Analyst, Bangalore"}, config=config)

    assert result["market_brief"]["demand"]["total_postings"] == 0
    assert result["market_brief"]["hiring_outlook"]["rating"] == "Hard to fill"
    assert any("500" in e for e in result["market_brief"]["run_notes"]["api_errors_or_limitations"])
