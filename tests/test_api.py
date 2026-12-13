"""Tests for the public FastAPI workflow and progress contract."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import app.agent.nodes as nodes
import app.api.routes as routes
from app.agent.graph import build_graph
from app.main import app
from app.schemas.market_brief import JobPosting


def _mock_postings(count: int) -> list[JobPosting]:
    return [
        JobPosting(
            posting_id=f"api-job-{index}",
            title="Data Analyst",
            company=f"Company {index}",
            location="Remote",
            description="SQL, Python, and analytics",
            url=f"https://example.com/jobs/{index}",
            source="jobicy",
        )
        for index in range(count)
    ]


def _client(monkeypatch) -> TestClient:
    monkeypatch.setattr(routes, "_graph", build_graph(MemorySaver()))
    monkeypatch.setattr(nodes, "get_llm", lambda: None)
    return TestClient(app)


def test_start_exposes_live_postings_and_backend_confirmed_progress(monkeypatch):
    client = _client(monkeypatch)
    thread_id = "api-live-report"

    with patch(
        "app.agent.nodes.fetch_postings_for_titles",
        return_value=(_mock_postings(2), ["Data Analyst | Remote"], []),
    ):
        response = client.post(
            "/api/v1/scout/start",
            json={
                "thread_id": thread_id,
                "role": "Data Analyst",
                "location": "Remote",
                "employment_type": "Contract",
                "target_postings": 10,
            },
        )

    assert response.status_code == 200
    result = response.json()
    assert result["thread_id"] == thread_id
    assert result["status"] == "completed"
    assert result["provider"] == "Jobicy"
    assert result["data_status"] == "live"
    assert result["search_request"]["employment_type"] == "Contract"
    assert result["job_postings"][0]["url"] == "https://example.com/jobs/0"

    progress = client.get(f"/api/v1/scout/progress/{thread_id}").json()
    assert progress["status"] == "completed"
    assert {step["status"] for step in progress["steps"]} <= {"completed", "skipped"}

    snapshot = routes._graph.get_state({"configurable": {"thread_id": thread_id}})
    assert snapshot.values["hiring_request"]["employment_type"] == "Contract"


def test_interrupted_run_resumes_on_same_thread_and_completes(monkeypatch):
    client = _client(monkeypatch)
    thread_id = "api-clarification"

    interrupted = client.post(
        "/api/v1/scout/start",
        json={"thread_id": thread_id, "role": "Engineer", "location": "Texas"},
    )
    assert interrupted.status_code == 200
    assert interrupted.json()["status"] == "interrupted"
    assert interrupted.json()["thread_id"] == thread_id

    progress = client.get(f"/api/v1/scout/progress/{thread_id}").json()
    waiting = next(step for step in progress["steps"] if step["id"] == "waiting_for_clarification")
    assert progress["status"] == "interrupted"
    assert progress["current_step"] == "waiting_for_clarification"
    assert waiting["status"] == "waiting"

    with patch(
        "app.agent.nodes.fetch_postings_for_titles",
        return_value=(_mock_postings(2), ["Backend Engineer | Texas"], []),
    ):
        resumed = client.post(
            "/api/v1/scout/resume",
            json={
                "thread_id": thread_id,
                "role": "Backend Engineer",
                "location": "Texas",
                "answers": ["Backend Python"],
            },
        )

    assert resumed.status_code == 200
    result = resumed.json()
    assert result["status"] == "completed"
    assert result["thread_id"] == thread_id
    assert result["market_brief"]["role"] == "Backend Engineer"
    assert result["market_brief"]["run_notes"]["clarification_answers"] == ["Backend Python"]


def test_progress_reports_active_backend_step_during_fetch(monkeypatch):
    client = _client(monkeypatch)
    thread_id = "api-live-progress"
    fetch_started = Event()
    release_fetch = Event()

    def delayed_fetch(**_kwargs):
        fetch_started.set()
        if not release_fetch.wait(timeout=10):
            raise TimeoutError("Test fetch was not released.")
        return _mock_postings(15), ["Data Analyst | Remote"], []

    with patch("app.agent.nodes.fetch_postings_for_titles", side_effect=delayed_fetch):
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                client.post,
                "/api/v1/scout/start",
                json={
                    "thread_id": thread_id,
                    "role": "Data Analyst",
                    "location": "Remote",
                    "target_postings": 10,
                },
            )
            try:
                assert fetch_started.wait(timeout=5)
                progress = client.get(f"/api/v1/scout/progress/{thread_id}").json()
                fetching = next(
                    step for step in progress["steps"] if step["id"] == "fetching_job_postings"
                )
                assert progress["status"] == "running"
                assert fetching["status"] == "active"
            finally:
                release_fetch.set()

            assert future.result(timeout=10).status_code == 200


def test_empty_provider_results_are_marked_unavailable(monkeypatch):
    client = _client(monkeypatch)
    with patch(
        "app.agent.nodes.fetch_postings_for_titles",
        return_value=([], ["Data Analyst | Remote"], ["Jobicy unavailable"]),
    ):
        response = client.post(
            "/api/v1/scout/start",
            json={"thread_id": "api-empty-result", "role": "Data Analyst", "location": "Remote"},
        )

    result = response.json()
    assert response.status_code == 200
    assert result["status"] == "completed"
    assert result["provider"] == "Jobicy"
    assert result["data_status"] == "unavailable"
    assert result["job_postings"] == []
    assert result["market_brief"]["demand"]["total_postings"] == 0
