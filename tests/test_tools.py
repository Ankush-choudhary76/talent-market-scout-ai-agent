"""Tests for Jobicy @tool, normalization, and job deduplication."""

from unittest.mock import MagicMock, patch
from app.schemas.market_brief import JobPosting
from app.services.job_fetcher import normalize_jobicy_record
from app.tools.jobicy_tool import search_jobicy_jobs
from app.utils.normalization import deduplicate_postings


def test_deduplicate_postings():
    p1 = JobPosting(posting_id="1", title="Data Analyst", company="Acme", location="Remote", url="https://jobicy.com/jobs/1?utm=a")
    p2 = JobPosting(posting_id="2", title="Data Analyst", company="Acme", location="Remote", url="https://jobicy.com/jobs/1?utm=b")
    p3 = JobPosting(posting_id="3", title="Senior Analyst", company="Beta", location="Remote", url="https://jobicy.com/jobs/2")
    unique = deduplicate_postings([p1, p2, p3])
    assert len(unique) == 2


def test_jobicy_tool_success_mocked():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "jobs": [
            {
                "id": 999,
                "jobTitle": "Data Analyst",
                "companyName": "Acme Corp",
                "jobGeo": "USA",
                "jobExcerpt": "SQL and Python required",
                "salaryMin": 90000,
                "salaryMax": 120000,
                "salaryCurrency": "USD",
                "salaryPeriod": "yearly",
                "jobType": ["full-time"],
                "pubDate": "2026-12-10T10:00:00Z",
                "url": "https://jobicy.com/jobs/999",
            }
        ],
        "nextCursor": "cursor_page_2",
    }

    with patch("requests.get", return_value=mock_resp):
        res = search_jobicy_jobs.invoke({"title": "Data Analyst", "location": "USA"})

    assert res["ok"] is True
    assert len(res["jobs"]) == 1
    assert res["next_cursor"] == "cursor_page_2"

    normalized = normalize_jobicy_record(res["jobs"][0])
    assert normalized.source == "jobicy"
    assert normalized.salary_period == "annual"
    assert normalized.url == "https://jobicy.com/jobs/999"


def test_jobicy_tool_http_error_mocked():
    mock_resp = MagicMock()
    mock_resp.status_code = 500
    mock_resp.text = "Internal Server Error"

    with patch("requests.get", return_value=mock_resp):
        res = search_jobicy_jobs.invoke({"title": "Data Analyst", "location": "USA"})

    assert res["ok"] is False
    assert res["jobs"] == []
    assert "500" in res["error"]
