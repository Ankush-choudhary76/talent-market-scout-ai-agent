"""Regression tests for Groq migration, provider dispatch and credential boundaries."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from app.config import Settings
from app.agent import nodes


class APIMaintenanceTests(unittest.TestCase):
    def test_groq_config_migrates_existing_env(self):
        self.assertEqual(Settings(_env_file=None, groq_model="llama-3.3-70b-versatile").groq_model,
                         "openai/gpt-oss-120b")
        self.assertEqual(Settings(_env_file=None, groq_model="openai/gpt-oss-20b").groq_model,
                         "openai/gpt-oss-20b")

    def test_missing_selected_key_uses_no_unrequested_provider(self):
        with patch.object(nodes, "get_settings", return_value=Settings(
            _env_file=None, llm_provider="groq", groq_api_key="", openai_api_key="mock-openai"
        )), patch.object(nodes, "ChatOpenAI") as constructor:
            self.assertIsNone(nodes.get_llm())
            constructor.assert_not_called()

    def test_adzuna_tool_is_used_and_normalized(self):
        settings = Settings(_env_file=None, jobs_provider="adzuna")
        llm = MagicMock()
        llm.bind_tools.return_value.invoke.side_effect = [
            SimpleNamespace(tool_calls=[{"name": "search_adzuna_jobs", "args": {"title": "Engineer", "location": "Jaipur", "country": "us"}, "id": "call_1"}]),
            SimpleNamespace(tool_calls=[]),
        ]
        adzuna = MagicMock()
        adzuna.name = "search_adzuna_jobs"
        adzuna.invoke.return_value = {"ok": True, "results": [{"id": "job1", "title": "Engineer", "company": {"display_name": "Example"}, "location": {"display_name": "Jaipur"}, "redirect_url": "https://example.com/jobs/1"}]}
        state = {"search_plan": {"primary_title": "Engineer", "alternative_titles": [], "location": "Jaipur",
                                 "country_code": "in", "date_range_days": 30, "target_postings": 20, "search_strategy": "Test"}}
        with patch.object(nodes, "get_settings", return_value=settings), patch.object(nodes, "get_llm", return_value=llm), \
                patch.object(nodes, "search_adzuna_jobs", adzuna), patch.object(nodes, "search_jobicy_jobs") as jobicy:
            result = nodes.fetch_job_postings(state)
        jobicy.invoke.assert_not_called()
        self.assertEqual(adzuna.invoke.call_args.args[0]["country"], "in")
        self.assertEqual(result["job_postings"][0]["source"], "adzuna")
        self.assertEqual(result["job_postings"][0]["posting_id"], "job1")


if __name__ == "__main__":
    unittest.main()
