"""Tests for skill normalization, frequency counting, and >200 batching."""

from app.schemas.market_brief import JobPosting
from app.services.skill_analyser import (
    analyse_skills,
    analyse_skills_batch,
    merge_skill_batches,
)
from app.utils.normalization import normalize_skill_name


def test_skill_normalization_variants():
    assert normalize_skill_name("Postgres") == "PostgreSQL"
    assert normalize_skill_name("postgresql") == "PostgreSQL"
    assert normalize_skill_name("PowerBI") == "Power BI"
    assert normalize_skill_name("k8s") == "Kubernetes"


def test_skill_counted_once_per_posting():
    postings = [
        JobPosting(
            posting_id="p1",
            title="Data Analyst",
            description="Need Python, python, Postgres, and PostgreSQL.",
        ),
        JobPosting(
            posting_id="p2",
            title="BI Analyst",
            description="Need SQL and PowerBI.",
        ),
    ]
    skills = analyse_skills(postings)
    by_name = {s.skill: s for s in skills}
    assert by_name["Python"].count == 1
    assert by_name["Python"].percentage == 50.0
    assert by_name["PostgreSQL"].count == 1


def test_large_dataset_batch_merge():
    postings = [
        JobPosting(
            posting_id=f"id_{i}",
            title="Data Analyst",
            description="SQL and Python required",
        )
        for i in range(250)
    ]
    b1 = analyse_skills_batch(postings[:100])
    b2 = analyse_skills_batch(postings[100:200])
    b3 = analyse_skills_batch(postings[200:])
    merged = merge_skill_batches([b1, b2, b3], total_postings=250)
    by_name = {s.skill: s for s in merged}
    assert by_name["SQL"].count == 250
    assert by_name["SQL"].percentage == 100.0
