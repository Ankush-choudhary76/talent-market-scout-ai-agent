"""Deterministic + batch-safe skill extraction and frequency analysis."""

from __future__ import annotations

import re
from collections import defaultdict
from app.schemas.market_brief import JobPosting, SkillFrequency
from app.utils.normalization import SKILL_SYNONYMS, normalize_skill_name

SOFT_SKILLS_CANONICAL: set[str] = {
    "Communication",
    "Stakeholder Management",
    "Problem Solving",
    "Analytical Thinking",
    "Collaboration",
    "Presentation Skills",
    "Data Storytelling",
    "Leadership",
    "Agile",
}

# Precompile regex patterns for fast, word-boundary-safe matching
_SKILL_PATTERNS: list[tuple[re.Pattern[str], str]] = []
for alias, canonical in sorted(SKILL_SYNONYMS.items(), key=lambda x: len(x[0]), reverse=True):
    # Escape special regex chars like C++ or CI/CD
    escaped = re.escape(alias)
    pattern = re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
    _SKILL_PATTERNS.append((pattern, canonical))


def extract_skills_from_text(text: str) -> set[str]:
    """Extract unique canonical skills from a single job posting text."""
    if not text:
        return set()
    found: set[str] = set()
    for pattern, canonical in _SKILL_PATTERNS:
        if pattern.search(text):
            found.add(normalize_skill_name(canonical))
    return found


def analyse_skills_batch(postings: list[JobPosting]) -> dict[str, set[str]]:
    """Extract skills per posting for a batch, returning {canonical_skill: set(posting_ids)}."""
    skill_to_ids: dict[str, set[str]] = defaultdict(set)
    for p in postings:
        combined_text = f"{p.title}\n{p.description}"
        skills = extract_skills_from_text(combined_text)
        for s in skills:
            skill_to_ids[s].add(p.posting_id)
    return dict(skill_to_ids)


def merge_skill_batches(
    batches: list[dict[str, set[str]]],
    total_postings: int,
    top_n: int = 15,
) -> list[SkillFrequency]:
    """Merge batch skill maps without double-counting posting IDs."""
    merged: dict[str, set[str]] = defaultdict(set)
    for batch in batches:
        for skill, ids in batch.items():
            merged[skill].update(ids)

    if total_postings <= 0:
        return []

    results: list[SkillFrequency] = []
    for skill, ids in merged.items():
        count = len(ids)
        pct = round((count / total_postings) * 100.0, 1)
        category = "soft" if skill in SOFT_SKILLS_CANONICAL else "technical"
        results.append(
            SkillFrequency(
                skill=skill,
                category=category,
                count=count,
                percentage=pct,
                sample_posting_ids=sorted(ids)[:5],
            )
        )

    results.sort(key=lambda x: (-x.count, x.skill))
    return results[:top_n]


def analyse_skills(postings: list[JobPosting], top_n: int = 15) -> list[SkillFrequency]:
    """Analyse skill frequencies across all postings."""
    batch_map = analyse_skills_batch(postings)
    return merge_skill_batches([batch_map], len(postings), top_n=top_n)
