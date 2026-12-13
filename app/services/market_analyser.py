"""Market demand, hiring outlook, and report formatting service."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from app.schemas.market_brief import (
    DemandSummary,
    EmployerDemand,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    SalaryStatistics,
    SkillFrequency,
)


def _parse_iso_date(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    try:
        cleaned = date_str.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return None


def analyse_demand(postings: list[JobPosting], top_n_employers: int = 10) -> DemandSummary:
    """Compute demand volume, recency, and top hiring employers."""
    total = len(postings)
    if total == 0:
        return DemandSummary(total_postings=0, unique_employers=0)

    now = datetime.now(timezone.utc)
    recent_7d = 0
    recent_30d = 0
    employer_counts: Counter[str] = Counter()

    for p in postings:
        emp = p.company.strip() if p.company else "Unknown"
        employer_counts[emp] += 1

        dt = _parse_iso_date(p.posted_date)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = (now - dt).days
            if age_days <= 7:
                recent_7d += 1
            if age_days <= 30:
                recent_30d += 1

    top_employers = [
        EmployerDemand(
            company=comp,
            posting_count=cnt,
            share_pct=round((cnt / total) * 100.0, 1),
        )
        for comp, cnt in employer_counts.most_common(top_n_employers)
    ]

    return DemandSummary(
        total_postings=total,
        unique_employers=len(employer_counts),
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        top_employers=top_employers,
    )


def compute_hiring_outlook(
    demand: DemandSummary,
    salary_stats: SalaryStatistics,
    top_skills: list[SkillFrequency],
) -> HiringOutlook:
    """Deterministically classify hiring difficulty from observed market indicators."""
    total = demand.total_postings
    employers = demand.unique_employers
    top_skill_pct = top_skills[0].percentage if top_skills else 0.0

    if total == 0:
        return HiringOutlook(
            rating="Hard to fill",
            explanation="Zero active postings were returned for this query, indicating very thin or niche supply.",
        )

    if total >= 35 and employers >= 15:
        return HiringOutlook(
            rating="Competitive",
            explanation=(
                f"High demand ({total} postings across {employers} employers) means strong "
                "competition for candidates; clear compensation and fast outreach are advised."
            ),
        )

    if total < 10 or (top_skill_pct >= 70.0 and employers < 8):
        return HiringOutlook(
            rating="Hard to fill",
            explanation=(
                f"Limited market volume ({total} postings, {employers} employers) and concentrated "
                f"skill requirements (top skill in {top_skill_pct}% of roles) indicate a tight talent pool."
            ),
        )

    return HiringOutlook(
        rating="Favourable",
        explanation=(
            f"Balanced market activity ({total} postings across {employers} employers, "
            f"{salary_stats.disclosure_rate_pct}% salary transparency) supports steady hiring."
        ),
    )


def format_market_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief into a client-ready Markdown report."""
    lines: list[str] = [
        f"# Talent Market Scout Report: {brief.role} ({brief.location})",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.rating}` — {brief.hiring_outlook.explanation}",
        "",
        "## 1. Demand & Employer Activity",
        f"- **Total Unique Postings Analysed:** {brief.demand.total_postings}",
        f"- **Unique Hiring Employers:** {brief.demand.unique_employers}",
        f"- **Posted in Last 7 Days:** {brief.demand.recent_7d_count}",
        f"- **Posted in Last 30 Days:** {brief.demand.recent_30d_count}",
        "",
        "### Top Hiring Employers",
        "| Employer | Postings | Share (%) |",
        "|---|---:|---:|",
    ]
    for emp in brief.demand.top_employers[:10]:
        lines.append(f"| {emp.company} | {emp.posting_count} | {emp.share_pct}% |")

    sal = brief.salary_statistics
    lines.extend(
        [
            "",
            f"## 2. Compensation ({sal.currency}, {sal.period})",
            f"- **Salary Observations:** {sal.observation_count} of {sal.total_postings} postings ({sal.disclosure_rate_pct}% disclosure)",
        ]
    )
    if sal.observation_count > 0:
        lines.extend(
            [
                f"- **Minimum:** {sal.currency} {sal.min_salary:,.0f}",
                f"- **25th Percentile:** {sal.currency} {sal.p25_salary:,.0f}",
                f"- **Median:** {sal.currency} {sal.median_salary:,.0f}",
                f"- **75th Percentile:** {sal.currency} {sal.p75_salary:,.0f}",
                f"- **Maximum:** {sal.currency} {sal.max_salary:,.0f}",
            ]
        )
    else:
        lines.append(f"- **Note:** {sal.notes}")

    lines.extend(
        [
            "",
            "## 3. Most Requested Skills",
            "| Skill | Category | Postings | Frequency (%) |",
            "|---|---|---:|---:|",
        ]
    )
    for sk in brief.top_skills:
        lines.append(f"| {sk.skill} | {sk.category} | {sk.count} | {sk.percentage}% |")

    lines.extend(["", "## 4. Key Market Insights"])
    for idx, ins in enumerate(brief.insights, 1):
        ev = ", ".join(ins.evidence_ids[:3]) if ins.evidence_ids else "N/A"
        lines.extend(
            [
                f"### {idx}. {ins.finding} (`{ins.confidence}` confidence)",
                f"- **Supporting Postings:** {ins.supporting_postings_count} (Sample IDs: `{ev}`)",
                f"- **Explanation:** {ins.explanation}",
                "",
            ]
        )

    rec = brief.recommendations
    lines.extend(
        [
            "## 5. Recommendations",
            f"- **Suggested Job Title:** {rec.suggested_job_title}",
            f"- **Recommended Salary Band:** {rec.recommended_salary_band}",
            f"- **Top Skills to Highlight:** {', '.join(rec.top_skills_to_highlight)}",
            "- **Actionable Steps:**",
        ]
    )
    for r in rec.hiring_recommendations:
        lines.append(f"  - {r}")

    rn = brief.run_notes
    lines.extend(
        [
            "",
            "## 6. Run Notes & Audit Trail",
            f"- **Original Request:** {rn.original_request}",
            f"- **Postings Fetched:** {rn.postings_fetched} | **Unique Analysed:** {rn.unique_postings_analysed} | **Search Retries:** {rn.search_retries}",
            f"- **Clarification Questions:** {rn.clarification_questions or 'None (request was clear)'}",
            f"- **Clarification Answers:** {rn.clarification_answers or 'N/A'}",
            f"- **Search Queries Executed:** {len(rn.search_queries)}",
            f"- **Assumptions:** {'; '.join(rn.assumptions) if rn.assumptions else 'None'}",
            f"- **Missing Data / Limitations:** {'; '.join(rn.missing_data + rn.api_errors_or_limitations) if (rn.missing_data or rn.api_errors_or_limitations) else 'None'}",
        ]
    )
    return "\n".join(lines)
