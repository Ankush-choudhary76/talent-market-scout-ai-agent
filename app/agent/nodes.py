"""LangGraph node implementations for Talent Market Scout."""

from __future__ import annotations

import json
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.agent.prompts import (
    CLARITY_SYSTEM_PROMPT,
    MARKET_BRIEF_SYSTEM_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
)
from app.agent.state import AgentState
from app.config import get_settings
from app.schemas.market_brief import (
    ClarificationResponse,
    DemandSummary,
    HiringOutlook,
    HiringRequest,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketRecommendation,
    RunNotes,
    SalaryStatistics,
    SearchPlan,
    SkillFrequency,
)
from app.services.job_fetcher import fetch_postings_for_titles, normalize_adzuna_record, normalize_jobicy_record
from app.services.market_analyser import (
    analyse_demand,
    compute_hiring_outlook,
    format_market_brief_markdown,
)
from app.services.salary_analyser import analyse_salaries
from app.services.skill_analyser import (
    analyse_skills,
    analyse_skills_batch,
    merge_skill_batches,
)
from app.tools.adzuna_tool import search_adzuna_jobs
from app.tools.jobicy_tool import search_jobicy_jobs
from app.utils.logging import get_logger
from app.utils.normalization import (
    deduplicate_postings,
    infer_country_code,
    infer_currency_for_country,
)

logger = get_logger(__name__)

GENERIC_ROLES = {
    "engineer",
    "developer",
    "analyst",
    "manager",
    "consultant",
    "architect",
    "specialist",
    "associate",
    "intern",
    "lead",
}


def get_llm() -> ChatOpenAI | None:
    """Use only the explicitly selected provider; fall back to deterministic nodes."""
    settings = get_settings()
    provider = settings.llm_provider.lower().strip()
    key = settings.groq_api_key if provider == "groq" else settings.openai_api_key if provider == "openai" else ""
    if not key or not key.strip() or key.strip().lower().startswith(("your_", "replace_")):
        return None
    try:
        if provider == "groq":
            return ChatOpenAI(
                model=settings.groq_model, api_key=key.strip(),
                base_url="https://api.groq.com/openai/v1",
                temperature=0.1, timeout=settings.api_timeout_seconds,
                max_retries=1,
            )
        return ChatOpenAI(
            model=settings.openai_model, api_key=key.strip(),
            temperature=0.1, timeout=settings.api_timeout_seconds, max_retries=1,
        )
    except Exception as exc:
        logger.warning("LLM client unavailable; deterministic fallback (%s)", type(exc).__name__)
        return None


def intake_request(state: AgentState) -> dict[str, Any]:
    """Node 1: Parse and normalize the incoming hiring request."""
    raw_input = (state.get("raw_input") or "").strip()
    existing_req = state.get("hiring_request") or {}

    if existing_req and existing_req.get("role") and existing_req.get("location"):
        req = HiringRequest(**existing_req)
    else:
        parts = [p.strip() for p in raw_input.split(",") if p.strip()]
        role = parts[0] if len(parts) >= 1 else raw_input or "Unknown Role"
        location = parts[1] if len(parts) >= 2 else "India"
        req = HiringRequest(
            role=role,
            location=location,
            seniority=existing_req.get("seniority"),
            employment_type=existing_req.get("employment_type"),
            work_mode=existing_req.get("work_mode"),
            currency=existing_req.get("currency"),
            target_postings=existing_req.get("target_postings", 50),
        )

    logger.info("Intake request: role='%s', location='%s'", req.role, req.location)
    return {
        "raw_input": raw_input or f"{req.role}, {req.location}",
        "hiring_request": req.model_dump(),
        "search_retries": state.get("search_retries", 0),
        "search_queries_executed": state.get("search_queries_executed", []),
        "api_errors": state.get("api_errors", []),
        "clarification_questions": state.get("clarification_questions", []),
        "clarification_answers": state.get("clarification_answers", []),
    }


def check_request_clarity(state: AgentState) -> dict[str, Any]:
    """Node 2a: Determine whether the hiring request is clear or ambiguous."""
    req = HiringRequest(**state["hiring_request"])
    role_lower = req.role.lower().strip()

    # Deterministic guard for single-word generic roles
    if role_lower in GENERIC_ROLES or len(req.role.strip()) < 3:
        questions = [
            f"What specific specialization or tech stack for '{req.role}'? (e.g., Backend Python, Data, DevOps, Civil)",
            "What seniority level are you targeting? (e.g., Junior, Mid-level, Senior)",
            "Do you have a preferred city or work mode (Remote / Hybrid / On-site)?",
        ]
        return {
            "is_clear": False,
            "clarity_reason": f"The role '{req.role}' is too broad to run a targeted market search.",
            "clarification_questions": questions,
        }

    llm = get_llm()
    if llm is not None:
        try:
            structured_llm = llm.with_structured_output(ClarificationResponse, method="function_calling")
            resp: ClarificationResponse = structured_llm.invoke(
                [
                    SystemMessage(content=CLARITY_SYSTEM_PROMPT),
                    HumanMessage(
                        content=f"Role: {req.role}\nLocation: {req.location}\n"
                        f"Seniority: {req.seniority or 'Not specified'}"
                    ),
                ]
            )
            return {
                "is_clear": resp.is_clear,
                "clarity_reason": resp.reason,
                "clarification_questions": resp.questions[:3],
            }
        except Exception as exc:
            logger.warning("LLM clarity check failed, falling back to deterministic: %s", type(exc).__name__)

    return {
        "is_clear": True,
        "clarity_reason": "Role and location are sufficiently specific.",
        "clarification_questions": [],
    }


def clarify_request(state: AgentState) -> dict[str, Any]:
    """Node 2b: Pause graph via interrupt() to collect user clarification."""
    questions = state.get("clarification_questions") or [
        "Please specify the exact job specialization and seniority level."
    ]
    reason = state.get("clarity_reason") or "Additional details needed."

    # Pause execution and wait for Command(resume=...)
    user_response = interrupt({"reason": reason, "questions": questions})

    req = HiringRequest(**state["hiring_request"])
    answers: list[str] = []

    if isinstance(user_response, dict):
        if user_response.get("role"):
            req.role = str(user_response["role"]).strip()
        if user_response.get("location"):
            req.location = str(user_response["location"]).strip()
        if user_response.get("seniority"):
            req.seniority = str(user_response["seniority"]).strip()
        if user_response.get("employment_type"):
            req.employment_type = str(user_response["employment_type"]).strip()
        if user_response.get("work_mode"):
            req.work_mode = str(user_response["work_mode"]).strip()
        raw_ans = user_response.get("answers")
        if isinstance(raw_ans, list):
            answers = [str(a) for a in raw_ans]
        elif raw_ans:
            answers = [str(raw_ans)]
        elif req.role:
            answers = [f"Role refined to: {req.role}"]
    elif isinstance(user_response, list):
        answers = [str(a) for a in user_response]
        if answers:
            req.role = f"{answers[0]} {req.role}".strip()
    else:
        ans_str = str(user_response).strip()
        answers = [ans_str]
        if ans_str:
            req.role = ans_str

    logger.info("Resumed after clarification: refined role='%s'", req.role)
    return {
        "hiring_request": req.model_dump(),
        "clarification_answers": answers,
        "is_clear": True,
    }


def create_search_plan(state: AgentState) -> dict[str, Any]:
    """Node 3: Generate a structured SearchPlan."""
    req = HiringRequest(**state["hiring_request"])
    country_code = infer_country_code(req.location, default=get_settings().adzuna_default_country)

    llm = get_llm()
    if llm is not None:
        try:
            structured_llm = llm.with_structured_output(SearchPlan, method="function_calling")
            plan: SearchPlan = structured_llm.invoke(
                [
                    SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT),
                    HumanMessage(content=req.model_dump_json()),
                ]
            )
            if not plan.country_code:
                plan.country_code = country_code
            return {"search_plan": plan.model_dump()}
        except Exception as exc:
            logger.warning("LLM search plan failed, using deterministic plan: %s", type(exc).__name__)

    # Deterministic fallback search plan
    alt_titles = [
        f"Senior {req.role}",
        f"Junior {req.role}",
        f"{req.role} Specialist",
    ]
    plan = SearchPlan(
        primary_title=req.role,
        alternative_titles=alt_titles,
        location=req.location,
        country_code=country_code,
        seniority=req.seniority,
        employment_type=req.employment_type,
        date_range_days=30,
        target_postings=req.target_postings,
        search_strategy=(
            f"Search Adzuna ({country_code.upper()}) for '{req.role}' and closely related "
            f"titles in {req.location} over the last 30 days."
        ),
    )
    return {"search_plan": plan.model_dump()}


def fetch_job_postings(state: AgentState) -> dict[str, Any]:
    """Node 4: Genuine LLM tool-calling loop using ToolNode + search_jobicy_jobs."""
    plan = SearchPlan(**state["search_plan"])
    prev_queries = list(state.get("search_queries_executed") or [])
    prev_errors = list(state.get("api_errors") or [])

    provider = get_settings().jobs_provider.lower().strip()
    active_tool = search_adzuna_jobs if provider == "adzuna" else search_jobicy_jobs

    llm = get_llm() if provider in {"jobicy", "adzuna"} else None
    if llm is not None:
        try:
            llm_with_tools = llm.bind_tools([active_tool], parallel_tool_calls=False)
            messages: list[Any] = [
                SystemMessage(
                    content=(
                        f"You are a job market data collector. Use the `{active_tool.name}` tool "
                        "to fetch real job postings for the search plan. You may call the tool "
                        "multiple times for primary/alternative titles or supported pagination "
                        "until you have enough postings or no more pages remain. Stop calling "
                        "tools once you have collected sufficient postings."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Primary title: {plan.primary_title}\n"
                        f"Alternative titles: {plan.alternative_titles}\n"
                        f"Location: {plan.location}\n"
                        f"Target postings: {plan.target_postings}"
                    )
                ),
            ]

            collected: list[JobPosting] = []
            queries: list[str] = []
            errors: list[str] = []
            max_tool_turns = 4

            for _ in range(max_tool_turns):
                ai_msg = llm_with_tools.invoke(messages)
                messages.append(ai_msg)
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    break

                for tc in tool_calls:
                    if tc.get("name") != active_tool.name:
                        raise ValueError("Unexpected job-search tool")
                    args = dict(tc.get("args") or {})
                    if provider == "adzuna":
                        args["country"] = plan.country_code
                        args["max_days_old"] = plan.date_range_days
                        args["page"] = max(1, min(int(args.get("page", 1)), 3))
                        args["results_per_page"] = max(1, min(int(args.get("results_per_page", 25)), 50))
                        queries.append(f"adzuna(llm): title='{args.get('title', '')}' | page={args['page']}")
                    else:
                        queries.append(
                            f"jobicy(llm): tag='{args.get('title', '')}' | "
                            f"geo='{args.get('location', '')}' | cursor={args.get('cursor')}"
                        )
                    payload = active_tool.invoke(args)
                    messages.append(
                        ToolMessage(content=json.dumps(payload), tool_call_id=tc.get("id", "call_0"))
                    )
                    if isinstance(payload, dict):
                        if not payload.get("ok"):
                            errors.append(str(payload.get("error") or "Job search failed"))
                            continue
                        if provider == "adzuna":
                            collected.extend(normalize_adzuna_record(raw, plan.country_code)
                                             for raw in payload.get("results") or [])
                        else:
                            collected.extend(normalize_jobicy_record(raw)
                                             for raw in payload.get("jobs") or [])

                if len(deduplicate_postings(collected)) >= plan.target_postings:
                    break

            if queries and (collected or not errors):
                unique = deduplicate_postings(collected)
                return {
                    "job_postings": [p.model_dump() for p in unique],
                    "raw_postings_count": len(unique),
                    "search_queries_executed": prev_queries + queries,
                    "api_errors": prev_errors + errors,
                }
            prev_errors.extend(errors)
        except Exception as exc:
            logger.warning("LLM tool-calling loop failed; deterministic fallback (%s)", type(exc).__name__)
            prev_errors.append("LLM tool loop unavailable; used deterministic search")

    titles = [plan.primary_title] + plan.alternative_titles
    unique_postings, queries, errors = fetch_postings_for_titles(
        titles=titles,
        location=plan.location,
        country_code=plan.country_code,
        target_postings=plan.target_postings,
        max_days_old=plan.date_range_days,
        provider=provider,
    )

    return {
        "job_postings": [p.model_dump() for p in unique_postings],
        "raw_postings_count": len(unique_postings),
        "search_queries_executed": prev_queries + queries,
        "api_errors": prev_errors + errors,
    }


def evaluate_posting_count(state: AgentState) -> dict[str, Any]:
    """Node 5: Check if enough postings were collected."""
    settings = get_settings()
    postings = state.get("job_postings") or []
    is_sufficient = len(postings) >= settings.min_sufficient_postings
    logger.info(
        "Sufficiency check: %d postings (threshold=%d, sufficient=%s, retries=%d)",
        len(postings),
        settings.min_sufficient_postings,
        is_sufficient,
        state.get("search_retries", 0),
    )
    return {"is_sufficient": is_sufficient}


def broaden_search(state: AgentState) -> dict[str, Any]:
    """Node 6: Broaden search titles and date range (max 2 retries)."""
    plan = SearchPlan(**state["search_plan"])
    retries = state.get("search_retries", 0) + 1

    # Broaden by widening date range and adding adjacent terms
    plan.date_range_days = min(90, plan.date_range_days + 30)
    base_words = plan.primary_title.split()
    if len(base_words) > 1 and base_words[-1] not in plan.alternative_titles:
        plan.alternative_titles.append(base_words[-1])
    plan.search_strategy += f" [Retry {retries}: widened date range to {plan.date_range_days} days]"

    logger.info("Broadening search (retry %d): titles=%s", retries, plan.alternative_titles)
    return {
        "search_plan": plan.model_dump(),
        "search_retries": retries,
    }


def analyse_market(state: AgentState) -> dict[str, Any]:
    """Node 7: Run demand, salary, and skill analysis (with >200 batching)."""
    settings = get_settings()
    req = HiringRequest(**state["hiring_request"])
    plan = SearchPlan(**state["search_plan"])
    postings = [JobPosting(**p) for p in (state.get("job_postings") or [])]

    target_currency = req.currency or infer_currency_for_country(plan.country_code)

    demand: DemandSummary = analyse_demand(postings)
    salary_stats: SalaryStatistics = analyse_salaries(postings, target_currency=target_currency)

    # Batch processing when > 200 postings
    if len(postings) > settings.batch_size_threshold:
        batch_size = 100
        batches = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]
        batch_maps = [analyse_skills_batch(b) for b in batches]
        top_skills: list[SkillFrequency] = merge_skill_batches(
            batch_maps, total_postings=len(postings), top_n=15
        )
    else:
        top_skills = analyse_skills(postings, top_n=15)

    return {
        "demand_summary": demand.model_dump(),
        "salary_statistics": salary_stats.model_dump(),
        "top_skills": [s.model_dump() for s in top_skills],
    }


class _NarrativeSynthesis(BaseModel):
    summary: str = Field(..., description="2-3 sentence executive summary")
    insights: list[MarketInsight] = Field(default_factory=list)
    recommendations: MarketRecommendation


def generate_market_brief(state: AgentState) -> dict[str, Any]:
    """Node 8: Synthesize final MarketBrief, validate with Pydantic, and render JSON + Markdown."""
    req = HiringRequest(**state["hiring_request"])
    demand = DemandSummary(**state["demand_summary"])
    salary_stats = SalaryStatistics(**state["salary_statistics"])
    top_skills = [SkillFrequency(**s) for s in (state.get("top_skills") or [])]
    postings = [JobPosting(**p) for p in (state.get("job_postings") or [])]
    outlook: HiringOutlook = compute_hiring_outlook(demand, salary_stats, top_skills)

    sample_ids = [p.posting_id for p in postings[:5]]
    top_skill_names = [s.skill for s in top_skills[:5]]

    # Confidence threshold helper
    if demand.total_postings >= 25 and demand.unique_employers >= 10:
        demand_conf = "HIGH"
    elif demand.total_postings >= 10:
        demand_conf = "MEDIUM"
    else:
        demand_conf = "LOW"

    if salary_stats.observation_count >= 15 and salary_stats.disclosure_rate_pct >= 40.0:
        sal_conf = "HIGH"
    elif salary_stats.observation_count >= 5:
        sal_conf = "MEDIUM"
    else:
        sal_conf = "LOW"

    summary = (
        f"The {req.role} market in {req.location} shows {demand.total_postings} active postings "
        f"across {demand.unique_employers} employers. "
        + (
            f"Disclosed annual compensation has a median of {salary_stats.currency} "
            f"{salary_stats.median_salary:,.0f} ({salary_stats.disclosure_rate_pct}% disclosure). "
            if salary_stats.observation_count > 0
            else "Salary disclosure is limited across current postings. "
        )
        + f"Overall hiring outlook is {outlook.rating}."
    )

    insights = [
        MarketInsight(
            finding=f"{demand.total_postings} active postings across {demand.unique_employers} employers",
            confidence=demand_conf,  # type: ignore[arg-type]
            supporting_postings_count=demand.total_postings,
            evidence_ids=sample_ids,
            explanation=(
                f"Collected {demand.total_postings} unique postings; "
                f"{demand.recent_7d_count} were posted in the last 7 days."
            ),
        ),
        MarketInsight(
            finding=(
                f"Median annual salary is {salary_stats.currency} {salary_stats.median_salary:,.0f}"
                if salary_stats.observation_count > 0
                else "Insufficient salary disclosures for a reliable median"
            ),
            confidence=sal_conf,  # type: ignore[arg-type]
            supporting_postings_count=salary_stats.observation_count,
            evidence_ids=sample_ids[:3],
            explanation=salary_stats.notes,
        ),
    ]
    if top_skills:
        insights.append(
            MarketInsight(
                finding=f"Top requested skill is {top_skills[0].skill} ({top_skills[0].percentage}% of postings)",
                confidence=demand_conf,  # type: ignore[arg-type]
                supporting_postings_count=top_skills[0].count,
                evidence_ids=top_skills[0].sample_posting_ids,
                explanation=f"Most frequent skills: {', '.join(top_skill_names)}.",
            )
        )

    rec_band = (
        f"{salary_stats.currency} {salary_stats.p25_salary:,.0f} – {salary_stats.p75_salary:,.0f} / year"
        if salary_stats.observation_count > 0
        else f"Market-competitive {salary_stats.currency} band (benchmarking recommended due to low disclosure)"
    )

    recommendations = MarketRecommendation(
        suggested_job_title=req.role,
        recommended_salary_band=rec_band,
        top_skills_to_highlight=top_skill_names,
        hiring_recommendations=[
            f"Lead the job description with {', '.join(top_skill_names[:3]) or 'core role skills'}.",
            "Include a transparent salary range to improve applicant conversion.",
            f"Expect {outlook.rating.lower()} competition; streamline interview turnaround.",
        ],
    )

    # Optionally refine narrative with LLM while keeping deterministic numbers
    llm = get_llm()
    if llm is not None and demand.total_postings > 0:
        try:
            synth_llm = llm.with_structured_output(_NarrativeSynthesis, method="function_calling")
            synth: _NarrativeSynthesis = synth_llm.invoke(
                [
                    SystemMessage(content=MARKET_BRIEF_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Role: {req.role}, Location: {req.location}\n"
                            f"Demand: {demand.model_dump_json()}\n"
                            f"Salary: {salary_stats.model_dump_json()}\n"
                            f"Top Skills: {[s.model_dump() for s in top_skills[:8]]}\n"
                            f"Outlook: {outlook.model_dump_json()}\n"
                            f"Sample IDs: {sample_ids}"
                        )
                    ),
                ]
            )
            if synth.summary:
                summary = synth.summary
            if synth.insights:
                insights = synth.insights
            if synth.recommendations:
                recommendations = synth.recommendations
        except Exception as exc:
            logger.warning("LLM brief synthesis failed, using deterministic brief: %s", type(exc).__name__)

    missing_data: list[str] = []
    if salary_stats.excluded_count > 0:
        missing_data.append(
            f"{salary_stats.excluded_count} postings lacked usable salary/period data."
        )
    if state.get("search_retries", 0) >= get_settings().max_broadening_retries and not state.get(
        "is_sufficient", True
    ):
        missing_data.append(
            "Posting volume remained below target threshold after maximum 2 broadening retries."
        )

    api_limitations = list(state.get("api_errors") or [])
    api_limitations.append(
        "Source: Jobicy public API (remote-only job listings; city-level/on-site geographic coverage is limited)."
    )

    run_notes = RunNotes(
        original_request=state.get("raw_input", f"{req.role}, {req.location}"),
        clarification_questions=state.get("clarification_questions") or [],
        clarification_answers=state.get("clarification_answers") or [],
        search_queries=state.get("search_queries_executed") or [],
        postings_fetched=state.get("raw_postings_count", len(postings)),
        unique_postings_analysed=len(postings),
        search_retries=state.get("search_retries", 0),
        assumptions=[
            "Salaries with known periods (hourly/monthly) were annualized (2080 hrs/yr, 12 mos/yr).",
            "Each skill is counted at most once per unique job posting.",
        ],
        missing_data=missing_data,
        api_errors_or_limitations=api_limitations,
    )

    brief = MarketBrief(
        role=req.role,
        location=req.location,
        summary=summary,
        demand=demand,
        salary_statistics=salary_stats,
        top_skills=top_skills,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        run_notes=run_notes,
    )

    return {
        "market_brief": brief.model_dump(),
        "json_report": brief.model_dump_json(indent=2),
        "markdown_report": format_market_brief_markdown(brief),
    }
