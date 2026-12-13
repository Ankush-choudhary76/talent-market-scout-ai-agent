"""FastAPI routes for starting, resuming, and inspecting Talent Market Scout runs."""

from __future__ import annotations

import threading
import uuid
from copy import deepcopy
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.graph import build_graph
from app.utils.logging import get_logger

router = APIRouter(prefix="/api/v1", tags=["scout"])
logger = get_logger(__name__)

# Shared compiled graph with MemorySaver for session persistence.
_graph = build_graph()
_progress_lock = threading.Lock()
_run_progress: dict[str, dict[str, Any]] = {}

_STEPS = [
    ("understanding_request", "Understanding request"),
    ("checking_ambiguity", "Checking ambiguity"),
    ("waiting_for_clarification", "Waiting for clarification"),
    ("creating_search_plan", "Creating search plan"),
    ("fetching_job_postings", "Fetching job postings"),
    ("analysing_market", "Analysing market"),
    ("generating_report", "Generating report"),
]
_NODE_STEPS = {
    "intake_request": "understanding_request",
    "check_request_clarity": "checking_ambiguity",
    "clarify_request": "waiting_for_clarification",
    "create_search_plan": "creating_search_plan",
    "fetch_job_postings": "fetching_job_postings",
    "analyse_market": "analysing_market",
    "generate_market_brief": "generating_report",
}


class StartScoutRequest(BaseModel):
    role: str = Field(..., min_length=1)
    location: str = Field(..., min_length=1)
    seniority: Optional[str] = None
    employment_type: Optional[str] = None
    work_mode: Optional[str] = None
    currency: Optional[str] = None
    target_postings: int = Field(50, ge=5, le=500)
    thread_id: Optional[str] = None


class ResumeScoutRequest(BaseModel):
    thread_id: str
    role: Optional[str] = None
    location: Optional[str] = None
    seniority: Optional[str] = None
    employment_type: Optional[str] = None
    work_mode: Optional[str] = None
    answers: list[str] = Field(default_factory=list)


def _new_progress(thread_id: str) -> dict[str, Any]:
    return {
        "thread_id": thread_id,
        "status": "running",
        "current_step": None,
        "steps": [
            {"id": step_id, "label": label, "status": "pending"}
            for step_id, label in _STEPS
        ],
        "error": None,
    }


def _set_progress(thread_id: str, **updates: Any) -> None:
    with _progress_lock:
        progress = _run_progress.get(thread_id)
        if progress is not None:
            progress.update(updates)


def _update_step(thread_id: str, step_id: str, status: str) -> None:
    with _progress_lock:
        progress = _run_progress.get(thread_id)
        if progress is None:
            return
        for step in progress["steps"]:
            if step["id"] == step_id:
                step["status"] = status
                if status == "active":
                    progress["current_step"] = step_id
                elif progress["current_step"] == step_id:
                    progress["current_step"] = None
                return


def _activate_step(thread_id: str, step_id: str) -> None:
    _update_step(thread_id, step_id, "active")


def _record_node_update(thread_id: str, node: str, update: Any) -> None:
    step_id = _NODE_STEPS.get(node)
    if step_id:
        _update_step(thread_id, step_id, "completed")

    if node == "intake_request":
        _activate_step(thread_id, "checking_ambiguity")
    elif node == "check_request_clarity":
        if isinstance(update, dict) and update.get("is_clear") is False:
            _activate_step(thread_id, "waiting_for_clarification")
        else:
            _activate_step(thread_id, "creating_search_plan")
    elif node == "clarify_request":
        _activate_step(thread_id, "creating_search_plan")
    elif node == "create_search_plan":
        _activate_step(thread_id, "fetching_job_postings")
    elif node == "evaluate_posting_count" and isinstance(update, dict):
        if update.get("is_sufficient"):
            _activate_step(thread_id, "analysing_market")
    elif node == "broaden_search":
        _activate_step(thread_id, "fetching_job_postings")
    elif node == "analyse_market":
        _activate_step(thread_id, "generating_report")


def _run_graph(thread_id: str, graph_input: Any, config: dict[str, Any]) -> dict[str, Any]:
    try:
        for event in _graph.stream(graph_input, config=config, stream_mode="updates"):
            for node, update in event.items():
                if node == "__interrupt__":
                    _activate_step(thread_id, "waiting_for_clarification")
                    continue
                _record_node_update(thread_id, node, update)

        snapshot = _graph.get_state(config)
        return _format_graph_response(thread_id, dict(snapshot.values))
    except Exception as exc:
        _set_progress(thread_id, status="failed", error=str(exc), current_step=None)
        logger.exception("Talent Market Scout run failed for thread %s", thread_id)
        raise


def _format_graph_response(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    """Check if graph is interrupted or completed and format response."""
    config = {"configurable": {"thread_id": thread_id}}
    state_snapshot = _graph.get_state(config)
    state_values = dict(state_snapshot.values)

    if state_snapshot.next:
        interrupts = [
            intr.value
            for task in state_snapshot.tasks
            for intr in getattr(task, "interrupts", [])
        ]
        _update_step(thread_id, "waiting_for_clarification", "waiting")
        _set_progress(thread_id, status="interrupted", current_step="waiting_for_clarification")
        return {
            "thread_id": thread_id,
            "status": "interrupted",
            "interrupts": interrupts,
            "market_brief": None,
            "job_postings": [],
            "provider": "Jobicy",
            "data_status": "unavailable",
            "is_demo_data": False,
            "search_request": state_values.get("hiring_request", {}),
            "markdown_report": None,
            "json_report": None,
        }

    postings = state_values.get("job_postings") or []
    providers = sorted(
        {
            str(posting.get("source", "")).strip().lower()
            for posting in postings
            if isinstance(posting, dict) and posting.get("source")
        }
    )
    provider_names = {"jobicy": "Jobicy", "adzuna": "Adzuna"}
    provider = ", ".join(provider_names.get(name, name.title()) for name in providers) or "Jobicy"
    _set_progress(thread_id, status="completed", current_step=None, error=None)
    with _progress_lock:
        progress = _run_progress.get(thread_id)
        if progress is not None:
            for step in progress["steps"]:
                if step["status"] == "pending":
                    step["status"] = "skipped"
                elif step["status"] in ("active", "waiting"):
                    step["status"] = "completed"
            clarification_step = next(
                (step for step in progress["steps"] if step["id"] == "waiting_for_clarification"),
                None,
            )
            if clarification_step and not state_values.get("clarification_answers"):
                clarification_step["status"] = "skipped"

    return {
        "thread_id": thread_id,
        "status": "completed",
        "interrupts": [],
        "market_brief": result.get("market_brief"),
        "job_postings": postings,
        "provider": provider,
        "data_status": "live" if postings else "unavailable",
        "is_demo_data": bool(state_values.get("is_demo_data", False)),
        "search_request": state_values.get("hiring_request", {}),
        "markdown_report": result.get("markdown_report"),
        "json_report": result.get("json_report"),
    }


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "talent-market-scout"}


@router.post("/scout/start")
def start_scout(payload: StartScoutRequest) -> dict[str, Any]:
    """Start a new Talent Market Scout run."""
    thread_id = payload.thread_id or str(uuid.uuid4())
    with _progress_lock:
        if thread_id in _run_progress:
            raise HTTPException(status_code=409, detail="This thread_id has already been used.")
        _run_progress[thread_id] = _new_progress(thread_id)

    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "raw_input": f"{payload.role}, {payload.location}",
        "hiring_request": payload.model_dump(exclude={"thread_id"}),
    }
    return _run_graph(thread_id, initial_state, config)


@router.get("/scout/progress/{thread_id}")
def scout_progress(thread_id: str) -> dict[str, Any]:
    """Return only backend-confirmed workflow progress for a run."""
    with _progress_lock:
        progress = _run_progress.get(thread_id)
        if progress is None:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        return deepcopy(progress)


@router.post("/scout/resume")
def resume_scout(payload: ResumeScoutRequest) -> dict[str, Any]:
    """Resume an interrupted Talent Market Scout run on the same thread_id."""
    config = {"configurable": {"thread_id": payload.thread_id}}
    snapshot = _graph.get_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Thread '{payload.thread_id}' not found.")
    if not snapshot.next:
        raise HTTPException(status_code=409, detail="This run is not waiting for clarification.")

    _set_progress(payload.thread_id, status="running", error=None)
    _update_step(payload.thread_id, "waiting_for_clarification", "completed")
    resume_data = {
        "role": payload.role,
        "location": payload.location,
        "seniority": payload.seniority,
        "employment_type": payload.employment_type,
        "work_mode": payload.work_mode,
        "answers": payload.answers,
    }
    return _run_graph(payload.thread_id, Command(resume=resume_data), config)
