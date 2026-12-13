# Technical Write-Up: Talent Market Scout AI Agent

## 1. Architecture and Graph Design
The agent is implemented as an explicit 9-node LangGraph `StateGraph` backed by a `TypedDict` (`AgentState`) and `MemorySaver` checkpointer:
- **Intake & Clarity (`intake_request`, `check_request_clarity`)**: Normalizes the user's input into a `HiringRequest` and evaluates specificity using both a deterministic generic-role guard and LLM structured output (`ClarificationResponse`).
- **Planning & Collection (`create_search_plan`, `fetch_job_postings`)**: Generates a `SearchPlan` (primary + alternative titles, date range) and runs a bounded LLM tool-calling loop (`max_tool_turns=4`) with **Jobicy's free public Jobs API** (`https://jobicy.com/api/jobs`, default, remote-only, `nextCursor` pagination) via `search_jobicy_jobs`. An optional **Adzuna** provider (`app/tools/adzuna_tool.py`) is also included for city-level searches when `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` are configured.
- **Sufficiency Loop (`evaluate_posting_count`, `broaden_search`)**: Routes via `route_after_sufficiency`. If fewer than `MIN_SUFFICIENT_POSTINGS` (default 15) are collected, `broaden_search` widens the date range and adds adjacent titles up to a hard cap of `MAX_BROADENING_RETRIES = 2`.
- **Analysis & Synthesis (`analyse_market`, `generate_market_brief`)**: Computes demand, annualized salary percentiles (Pandas), and normalized skill frequencies (with >200 posting batching), then validates the final `MarketBrief` with Pydantic and renders JSON + Markdown.

## 2. Human-in-the-Loop Pause and Resume
When `check_request_clarity` flags a request as ambiguous (e.g., `"Engineer, Texas"`), `route_after_clarity` routes to `clarify_request`, which calls LangGraph's `interrupt({"reason": ..., "questions": ...})`. Execution pauses cleanly and persists state in `MemorySaver` under the session's `thread_id`. When the user submits answers in Streamlit or via `POST /api/v1/scout/resume`, the graph resumes from the exact checkpoint using `Command(resume=...)`, updates `HiringRequest`, and continues to `create_search_plan` without restarting.

## 3. Failure Modes and Limitations
- **API Failures / Rate Limits**: `search_adzuna_jobs` uses `httpx` with configurable timeouts and bounded retries (3 attempts on 429/5xx). Errors are logged in `RunNotes.api_errors_or_limitations`—never masked with fabricated data.
- **Missing or Unknown Salary Periods**: Postings without a known period (`annual`, `monthly`, `hourly`) are excluded from statistical calculations and disclosed via `excluded_count`.
- **Local Verification**: The FastAPI workflow and clarification/resume paths are covered with mocked provider/LLM responses. The Streamlit dashboard connects to the API, displays only backend-confirmed progress, and labels live, unavailable, and demonstration data separately. Live provider and LLM requests are not required to run the test suite.

## 4. Future Improvements
With additional development time, we would:
1. Replace `MemorySaver` with `PostgresSaver` for durable multi-instance checkpointing.
2. Add a second optional HITL `interrupt()` to let users approve or edit the `SearchPlan` before fetching.
3. Use LangGraph's `Send` API to fan out >200 posting batches across parallel worker nodes.
