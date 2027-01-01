# Talent Market Scout AI Agent

**Live App:** https://talent-market-scout-ai-agent.onrender.com/

An evidence-backed, human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, **Pydantic**, **FastAPI**, and **Streamlit** that converts a hiring request into a structured talent market intelligence report.


## 1. Problem Statement
Recruiters and Customer Success Managers often need rapid, data-backed answers to:
1. How many relevant job openings are available?
2. What salary range are employers offering?
3. Which skills are most frequently requested?
4. Which companies are hiring for this role?
5. How competitive is the hiring market?
6. How difficult will it be to hire for this role?


## 2. Features
- **Explicit LangGraph `StateGraph`** with typed `AgentState` and `MemorySaver` checkpointing.
- **Human-in-the-Loop Clarification** using `interrupt()` and `Command(resume=...)` on the same `thread_id`.
- **Real Job Postings (Default: Jobicy)**: Uses **Jobicy's free public Jobs API** (`https://jobicy.com/api/jobs`, no API key required) wrapped in a LangChain `@tool` (`search_jobicy_jobs`) with an LLM tool-calling loop and `nextCursor` pagination. Note: Jobicy indexes **remote-only** postings and cannot filter by specific cities such as `Bangalore` or `Pune`.
- **Optional City-Level Provider (Adzuna)**: `app/tools/adzuna_tool.py` is included as an optional provider for city-specific searches (e.g., `Bangalore`, `Texas`), requiring `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` in `.env`.
- **Bounded Search Broadening** (maximum 2 retries) when posting volume is below threshold.
- **Deterministic + Batch-Safe Analytics**:
  - Salary normalization (annual/monthly/hourly) with strict exclusion of unknown periods.
  - Skill normalization (e.g., `Postgres` → `PostgreSQL`, `PowerBI` → `Power BI`) counted at most once per posting.
  - Batch processing for >200 postings without double-counting.
- **Dual Output Formats**: Validated Pydantic `MarketBrief` JSON and client-ready Markdown.
- **SaaS-style Streamlit Dashboard**: Calls the FastAPI service, shows backend-confirmed LangGraph progress, and supports same-thread clarification/resume.

## 3. Technology Stack
- Python 3.11+
- LangGraph & LangChain (`@tool`, `with_structured_output`, `bind_tools`)
- Pydantic v2 & `pydantic-settings`
- FastAPI & Uvicorn
- Streamlit
- Pandas & HTTPX
- Pytest

## 4. Architecture & LangGraph Workflow
```
START
  │
  ▼
intake_request
  │
  ▼
check_request_clarity
  ├── (ambiguous) ──▶ clarify_request [interrupt() / Command(resume=...)] ──┐
  │                                                                         ▼
  └── (clear) ──────────────────────────────────────────────────▶ create_search_plan
                                                                            │
                                                                            ▼
                                                                  fetch_job_postings
                                                                            │
                                                                            ▼
                                                                evaluate_posting_count
                                                                   ├── (< threshold & retries < 2) ──▶ broaden_search ──┐
                                                                   │                                                    │
                                                                   └────────────────────────────────────────────────────┘
                                                                   │
                                                                   ▼ (sufficient or retries == 2)
                                                              analyse_market
                                                                   │
                                                                   ▼
                                                          generate_market_brief
                                                                   │
                                                                   ▼
                                                                  END
```

## 5. Installation & Environment Setup
```bash
cd talent-market-scout-ai-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Edit `.env` and add your `OPENAI_API_KEY` or `GROQ_API_KEY` (set `LLM_PROVIDER=openai` or `LLM_PROVIDER=groq`). Jobicy's Jobs API requires no API key.

## 6. How to Run
Start the backend first, then the dashboard. The dashboard uses `http://127.0.0.1:8000` by default; change the backend URL from **Settings** if needed.

**FastAPI Backend:**
```bash
uvicorn app.main:app --reload --port 8000
```

**Streamlit Dashboard** (open http://localhost:8501):
```bash
streamlit run frontend/streamlit_app.py --server.fileWatcherType none
```
The dashboard's **Previous Reports** list is limited to the current browser session; the backend currently uses in-memory checkpoints and does not provide persistent report history.

## 7. How to Execute Tests
```bash
pytest -v
```
*(The tests in `tests/` use mocked Jobicy/LLM responses so they run deterministically offline without external API calls.)*

## 8. Sample Runs
- **Sample A (Clear Request — `Data Analyst, Bangalore`)**: See `samples/clear_request/`
- **Sample B (Ambiguous Request — `Engineer, Texas`)**: See `samples/ambiguous_request/`
*(Note: The included sample outputs are clearly labelled **demonstration fixture runs** generated through the compiled LangGraph pipeline, not live Jobicy API responses.)*

## 9. Frontend Screenshots
To add screenshots of the Streamlit dashboard:
1. Run `streamlit run frontend/streamlit_app.py --server.fileWatcherType none`.
2. Capture screenshots of the **New Market Search**, **Clarification**, and **Results Dashboard** views, save them under `docs/screenshots/`, and embed them here with `![Dashboard](docs/screenshots/dashboard.png)`.

## 10. Known Limitations & Future Improvements
- **Limitations**: Jobicy provides **remote-only** job postings and its `geo` filter only supports broad regions (`usa`, `uk`, `europe`, `apac`, etc., not city names like `Bangalore` or `Pune`); `MemorySaver` stores checkpoints in-memory (non-persistent across server restarts).
- **Future Improvements**: Swap `MemorySaver` for `SqliteSaver`/`PostgresSaver`, add LangGraph `Send` API for parallel batch workers, and support multi-board aggregation.

### LLM availability

The default Groq model is `openai/gpt-oss-120b`. Legacy Groq model IDs from older .env files are migrated on startup. Only the explicitly selected LLM provider is used; if its credentials or requests fail, the existing deterministic analysis remains available. The job API remains explicit (`jobicy` or `adzuna`); the agent uses the corresponding tool and normalizer.
