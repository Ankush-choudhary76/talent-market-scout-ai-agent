"""SaaS-style Talent Market Intelligence Dashboard (Streamlit) for Talent Market Scout."""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from langgraph.types import Command

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.agent.graph import build_graph

st.set_page_config(
    page_title="Talent Market Scout | Talent Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# SaaS Dashboard Styling: Dark Navy Sidebar + Clean White/Slate Main Content
st.markdown(
    """
    <style>
    .stApp { background-color: #f8fafc; color: #0f172a; }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        color: #f8fafc;
    }
    section[data-testid="stSidebar"] * { color: #e2e8f0; }
    section[data-testid="stSidebar"] .stRadio label { color: #e2e8f0 !important; font-weight: 500; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1200px; }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .saas-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .badge-high { background:#16a34a; color:#fff; padding:2px 8px; border-radius:6px; font-size:0.75rem; font-weight:600; }
    .badge-medium { background:#d97706; color:#fff; padding:2px 8px; border-radius:6px; font-size:0.75rem; font-weight:600; }
    .badge-low { background:#dc2626; color:#fff; padding:2px 8px; border-radius:6px; font-size:0.75rem; font-weight:600; }
    .badge-accent { background:#eef2ff; color:#4f46e5; border:1px solid #c7d2fe; padding:2px 8px; border-radius:6px; font-size:0.75rem; font-weight:600; }
    .stButton > button[kind="primary"] {
        background-color: #2563eb;
        border-color: #2563eb;
        color: #ffffff;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session State Initialization
for key, default in {
    "graph": None,
    "thread_id": None,
    "status": "idle",
    "interrupt_payload": None,
    "result": None,
    "history": [],
    "api_base_url": "http://localhost:8000/api/v1",
    "use_fastapi": True,
    "data_source_label": "Live API (Jobicy)",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state.graph is None:
    st.session_state.graph = build_graph()


def _call_start(payload: dict) -> dict:
    """Start scout via FastAPI backend, falling back to local LangGraph if server is offline."""
    if st.session_state.use_fastapi:
        try:
            r = requests.post(f"{st.session_state.api_base_url}/scout/start", json=payload, timeout=30)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "raw_input": f"{payload['role']}, {payload['location']}",
        "hiring_request": payload,
    }
    res = st.session_state.graph.invoke(initial_state, config=config)
    snap = st.session_state.graph.get_state(config)
    if snap.next:
        interrupts = [intr.value for t in snap.tasks for intr in getattr(t, "interrupts", [])]
        return {"thread_id": thread_id, "status": "interrupted", "interrupts": interrupts}
    return {
        "thread_id": thread_id,
        "status": "completed",
        "interrupts": [],
        "market_brief": res.get("market_brief"),
        "markdown_report": res.get("markdown_report"),
        "json_report": res.get("json_report"),
    }


def _call_resume(thread_id: str, resume_payload: dict) -> dict:
    """Resume interrupted scout via FastAPI backend or local LangGraph on the same thread_id."""
    if st.session_state.use_fastapi:
        try:
            r = requests.post(
                f"{st.session_state.api_base_url}/scout/resume",
                json={"thread_id": thread_id, **resume_payload},
                timeout=30,
            )
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass

    config = {"configurable": {"thread_id": thread_id}}
    res = st.session_state.graph.invoke(Command(resume=resume_payload), config=config)
    return {
        "thread_id": thread_id,
        "status": "completed",
        "interrupts": [],
        "market_brief": res.get("market_brief"),
        "markdown_report": res.get("markdown_report"),
        "json_report": res.get("json_report"),
    }


def _render_report(res: dict, source_badge: str, key_prefix: str = "main"):
    """Render the full MarketBrief results dashboard."""
    brief = res.get("market_brief") or {}
    if not brief:
        st.error("No market brief was generated.")
        return

    demand = brief["demand"]
    sal = brief["salary_statistics"]
    outlook = brief["hiring_outlook"]
    rn = brief["run_notes"]

    # Header & Downloads
    h_left, h_right = st.columns([3, 1])
    with h_left:
        st.markdown(
            f"### {brief['role']} — {brief['location']} "
            f"<span class='badge-accent'>{source_badge}</span>",
            unsafe_allow_html=True,
        )
    with h_right:
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download JSON",
            data=res.get("json_report") or json.dumps(brief, indent=2),
            file_name="market_brief.json",
            mime="application/json",
            use_container_width=True,
            key=f"{key_prefix}_dl_json",
        )
        d2.download_button(
            "Download MD",
            data=res.get("markdown_report") or "",
            file_name="market_brief.md",
            mime="text/markdown",
            use_container_width=True,
            key=f"{key_prefix}_dl_md",
        )

    if rn.get("api_errors_or_limitations"):
        with st.expander("Provider & Data Coverage Notes", expanded=(demand["total_postings"] == 0)):
            for note in rn["api_errors_or_limitations"]:
                st.warning(note)

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Job Postings", demand["total_postings"])
    c2.metric("Unique Employers", demand["unique_employers"])
    c3.metric(
        f"Median Salary ({sal['currency']})",
        f"{sal['median_salary']:,.0f}" if sal.get("median_salary") else "N/A",
    )
    c4.metric("Hiring Outlook", outlook["rating"])

    t_over, t_sal, t_skills, t_insights = st.tabs(
        ["Overview & Recommendations", "Compensation", "Skills & Companies", "Insights & Evidence"]
    )

    with t_over:
        st.markdown(f"<div class='saas-card'><strong>Executive Summary</strong><br>{brief['summary']}</div>", unsafe_allow_html=True)
        st.info(f"**Hiring Outlook ({outlook['rating']}):** {outlook['explanation']}")
        rec = brief["recommendations"]
        st.subheader("Recommendations")
        st.write(f"- **Suggested Job Title:** {rec['suggested_job_title']}")
        st.write(f"- **Recommended Salary Band:** {rec['recommended_salary_band']}")
        st.write(f"- **Top Skills to Highlight:** {', '.join(rec['top_skills_to_highlight']) or 'N/A'}")
        for item in rec["hiring_recommendations"]:
            st.write(f"  - {item}")

    with t_sal:
        st.subheader(f"Salary Statistics ({sal['currency']}, {sal['period']})")
        st.caption(sal.get("notes", ""))
        if sal["observation_count"] > 0:
            sal_df = pd.DataFrame(
                {
                    "Percentile": ["Min", "25th (P25)", "Median", "75th (P75)", "Max"],
                    "Annual Salary": [
                        sal["min_salary"],
                        sal["p25_salary"],
                        sal["median_salary"],
                        sal["p75_salary"],
                        sal["max_salary"],
                    ],
                }
            )
            st.bar_chart(sal_df.set_index("Percentile"))
            st.dataframe(sal_df, use_container_width=True, hide_index=True)
        else:
            st.warning("No usable salary observations were disclosed in the fetched postings.")

    with t_skills:
        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Top Requested Skills")
            if brief["top_skills"]:
                sk_df = pd.DataFrame(brief["top_skills"])[["skill", "category", "count", "percentage"]]
                st.bar_chart(sk_df.head(10).set_index("skill")["percentage"])
                st.dataframe(sk_df, use_container_width=True, hide_index=True)
            else:
                st.write("No skills extracted.")
        with col_r:
            st.subheader("Companies Hiring")
            if demand["top_employers"]:
                emp_df = pd.DataFrame(demand["top_employers"])
                st.dataframe(emp_df, use_container_width=True, hide_index=True)
            else:
                st.write("No employer data available.")

    with t_insights:
        st.subheader("Confidence-Tagged Insights")
        for ins in brief["insights"]:
            conf = ins["confidence"].lower()
            badge_cls = f"badge-{conf}" if conf in ("high", "medium", "low") else "badge-low"
            ev_ids = ", ".join(ins.get("evidence_ids") or []) or "None"
            st.markdown(
                f"<div class='saas-card'>"
                f"<span class='{badge_cls}'>{ins['confidence']}</span> "
                f"<strong>{ins['finding']}</strong> "
                f"<em>(Evidence count: {ins['supporting_postings_count']} | IDs: {ev_ids})</em><br>"
                f"<small>{ins['explanation']}</small></div>",
                unsafe_allow_html=True,
            )
        # Run Notes remain in the downloaded JSON/Markdown reports


# Sidebar Navigation
with st.sidebar:
    st.markdown("## 🔍 Talent Market Scout")
    st.caption("Joveo Talent Intelligence")
    st.divider()
    nav = st.radio(
        "Navigation",
        ["New Market Search", "Previous Reports"],
        label_visibility="collapsed",
    )

if nav == "New Market Search":
    st.title("New Market Search")
    st.write("Turn any role and location into real-time hiring intelligence—compensation, in-demand skills, and market outlook in seconds.")

    with st.form("search_form"):
        c1, c2 = st.columns(2)
        role = c1.text_input("Job Role *", placeholder="e.g., Data Analyst or Engineer")
        location = c2.text_input("Location *", placeholder="e.g., Remote, USA, Bangalore")
        c3, c4 = st.columns(2)
        experience = c3.selectbox("Experience Level", ["", "Junior", "Mid-level", "Senior", "Lead"])
        emp_type = c4.selectbox("Employment Type", ["", "Full-time", "Contract", "Part-time"])
        submitted = st.form_submit_button("Generate Report", type="primary")

    if submitted:
        if not role.strip() or not location.strip():
            st.error("Please enter both a Job Role and Location.")
        else:
            payload = {
                "role": role.strip(),
                "location": location.strip(),
                "seniority": experience or None,
                "work_mode": None,
                "target_postings": 50,
            }
            with st.status("Running Talent Market Scout...", expanded=True) as status_box:
                st.write("1. Understanding request & checking ambiguity...")
                resp = _call_start(payload)
                if resp["status"] == "interrupted":
                    st.session_state.thread_id = resp["thread_id"]
                    st.session_state.status = "interrupted"
                    st.session_state.interrupt_payload = resp["interrupts"][0] if resp["interrupts"] else {}
                    st.session_state.result = None
                    status_box.update(label="Waiting for clarification", state="running")
                else:
                    st.write("2. Creating search plan, fetching job postings & analysing market...")
                    st.session_state.thread_id = resp["thread_id"]
                    st.session_state.status = "completed"
                    st.session_state.interrupt_payload = None
                    st.session_state.result = resp
                    st.session_state.data_source_label = "Live API (Jobicy)"
                    st.session_state.history.insert(0, resp)
                    status_box.update(label="Report generated", state="complete")

    if st.session_state.status == "interrupted" and st.session_state.interrupt_payload:
        st.warning("Need a bit more detail to narrow down your search — please answer the quick questions below so we can pull the most accurate market data.")
        intr = st.session_state.interrupt_payload
        st.write(f"**Reason:** {intr.get('reason', '')}")
        questions = intr.get("questions", [])
        with st.form("clarify_form"):
            refined_role = st.text_input("Refined Job Role", value=role)
            answers = [st.text_input(f"Q{i+1}: {q}", key=f"clar_{i}") for i, q in enumerate(questions)]
            resume_btn = st.form_submit_button("Submit & Resume", type="primary")

        if resume_btn:
            with st.spinner("Resuming on same thread_id: creating search plan, fetching postings & analysing market..."):
                resp = _call_resume(
                    st.session_state.thread_id,
                    {"role": refined_role.strip(), "answers": answers},
                )
                st.session_state.status = "completed"
                st.session_state.interrupt_payload = None
                st.session_state.result = resp
                st.session_state.data_source_label = "Live API (Jobicy)"
                st.session_state.history.insert(0, resp)
                st.rerun()

    if st.session_state.status == "completed" and st.session_state.result:
        _render_report(st.session_state.result, st.session_state.data_source_label)

elif nav == "Previous Reports":
    st.title("Previous Reports")
    if st.session_state.history:
        for idx, item in enumerate(st.session_state.history):
            b = item.get("market_brief") or {}
            with st.expander(f"Session Run {idx+1}: {b.get('role')} ({b.get('location')})"):
                _render_report(item, "Session Run (Jobicy)", key_prefix=f"hist_{idx}")
    else:
        st.info("No searches run in this session yet.")

    st.subheader("Demonstration Fixture Samples")
    sample_choice = st.selectbox("Load Sample Fixture", ["None", "Data Analyst, Bangalore (Clear)", "Engineer, Texas (Ambiguous)"])
    if sample_choice != "None":
        folder = "clear_request" if "Bangalore" in sample_choice else "ambiguous_request"
        base = Path(__file__).resolve().parent.parent / "samples" / folder
        if (base / "report.json").exists():
            brief_data = json.loads((base / "report.json").read_text())
            md_data = (base / "report.md").read_text() if (base / "report.md").exists() else ""
            _render_report(
                {"market_brief": brief_data, "json_report": json.dumps(brief_data, indent=2), "markdown_report": md_data},
                "Demonstration Fixture",
                key_prefix="fixture",
            )
