from __future__ import annotations
import logging
import os
import re
import shutil

# Evidence-driven defaults are applied in the run task (cleaning_overrides={}); no customer override control is exposed.
logger = logging.getLogger(__name__)

import json
from html import escape as html_escape
import tempfile
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from numbers import Number
from pathlib import Path

import pandas as pd
import streamlit as st

from app.services.natural_language_query import (
    NaturalLanguageQueryService,
)
from app.services.analytics.analytics_service import (
    AnalyticsService,
)
from app.services.analytics.data_quality import (
    DataQualityService,
)
from app.services.analytics.chart_advisor import (
    ChartAdvisor,
)
from app.services.analytics.suggested_questions import suggest_schema_questions
from app.services.analytics.chart_semantic_contract import assess_chart_semantics
from app.services.contracts.customer_result import build_customer_result_contract
from app.services.observability.run_control import RUN_CONTROL
from app.services.analytics.semantic_presentation import (
    humanize_identifier, measure_display_label,
)
from app.services.analytics.visualization_contract import (
    visualization_result_is_usable, unique_visualization_failure_count, unique_stage_failure_details,
)
from app.services.dashboard_store import DashboardStore
from app.state.platform_state import (
    WorkflowStage,
)
from app.artifacts.kpi_catalog import (
    KPIStatus,
)
from streamlit_app.services.pilot_runtime import (
    PilotRuntime,
)
from streamlit_app.services.run_tasks import ANALYSIS_TASKS, stage_retry_inputs
from streamlit_app.workspace_ui import render_workspace
from streamlit_app.run_status import derive_run_status
from streamlit_app.response_format import normalize_markdown_response, natural_chart_title
from streamlit_app.chart_quality import choose_display_chart_type, format_category_label, prepare_numeric_chart_frame
from app.services.retention_policy import record_workspace_activity, retention_status


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================


def _navigate_workspace(workspace: str):
    st.session_state.active_workspace = workspace


@st.fragment(run_every="1s")
def _render_active_analysis_task():
    """Poll analysis in the background without blocking the customer page."""
    task_id = st.session_state.get("active_analysis_task")
    task = ANALYSIS_TASKS.get(task_id)
    if task is None:
        st.session_state.active_analysis_task = None
        st.warning("The analysis task is no longer available. Start a new analysis to continue.")
        st.rerun(scope="app")
        return

    st.markdown(
        """
        <div class="axo-overview-header">
          <div class="axo-breadcrumb">WORKSPACE <span>›</span> ANALYSIS PROGRESS</div>
          <div class="axo-overview-title">Building your analytics workspace</div>
          <div class="axo-overview-subtitle">Your data is being profiled, metrics are being validated, and useful visualizations are being prepared.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    snapshot = RUN_CONTROL.snapshot(task.run_id) or {"status": "starting", "stage": "starting", "progress": 0.02, "active": True}
    public_stage_labels = {
        "starting": "Preparing your workspace", "bootstrap": "Preparing your workspace",
        "ingestion": "Loading your data", "schema": "Understanding your data",
        "data_preparation": "Checking data quality", "prepared_quality_gate": "Validating your data",
        "business": "Discovering business concepts", "modeling": "Mapping supported relationships",
        "validation": "Validating the data model", "repair": "Resolving data-model issues",
        "mart": "Preparing analytical data", "mart_execution": "Preparing analytical data",
        "cortex_capability": "Checking AI capabilities", "text_intelligence": "Analyzing text fields",
        "kpi": "Preparing business metrics", "kpi_evidence": "Preparing analytical evidence",
        "kpi_discovery": "Discovering business metrics", "kpi_validation": "Validating metric definitions",
        "kpi_selection": "Selecting complementary metrics", "kpi_ready": "Draft metrics prepared",
        "kpi_execution": "Calculating business metrics",
        "visualization": "Preparing visualizations", "semantic": "Checking answer definitions",
        "evaluation": "Checking result quality", "product": "Preparing your workspace",
        "governance": "Finalizing your results", "ask_your_data": "Answering your question",
        "cancellation_requested": "Stopping the analysis",
    }
    stage_key = str(snapshot.get("stage") or "starting").replace("_complete", "")
    stage_label = public_stage_labels.get(stage_key, "Preparing your results")
    try:
        progress_value = max(0.0, min(1.0, float(snapshot.get("progress") or 0.02)))
    except (TypeError, ValueError):
        progress_value = 0.02
    st.progress(progress_value, text=stage_label)
    st.caption("AnalytixOS runs the full analysis before opening your workspace. Larger sources and AI-assisted analyses may take longer.")
    st.markdown("**What happens next**")
    stage_columns = st.columns(4)
    for col, label in zip(stage_columns, ["Understand data", "Build metrics", "Calculate metrics", "Prepare visuals"]):
        with col:
            st.markdown(f"<div class='axo-studio-step'><div class='axo-studio-step-title'>{label}</div></div>", unsafe_allow_html=True)

    if task.future is not None and task.future.done():
        result = None
        try:
            result = task.future.result()
        except Exception:
            logger.exception("background_analysis_task_failed", extra={"run_id": task.run_id})
            recovered_state = getattr(task.runtime, "last_state", None) if task.runtime is not None else None
            recovered_outputs = 0
            if recovered_state is not None:
                recovered_outputs = sum(1 for name in ("kpi_execution_results", "visualization_execution_results") if getattr(recovered_state, name, None))
                recovered_outputs += int(bool(getattr(getattr(recovered_state, "insight_portfolio", None), "insights", [])))
            if recovered_state is not None and getattr(recovered_state, "project_name", None) and recovered_outputs:
                result = recovered_state
                st.session_state.analysis_task_notice = "The analysis stopped before every result was ready. Verified results already created were retained."
            else:
                st.session_state.analysis_task_notice = (
                    "The analysis was cancelled. Your source files were not changed."
                    if snapshot.get("cancelled") or snapshot.get("status") == "cancelled"
                    else "We couldn’t finish setting up this analysis. Your source files were not changed; please try again."
                )
        if result is not None and getattr(result, "project_name", None):
            runtime = task.runtime
            st.session_state.runs[result.project_name] = {
                "runtime": runtime,
                "state": result,
                "filenames": task.filenames,
                "frames": task.frames,
            }
            st.session_state.active_run_id = result.project_name
            st.session_state.active_workspace = "Overview"
            if str(getattr(getattr(result, "workflow_status", None), "value", getattr(result, "workflow_status", ""))).casefold() == "failed":
                st.session_state.analysis_task_notice = "Some results may be unavailable. Verified outputs have been retained where possible."
        else:
            if task.runtime is not None:
                try:
                    task.runtime.close()
                except Exception:
                    pass
        ANALYSIS_TASKS.remove(task_id)
        st.session_state.active_analysis_task = None
        st.rerun(scope="app")
        return

    cancel_col, note_col = st.columns([1, 4])
    if cancel_col.button("Cancel analysis", type="secondary", key=f"cancel_background_analysis_{task_id}"):
        outcome = ANALYSIS_TASKS.cancel(task_id)
        if outcome.get("accepted"):
            st.info("Cancellation requested. AnalytixOS will stop the active query when supported and halt at the next safe workflow boundary.")
        else:
            st.caption("This analysis has already finished or is still starting.")
    note_col.caption("Progress is updated by the analysis workflow and query gateway; detailed diagnostics remain in internal run logs.")


st.set_page_config(
    page_title="AnalytixOS · AI Analytics Workspace",
    page_icon="🔷",
    layout="wide",
)

st.markdown(
    """
<style>
:root {
  --axo-bg: #070B14;
  --axo-surface: #0C1424;
  --axo-surface-raised: #111D32;
  --axo-border: #22334F;
  --axo-blue: #4388FF;
  --axo-cyan: #43C9F5;
  --axo-text: #F1F6FF;
  --axo-muted: #9CAFCB;
}
.block-container { max-width: 1370px; padding-top: 1.55rem; padding-bottom: 3.2rem; }
[data-testid="stAppViewContainer"] {
  color: var(--axo-text);
  background:
    radial-gradient(ellipse at 49% -10%, rgba(35, 104, 219, .19), transparent 39%),
    radial-gradient(ellipse at 100% 26%, rgba(27, 74, 150, .10), transparent 31%),
    #070B14;
}
[data-testid="stHeader"] { background: rgba(7, 11, 20, .74); }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #080E1A 0%, #0A1221 100%);
  border-right: 1px solid #1A2941;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #F1F6FF; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] small { color: #9CAFCB; }
[data-testid="stSidebar"] [data-testid="stButton"] button {
  min-height: 2.5rem; width: 100%; text-align: left; border-radius: 10px;
  border: 1px solid transparent; font-weight: 560; transition: all .18s ease;
  background: transparent; color: #AFC0D9;
}
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
  background: linear-gradient(110deg, rgba(39, 104, 216, .30), rgba(48, 137, 255, .13));
  color: #F6FAFF; border-color: #285BA6; box-shadow: inset 3px 0 0 #4388FF;
}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
  background: #111E33; border-color: #2B4162; color: #FFFFFF; transform: translateX(2px);
}
[data-testid="stMetric"] {
  background: linear-gradient(145deg, #0E192B, #0B1322); border: 1px solid #21334E;
  border-radius: 15px; padding: 14px 16px; box-shadow: 0 7px 25px rgba(0,0,0,.13);
  transition: transform .18s ease, border-color .18s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-2px); border-color: #2B568E; }
[data-testid="stMetricLabel"] { color: #9CAFCB; font-size: .82rem; font-weight: 560; }
[data-testid="stMetricValue"] { color: #F3F7FF; font-weight: 730; letter-spacing: -.035em; }
[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: #22334F !important; border-radius: 16px !important; background: rgba(12, 20, 36, .82);
}
[data-testid="stExpander"] { border: 1px solid #22334F; border-radius: 13px; background: rgba(12, 20, 36, .72); }
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stPlotlyChart"] { border: 1px solid #1E2E48; border-radius: 14px; padding: 4px; background: #0B1322; }
[data-testid="stDataFrame"] { border: 1px solid #22334F; border-radius: 12px; background: #0B1322; }
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button, [data-testid="stFormSubmitButton"] button {
  border-radius: 10px; font-weight: 630; transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
}
[data-testid="stButton"] button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {
  background: linear-gradient(105deg, #2563EB, #347FF5); border: 1px solid #5593FF;
  color: #FFFFFF; box-shadow: 0 7px 23px rgba(37, 99, 235, .22);
}
[data-testid="stButton"] button[kind="primary"]:hover { box-shadow: 0 10px 30px rgba(37, 99, 235, .32); transform: translateY(-1px); }
h1, h2, h3, h4 { color: #F1F6FF; letter-spacing: -.035em; }
h1 { font-weight: 780; }
h2, h3 { font-weight: 700; }
p, li { color: #CBD7E9; line-height: 1.58; }
small, .small-muted { color: #90A4C2; }
hr { border-color: #20314B; }

/* AnalytixOS landing page */
.axo-brand { display:flex; align-items:center; justify-content:center; gap:10px; color:#F4F8FF; }
.axo-brand-mark {
  display:inline-flex; width:37px; height:37px; align-items:center; justify-content:center;
  border-radius:11px; color:#B6DDFF; font-size:22px; font-weight:800;
  background:linear-gradient(145deg, rgba(50,125,255,.30), rgba(43,199,245,.10));
  border:1px solid rgba(82,151,255,.48); box-shadow:0 0 28px rgba(50,125,255,.12);
}
.axo-eyebrow {
  display:inline-flex; align-items:center; gap:8px; padding:6px 11px; border-radius:999px;
  border:1px solid #24456F; color:#9CC8FF; background:rgba(26,75,139,.18);
  font-size:.70rem; font-weight:740; letter-spacing:.12em; text-transform:uppercase;
}
.axo-live-dot { width:6px; height:6px; display:inline-block; border-radius:50%; background:#48B8FF; box-shadow:0 0 12px rgba(72,184,255,.8); }
.axo-landing { text-align:center; padding: 28px 8px 15px; }
.axo-title {
  margin:17px auto 12px; max-width:900px; color:#F7FAFF;
  font-size:clamp(2.15rem, 5vw, 4.0rem); line-height:1.04; letter-spacing:-.065em; font-weight:820;
}
.axo-title-gradient { background:linear-gradient(95deg,#F5F9FF 8%,#78B4FF 53%,#50D2F5 96%); color:transparent; -webkit-background-clip:text; background-clip:text; }
.axo-subtitle { max-width:720px; margin:0 auto; color:#9CAFCB; font-size:1.02rem; line-height:1.72; }
.axo-upload-shell {
  position:relative; overflow:hidden; padding:25px 26px 22px; margin:18px 0 8px;
  border:1px solid #28518A; border-radius:21px;
  background:linear-gradient(145deg, rgba(15,29,51,.97), rgba(10,19,34,.98));
  box-shadow:0 24px 75px rgba(0,0,0,.27), 0 0 45px rgba(37,99,235,.07);
}
.axo-upload-shell:before { content:''; position:absolute; left:13%; right:13%; top:0; height:1px; background:linear-gradient(90deg,transparent,#5298FF, #40C9F4,transparent); opacity:.9; }
.axo-upload-heading { color:#F1F6FF; font-size:1.17rem; font-weight:730; letter-spacing:-.025em; margin:0 0 5px; }
.axo-upload-copy { color:#8FA5C4; font-size:.87rem; margin:0 0 16px; }
.axo-upload-icon {
  display:inline-flex; align-items:center; justify-content:center; width:57px; height:57px; border-radius:17px;
  color:#8CC7FF; font-size:27px; background:linear-gradient(145deg,rgba(46,112,231,.24),rgba(42,196,242,.08));
  border:1px solid #2B548B; box-shadow:0 0 30px rgba(46,112,231,.12); margin-bottom:12px;
}
[data-testid="stFileUploaderDropzone"] {
  min-height:144px; display:flex; align-items:center; justify-content:center;
  background:rgba(5,12,23,.50) !important; border:1.5px dashed #376DB1 !important;
  border-radius:15px !important; padding:20px 16px !important; transition:all .18s ease;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color:#55A5FF !important; background:rgba(25,66,119,.20) !important; }
[data-testid="stFileUploaderDropzone"] div, [data-testid="stFileUploaderDropzone"] span { color:#D5E4FA !important; }
[data-testid="stFileUploaderDropzone"] button { border-radius:8px !important; background:#172B49 !important; border:1px solid #345A8B !important; color:#E5F0FF !important; }
.axo-file-note { text-align:center; color:#778EAE; font-size:.75rem; margin-top:10px; }
.axo-flow-label { text-align:center; color:#637B9D; font-size:.71rem; letter-spacing:.11em; text-transform:uppercase; margin:14px 0 10px; }
.axo-feature-title { color:#EAF2FF; font-size:.96rem; font-weight:700; margin-bottom:5px; }
.axo-feature-copy { color:#8FA3C0; font-size:.81rem; line-height:1.55; }
.axo-footer-note { text-align:center; color:#647A99; font-size:.75rem; margin-top:22px; }

/* Branded workflow loader */
.aa-loader {
  position:relative; overflow:hidden; display:flex; align-items:center; gap:23px; padding:28px;
  border:1px solid #28518A; border-radius:20px;
  background:linear-gradient(118deg,#0E1B30 0%,#0B1527 58%,#101A31 100%);
  box-shadow:0 15px 50px rgba(0,0,0,.18); margin:13px 0 20px;
}
.aa-loader:after { content:''; position:absolute; top:0; left:-35%; height:2px; width:35%; background:linear-gradient(90deg,transparent,#4388FF,#43C9F5,transparent); animation:aa-sweep 2.2s ease-in-out infinite; }
.aa-orbit { width:68px; height:68px; flex:0 0 68px; position:relative; border-radius:50%; border:1px solid #284D7E; background:radial-gradient(circle,rgba(54,128,255,.13),transparent 68%); animation:aa-breathe 2.4s ease-in-out infinite; }
.aa-orbit:before { content:''; position:absolute; inset:8px; border-radius:50%; border:3px solid transparent; border-top-color:#4388FF; border-right-color:#43C9F5; border-bottom-color:rgba(67,136,255,.12); animation:aa-spin 1.25s linear infinite; }
.aa-orbit:after { content:''; position:absolute; width:9px; height:9px; border-radius:50%; background:#43C9F5; top:7px; left:12px; box-shadow:0 0 18px rgba(67,201,245,.62); }
.aa-loader-trust-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:10px 0 20px; }
.aa-loader-trust-card { border:1px solid #1F3658; border-radius:13px; padding:13px 14px; background:linear-gradient(145deg,rgba(14,27,47,.92),rgba(9,17,31,.92)); min-width:0; }
.aa-loader-trust-kicker { color:#6EA8FF; font-size:.63rem; font-weight:800; letter-spacing:.1em; margin-bottom:7px; }
.aa-loader-trust-title { color:#ECF4FF; font-weight:700; font-size:.91rem; margin-bottom:5px; }
.aa-loader-trust-copy { color:#91A7C6; font-size:.75rem; line-height:1.5; }
@media (max-width: 900px) { .aa-loader-trust-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media (max-width: 500px) { .aa-loader-trust-grid { grid-template-columns:1fr; } }
.aa-loader-title { color:#F1F6FF; font-weight:750; font-size:1.16rem; letter-spacing:-.025em; margin-bottom:5px; }
.aa-loader-copy { color:#9CAFCB; font-size:.9rem; line-height:1.55; max-width:700px; }
.aa-loader-pills { display:flex; flex-wrap:wrap; gap:7px; margin-top:12px; }
.aa-loader-pill { border:1px solid #29415F; border-radius:999px; padding:4px 9px; font-size:.74rem; color:#B6CBE5; background:rgba(19,37,62,.75); }
@keyframes aa-spin { to { transform:rotate(360deg); } }
@keyframes aa-breathe { 0%,100% { transform:scale(.98); box-shadow:0 0 0 0 rgba(67,136,255,.02); } 50% { transform:scale(1.04); box-shadow:0 0 0 9px rgba(67,136,255,.045); } }
@keyframes aa-sweep { 0% { left:-35%; opacity:0; } 15% { opacity:1; } 85% { opacity:1; } 100% { left:110%; opacity:0; } }
@media (max-width: 760px) {
 .block-container { padding-top:1rem; }
 .axo-landing { padding-top:12px; }
 .axo-title { font-size:2.2rem; }
 .axo-upload-shell { padding:20px 14px 16px; }
 .aa-loader { padding:20px; gap:14px; }
 .aa-orbit { width:54px; height:54px; flex-basis:54px; }
}
@media (prefers-reduced-motion: reduce) {
 .aa-orbit, .aa-orbit:before, .aa-loader:after, [data-testid="stMetric"], [data-testid="stSidebar"] [data-testid="stButton"] button { animation:none !important; transition:none !important; transform:none !important; }
}

/* Executive Overview and Dashboard Studio: customer-facing product surfaces. */
.axo-overview-header { margin: 2px 0 18px; }
.axo-breadcrumb { color:#7890B1; font-size:.70rem; font-weight:760; letter-spacing:.12em; margin-bottom:11px; }
.axo-breadcrumb span { color:#4F78AF; margin:0 8px; }
.axo-overview-title-row { display:flex; align-items:flex-start; justify-content:space-between; gap:18px; flex-wrap:wrap; }
.axo-overview-title { color:#F4F8FF; font-size:clamp(1.75rem,3.1vw,2.45rem); line-height:1.12; font-weight:790; letter-spacing:-.055em; }
.axo-overview-subtitle { color:#9CAFCB; font-size:.94rem; margin-top:7px; max-width:760px; line-height:1.55; }
.axo-status-chip { display:inline-flex; align-items:center; gap:8px; padding:9px 12px; border:1px solid #2A3D57; border-radius:10px; background:rgba(15,29,48,.78); color:#C5D5EA; font-size:.78rem; font-weight:680; white-space:nowrap; }
.axo-status-dot { width:7px; height:7px; display:inline-block; border-radius:50%; background:#60A5FA; }
.axo-status-chip.success { border-color:#1D5E54; color:#72E0BD; background:rgba(9,64,55,.18); }
.axo-status-chip.success .axo-status-dot { background:#34D399; box-shadow:0 0 10px rgba(52,211,153,.45); }
.axo-status-chip.warning { border-color:#70552B; color:#FFD18A; background:rgba(99,65,16,.16); }
.axo-status-chip.warning .axo-status-dot { background:#FBBF24; }
.axo-overview-meta { display:flex; align-items:center; flex-wrap:wrap; gap:9px; margin-top:18px; padding:11px 13px; border:1px solid #223650; border-radius:11px; background:linear-gradient(100deg,rgba(17,31,51,.86),rgba(11,21,36,.88)); color:#8EA5C3; font-size:.76rem; }
.axo-overview-meta span { padding-right:12px; border-right:1px solid #263B57; }
.axo-overview-meta span:last-child { border-right:0; padding-right:0; }
.axo-section-title { margin:4px 0 2px; color:#F0F6FF; font-size:1.16rem; font-weight:740; letter-spacing:-.025em; }
.axo-section-copy { margin:0 0 11px; color:#8FA5C4; font-size:.82rem; line-height:1.5; }
.axo-studio-hero { padding:19px 21px 17px; border:1px solid #27466F; border-radius:16px; margin:6px 0 13px; background:linear-gradient(112deg,rgba(17,38,67,.94),rgba(12,22,39,.96)); box-shadow:0 12px 35px rgba(0,0,0,.14); }
.axo-studio-hero-title { color:#F3F8FF; font-size:1.24rem; font-weight:760; letter-spacing:-.03em; margin-bottom:5px; }
.axo-studio-hero-copy { color:#A6BAD6; font-size:.86rem; line-height:1.55; }
.axo-studio-steps { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin:12px 0 16px; }
.axo-studio-step { border:1px solid #223650; border-radius:12px; padding:13px 14px; background:rgba(13,25,43,.78); min-width:0; }
.axo-studio-step-number { display:inline-flex; width:24px; height:24px; align-items:center; justify-content:center; border-radius:8px; background:rgba(43,112,227,.22); color:#8EC4FF; border:1px solid #315D94; font-size:.72rem; font-weight:800; margin-bottom:8px; }
.axo-studio-step-title { color:#EAF2FF; font-size:.82rem; font-weight:720; margin-bottom:4px; }
.axo-studio-step-copy { color:#8FA5C4; font-size:.75rem; line-height:1.45; }
.axo-example-caption { color:#8FA5C4; font-size:.78rem; margin:3px 0 7px; }
@media (max-width: 760px) { .axo-studio-steps { grid-template-columns:1fr; } .axo-overview-meta span { border-right:0; } }

/* Conversational analytics: dark cards, calm borders, blue focus/send states. */
[data-testid="stChatMessage"] { border:1px solid #203553; border-radius:16px; padding:12px 15px; margin:9px 0; background:rgba(13,24,42,.70); }
[data-testid="stChatMessageContent"] { color:#D9E6F8; line-height:1.68; }
[data-testid="stChatInput"] { border:1px solid #2B538B !important; border-radius:16px !important; background:#0B1424 !important; box-shadow:0 0 0 1px rgba(50,115,230,.08); }
[data-testid="stChatInput"]:focus-within { border-color:#4388FF !important; box-shadow:0 0 0 3px rgba(67,136,255,.13) !important; }
[data-testid="stChatInput"] textarea { color:#F1F6FF !important; }
[data-testid="stChatInput"] button { background:linear-gradient(120deg,#2563EB,#2888E8) !important; border:1px solid #4388FF !important; color:#FFFFFF !important; border-radius:10px !important; }
[data-testid="stChatInput"] button:hover { background:linear-gradient(120deg,#3478FA,#35A0F2) !important; box-shadow:0 0 20px rgba(52,120,250,.24); }

</style>
""",
    unsafe_allow_html=True,
)

if "active_workspace" not in st.session_state:
    st.session_state.active_workspace = "Overview"
# Migrate old session navigation to the customer-facing workspace. Engineering
# pages and the former standalone AI Insights page are intentionally not exposed.
CUSTOMER_WORKSPACES = {"Overview", "Ask your data", "Dashboard Studio"}
if st.session_state.active_workspace not in CUSTOMER_WORKSPACES:
    st.session_state.active_workspace = "Overview"
if "runs" not in st.session_state:
    st.session_state.runs = {}
if "active_analysis_task" not in st.session_state:
    st.session_state.active_analysis_task = None

if st.session_state.get("active_analysis_task"):
    _render_active_analysis_task()
    st.stop()

uploaded_files = None
analyze_clicked = False

with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:10px;padding:4px 2px 9px;">
          <div class="axo-brand-mark">◈</div>
          <div>
            <div style="font-size:1.15rem;font-weight:800;letter-spacing:-.04em;color:#F1F6FF;">AnalytixOS</div>
            <div style="font-size:.66rem;letter-spacing:.12em;color:#7794BC;">AI ANALYTICS OS</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Data → intelligence → decisions")
    st.divider()
    if st.session_state.runs:
        # Only expose workspace navigation after the selected project's full
        # workflow and governance publication decision have passed.
        active_key = st.session_state.get("active_run_id")
        if active_key not in st.session_state.runs:
            active_key = list(st.session_state.runs.keys())[-1]
        active_record = st.session_state.runs.get(active_key, {})
        active_state = active_record.get("state")
        active_runtime = active_record.get("runtime")
        try:
            sidebar_status = derive_run_status(active_state, active_runtime.get_status(active_state) or {})
            sidebar_published = bool(sidebar_status.publication_ready)
        except Exception:
            sidebar_published = False
        if sidebar_published:
            st.markdown("<div style='font-size:.68rem;font-weight:750;letter-spacing:.12em;color:#6984AA;margin:4px 0 7px;'>WORKSPACE</div>", unsafe_allow_html=True)
            for page in ["Overview", "Ask your data", "Dashboard Studio"]:
                st.button(
                    page,
                    key=f"navigate_{page.lower().replace(' ', '_').replace('&', 'and')}",
                    type="primary" if st.session_state.active_workspace == page else "secondary",
                    width="stretch",
                    on_click=_navigate_workspace,
                    args=(page,),
                )
        else:
            st.info("Your workspace will open after the full analysis and governance checks finish.")
            st.session_state.active_workspace = "Overview"
        st.divider()
        st.markdown("<div style='font-size:.68rem;font-weight:750;letter-spacing:.12em;color:#6984AA;margin:4px 0 7px;'>NEW ANALYSIS</div>", unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Add source files", type=["csv", "xlsx"], accept_multiple_files=True,
            help="Upload one or more source files. Relationships are used only when supported by evidence.",
            key="sidebar_uploaded_files",
        )
        analyze_clicked = st.button("＋  Analyse new data", type="primary", width="stretch", disabled=not uploaded_files, key="sidebar_analyze_button")
        active_workspace = st.session_state.active_workspace
    else:
        st.markdown(
            """
            <div style="border:1px solid #1E3455;background:rgba(16,31,53,.55);border-radius:13px;padding:13px 12px;margin-top:3px;">
              <div style="font-size:.86rem;font-weight:700;color:#DCE9FB;margin-bottom:5px;">Your workspace starts here</div>
              <div style="font-size:.78rem;color:#8199B9;line-height:1.55;">Upload a dataset to discover its structure, metrics and insights.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='font-size:.72rem;color:#5F789B;line-height:1.65;margin-top:15px;'>POWERED BY<br><span style='color:#9BB8E0;'>AI-driven business analytics</span></div>", unsafe_allow_html=True)
        active_workspace = st.session_state.active_workspace

# ==========================================================
# RUN STATE HELPER
# ==========================================================

def update_run_state(
    project_name: str,
    new_state,
) -> None:
    """
    Update the Streamlit run record using the workflow's
    project_name.

    st.session_state.runs is keyed by project/project name.
    """

    for filename, record in st.session_state.runs.items():

        current_state = record.get("state")

        if (
            current_state is not None
            and current_state.project_name == project_name
        ):

            record["state"] = new_state

            return

    raise KeyError(
        f"No Streamlit run found for workflow "
        f"'{project_name}'"
    )


# ==========================================================
# DASHBOARD HELPERS
# ==========================================================

def _format_display_label(
    value: str,
) -> str:
    return (
        str(value)
        .replace("_", " ")
        .replace(".", " ")
        .title()
    )


def _chart_display_title(value: str) -> str:
    """Show a readable chart title without leaking its physical object suffix."""
    title = str(value or "").strip().split(" · ", 1)[0]
    return humanize_identifier(title) if title else "Analysis"


def _chart_measure_display_label(state, plan_item, result) -> str:
    """Use the governed KPI name and explicit schema units where available."""
    if plan_item is None:
        return humanize_identifier(getattr(result, "title", "Value"))
    table = str(getattr(plan_item, "table", "") or "").casefold()
    column_name = getattr(plan_item, "y_column", None) or getattr(plan_item, "x_column", None)
    metadata = None
    mart_plan = getattr(state, "mart_plan", None)
    for obj in (getattr(mart_plan, "objects", []) or []):
        object_names = {
            str(getattr(obj, name, "") or "").casefold()
            for name in ("name", "physical_name", "source_table")
        }
        if table and table not in object_names:
            continue
        metadata = next((
            column for column in (getattr(obj, "columns", []) or [])
            if str(getattr(column, "name", "")).casefold() == str(column_name or "").casefold()
        ), None)
        if metadata is not None:
            break
    metric_name = getattr(plan_item, "kpi_name", None)
    metric_metadata = None
    catalog = getattr(state, "kpi_catalog", None)
    if metric_name:
        metric_metadata = next((
            kpi for kpi in (getattr(catalog, "kpis", []) or [])
            if str(getattr(kpi, "name", "")).casefold() == str(metric_name).casefold()
        ), None)
    # Prefer explicit KPI unit metadata; fall back to column metadata. Never
    # infer or inject a currency symbol from a dataset name or locale.
    if metric_metadata is not None and getattr(metric_metadata, "unit", None):
        metadata = metric_metadata
    return measure_display_label(
        metric_name=metric_name,
        column_name=column_name,
        aggregation=getattr(plan_item, "aggregation", None),
        metadata=metadata,
    )


def _kpi_display_label(state, kpi_name: str) -> str:
    catalog = getattr(state, "kpi_catalog", None)
    definition = next((
        kpi for kpi in (getattr(catalog, "kpis", []) or [])
        if str(getattr(kpi, "name", "")).casefold() == str(kpi_name or "").casefold()
    ), None)
    return measure_display_label(metric_name=kpi_name, metadata=definition)


def _format_kpi_display_value(name: str, value):
    value = _normalize_streamlit_value(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    label = str(name).lower()
    if any(token in label for token in ("rate", "ratio", "share", "percentage", "percent", "coverage", "proportion")) and 0 <= float(value) <= 1:
        return f"{float(value):.1%}"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{float(value):,.2f}"


def _structured_kpi_rows(
    value,
) -> list[dict] | None:
    """
    Normalize grouped KPI output into dashboard-friendly rows.

    Example input:
        [
            {
                "Product.PRODUCT_NAME": "Laptop",
                "COUNT": 25,
            }
        ]

    Example output:
        [
            {
                "Dimension": "Product Name",
                "Value": "Laptop",
                "Measure": "Count",
                "Measure Value": 25,
            }
        ]
    """

    if not isinstance(
        value,
        list,
    ) or not value:

        return None

    if not all(
        isinstance(item, dict) and item
        for item in value
    ):

        return None

    rows = []

    for item in value:

        keys = list(
            item.keys()
        )

        if len(keys) < 2:

            return None

        dimension_key = next(
            (
                key
                for key in keys
                if "." in str(key)
            ),
            keys[0],
        )

        measure_key = next(
            (
                key
                for key in keys
                if key != dimension_key
            ),
            None,
        )

        if measure_key is None:

            return None

        rows.append(
            {
                "Dimension": _format_display_label(
                    str(
                        dimension_key
                    ).split(".")[-1]
                ),
                "Value": item[
                    dimension_key
                ],
                "Measure": _format_display_label(
                    measure_key
                ),
                "Measure Value": item[
                    measure_key
                ],
            }
        )

    return rows


def _normalize_streamlit_value(
    value,
):

    if isinstance(
        value,
        (dict, list),
    ):

        return json.dumps(
            value,
            default=str,
        )

    if isinstance(
        value,
        Decimal,
    ):

        return float(
            value
        )

    if value is not None and not isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
        ),
    ):

        return str(
            value
        )

    return value


def _streamlit_safe_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Return an Arrow-compatible display frame without changing source data.

    Streamlit/PyArrow rejects object columns that mix incompatible Python
    types (for example strings and integers, or scalars and lists). Display
    frames are presentation artifacts, so heterogeneous columns are rendered
    as strings while homogeneous numeric/datetime columns remain typed.
    """
    if frame is None or frame.empty:
        return frame

    safe = frame.copy()
    for column in safe.columns:
        values = [value for value in safe[column].tolist() if value is not None]
        if not values:
            continue
        type_names = {type(value) for value in values}
        if len(type_names) <= 1:
            continue
        safe[column] = safe[column].map(
            lambda value: json.dumps(value, default=str)
            if isinstance(value, (dict, list, tuple, set))
            else str(value)
            if value is not None
            else None
        )
    return safe


def _safe_st_dataframe(frame, *args, **kwargs):
    """Render a DataFrame after normalizing mixed object columns for Arrow."""
    if isinstance(frame, pd.DataFrame):
        frame = _streamlit_safe_dataframe(frame)
    return st.dataframe(frame, *args, **kwargs)


def _dashboard_studio_state_key(project_name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(project_name)).strip("_") or "project"
    return f"dashboard_studio_{safe}"


def _set_dashboard_studio_prompt(prompt_key: str, value: str) -> None:
    """Fill the Studio question box from a schema-grounded example button."""
    st.session_state[prompt_key] = value


def _dashboard_numeric_columns(frame: pd.DataFrame) -> list[str]:
    """Find numeric result columns, including Snowflake Decimal objects."""
    columns = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_bool_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series):
            columns.append(column)
            continue
        values = series.dropna().tolist()
        if values and all(isinstance(value, Number) and not isinstance(value, bool) for value in values):
            columns.append(column)
    return columns


def _selected_plotly_points(event):
    """Return selected Plotly point dictionaries across supported Streamlit versions."""
    selection = getattr(event, "selection", None)
    points = getattr(selection, "points", None) if selection is not None else None
    if points is None and isinstance(event, dict):
        selection = event.get("selection", {})
        points = selection.get("points", []) if isinstance(selection, dict) else []
    return points or []


def _render_dashboard_studio(state, runtime=None):
    """Interactive BI workspace with governed NL query generation and saved versions."""
    st.markdown(
        """
        <div class="axo-overview-header">
          <div class="axo-breadcrumb">WORKSPACE <span>›</span> DASHBOARD STUDIO</div>
          <div class="axo-overview-title">Build your dashboard</div>
          <div class="axo-overview-subtitle">Turn a business question into a chart or metric. No SQL or charting experience required.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    project_name = str(state.project_name)
    key = _dashboard_studio_state_key(project_name)
    if key not in st.session_state:
        st.session_state[key] = {"components": [], "pending": None, "last_error": None}
    studio = st.session_state[key]
    store = DashboardStore()
    prompt_key = f"dashboard_nl_prompt_{key}"

    st.markdown(
        """
        <div class="axo-studio-hero">
          <div class="axo-studio-hero-title">Start with the question you want answered</div>
          <div class="axo-studio-hero-copy">AnalytixOS finds relevant fields, runs the question through your governed data model, and creates a preview. Review the numbers and chart before adding it to your dashboard.</div>
        </div>
        <div class="axo-studio-steps">
          <div class="axo-studio-step"><div class="axo-studio-step-number">1</div><div class="axo-studio-step-title">Ask</div><div class="axo-studio-step-copy">Describe a trend, comparison, breakdown, or outlier in everyday language.</div></div>
          <div class="axo-studio-step"><div class="axo-studio-step-number">2</div><div class="axo-studio-step-title">Review</div><div class="axo-studio-step-copy">Check the returned values, choose the chart style, and adjust the fields if needed.</div></div>
          <div class="axo-studio-step"><div class="axo-studio-step-number">3</div><div class="axo-studio-step-title">Add and save</div><div class="axo-studio-step-copy">Add the preview to your canvas, arrange the layout, then save or export it.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    evaluation = getattr(state, "evaluation_report", None)

    if evaluation is not None and getattr(evaluation.evaluation_status, "value", evaluation.evaluation_status) == "failed":
        st.info("Preview mode: a few checks need attention before this dashboard can be shared. You can still explore the available results.")
    elif str(getattr(getattr(state, "workflow_status", None), "value", getattr(state, "workflow_status", ""))).lower() != "completed":
        st.info("Preview mode: some analysis results are still being prepared. You can build with the results already available.")

    # Example questions are inferred from the uploaded schema, so users see
    # realistic prompts for their own data instead of hard-coded demo metrics.
    try:
        examples = suggest_schema_questions(state) or []
    except Exception:
        examples = []
    if examples:
        st.markdown('<div class="axo-example-caption">Suggested questions for your data · select one to start</div>', unsafe_allow_html=True)
        example_columns = st.columns(min(3, len(examples)))
        for index, example in enumerate(examples):
            with example_columns[index % len(example_columns)]:
                st.button(
                    example,
                    key=f"dashboard_studio_example_{key}_{index}",
                    width="stretch",
                    help="Fill the question box with this suggestion. You can edit it before running.",
                    on_click=_set_dashboard_studio_prompt,
                    args=(prompt_key, example),
                )

    with st.form(f"dashboard_nl_form_{key}", clear_on_submit=True):
        prompt = st.text_input(
            "What would you like to understand?",
            placeholder="Ask a question about a metric, category, trend, or group…",
            key=prompt_key,
            help="Be specific about the measure and how you want to compare it. You can adjust the chart fields after the result appears.",
        )
        run_query = st.form_submit_button("Create preview", type="primary", disabled=runtime is None or state.semantic_model is None)

    if run_query:
        try:
            if not prompt.strip():
                raise ValueError("Enter a question or dashboard component request first.")
            with st.spinner("Finding the right fields and preparing your preview…"):
                service = NaturalLanguageQueryService(runtime.connection)
                answer = service.answer(
                    question=prompt,
                    state=state,
                    database=runtime.config.snowflake.database,
                    schema=(state.mart_plan.schema_name if state.mart_plan else os.getenv("SNOWFLAKE_CURATED_SCHEMA", "CURATED")),
                    conversation=[],
                )
            rows = answer.get("rows", [])
            if not rows:
                studio["last_error"] = None
                studio["pending"] = {
                    "title": natural_chart_title(prompt), "question": prompt.strip(), "rows": [],
                    "columns": answer.get("columns", []), "sql": answer.get("sql"),
                    "query_id": answer.get("query_id"), "answer": answer.get("answer", "No matching rows."),
                    "sql_attempts": answer.get("sql_attempts", []), "result_status": "zero_rows",
                    "query_shape": answer.get("query_shape", {"is_aggregated": None, "classification": "unknown", "confidence": "low"}),
                    "last_refreshed_at": datetime.now(timezone.utc).isoformat(),
                    "chart_type": "Table", "x_column": None, "y_column": None,
                }
                st.warning(
                    "No matching records were found for that question. Try a broader time period, remove a condition, or choose one of the suggested questions."
                )
            else:
                frame = pd.DataFrame(rows)
                date_columns = [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c]) or any(t in str(c).lower() for t in ("date", "time", "timestamp"))]
                numeric_columns = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])]
                x_column = date_columns[0] if date_columns else next((c for c in frame.columns if c not in numeric_columns), frame.columns[0])
                y_column = next((c for c in numeric_columns if c != x_column), None)
                studio["pending"] = {
                    "title": natural_chart_title(prompt), "question": prompt.strip(), "rows": rows,
                    "columns": list(answer.get("columns", frame.columns)), "sql": answer.get("sql"),
                    "query_id": answer.get("query_id"), "answer": answer.get("answer", ""),
                    "sql_attempts": answer.get("sql_attempts", []), "chart_type": "Auto", "result_status": "success",
                    "query_shape": answer.get("query_shape", {"is_aggregated": None, "classification": "unknown", "confidence": "low"}),
                    "last_refreshed_at": datetime.now(timezone.utc).isoformat(),
                    "x_column": x_column, "y_column": y_column,
                }
                studio["last_error"] = None
        except Exception as exc:
            attempts = getattr(exc, "sql_attempts", [])
            studio["last_error"] = {"message": str(exc), "sql_attempts": attempts}

    if studio.get("last_error"):
        # Keep detailed SQL/error attempts for maintainers in session state/logs;
        # the customer-facing dashboard shows a recoverable, plain-language note.
        st.error("That dashboard request couldn't be completed. Try simplifying the question or choosing different fields.")

    pending = studio.get("pending")
    if pending:
        with st.container(border=True):
            st.markdown('<div class="axo-section-title">Preview your result</div>', unsafe_allow_html=True)
            st.caption("Review the returned values first. The chart below uses these results; changing its style does not change the underlying query.")
            answer_text = normalize_markdown_response(pending.get("answer", ""))
            if answer_text:
                st.markdown(answer_text)
            pending_frame = pd.DataFrame(pending.get("rows", []))
            if not pending_frame.empty:
                _safe_st_dataframe(pending_frame, width="stretch", hide_index=True)
                cols = list(pending_frame.columns)
                numeric = _dashboard_numeric_columns(pending_frame)
                datetime_cols = [c for c in cols if pd.api.types.is_datetime64_any_dtype(pending_frame[c]) or any(t in str(c).lower() for t in ("date", "time", "timestamp"))]
                chosen_x = st.selectbox("Category or time field", cols, index=cols.index(pending.get("x_column")) if pending.get("x_column") in cols else 0, key=f"pending_x_{key}", help="Choose what each bar, point, or slice represents. Dates are usually best for trends.")
                y_options = ["(table only)"] + [c for c in numeric if c != chosen_x]
                chosen_y_default = pending.get("y_column") if pending.get("y_column") in y_options else (y_options[1] if len(y_options) > 1 else y_options[0])
                chosen_y = st.selectbox("Value to measure", y_options, index=y_options.index(chosen_y_default), key=f"pending_y_{key}", help="Choose a numeric field to compare or summarize. Select table only to keep the result as a table.")
                chart_options = ["Auto", "KPI", "Bar", "Line", "Area", "Scatter", "Pie", "Histogram", "Box", "Table"]
                chosen_type = st.selectbox("Chart style", chart_options, index=chart_options.index(pending.get("chart_type", "Auto")) if pending.get("chart_type", "Auto") in chart_options else 0, key=f"pending_type_{key}", help="Auto recommends a simple chart based on the returned data. Line is best for time trends; bars work well for category comparisons.")
                pending_title = st.text_input(
                    "Chart title", value=str(pending.get("title") or pending.get("question") or "Analysis results"),
                    key=f"pending_title_{key}", help="The title should describe the selected measure and not promise a different metric.",
                )
                pending["title"] = pending_title.strip() or "Analysis results"
                semantic_assessment = assess_chart_semantics(
                    title=pending["title"],
                    question=(pending.get("question") if pending["title"].strip().casefold() == str(pending.get("question") or "").strip().casefold() else None),
                    x_column=chosen_x, y_column=None if chosen_y == "(table only)" else chosen_y,
                    aggregation="none", chart_type=chosen_type,
                )
                if not semantic_assessment.valid:
                    st.warning(semantic_assessment.message or "The chart title and selected measure do not match.")
                if semantic_assessment.valid and chosen_y != "(table only)" and chosen_x in pending_frame.columns:
                    import plotly.express as px
                    try:
                        axis_frame = pending_frame.copy()
                        if chosen_x in datetime_cols:
                            axis_frame[chosen_x] = pd.to_datetime(axis_frame[chosen_x], errors="coerce")
                        auto_type = "KPI" if len(axis_frame) == 1 else ("Line" if chosen_x in datetime_cols else "Bar")
                        render_type = auto_type if chosen_type == "Auto" else chosen_type
                        fig = None
                        if render_type == "KPI":
                            scalar = axis_frame[chosen_y].dropna().iloc[0] if axis_frame[chosen_y].notna().any() else None
                            st.metric(pending["title"], _normalize_streamlit_value(scalar))
                        elif render_type == "Line": fig = px.line(axis_frame, x=chosen_x, y=chosen_y, title=pending["title"])
                        elif render_type == "Area": fig = px.area(axis_frame, x=chosen_x, y=chosen_y, title=pending["title"])
                        elif render_type == "Bar": fig = px.bar(axis_frame, x=chosen_x, y=chosen_y, title=pending["title"])
                        elif render_type == "Scatter": fig = px.scatter(axis_frame, x=chosen_x, y=chosen_y, title=pending["title"])
                        elif render_type == "Pie": fig = px.pie(axis_frame, names=chosen_x, values=chosen_y, title=pending["title"])
                        elif render_type == "Histogram": fig = px.histogram(axis_frame, x=chosen_y, title=pending["title"])
                        elif render_type == "Box": fig = px.box(axis_frame, x=chosen_x, y=chosen_y, title=pending["title"])
                        if fig is not None:
                            st.plotly_chart(fig, width="stretch", key=f"pending_plot_{key}")
                    except Exception:
                        st.warning("This chart preview couldn't be displayed with the selected fields.")
                pending["x_column"] = chosen_x
                pending["y_column"] = None if chosen_y == "(table only)" else chosen_y
                pending["chart_type"] = chosen_type
                with st.expander("How to get the best result", expanded=False):
                    st.markdown("- **Trend:** use a date or time field and a line chart.\n- **Comparison:** use a category field and a bar chart.\n- **Share of total:** use a small number of categories and a pie chart.\n- **Single headline number:** ask for one aggregate value and use a KPI card.")
                    st.caption("The preview visualizes the rows returned by the question. For large datasets, ask for the metric to be aggregated in the query rather than relying on the preview to calculate it.")
                add_col, discard_col = st.columns(2)
                if add_col.button("Add result to dashboard", key=f"add_pending_{key}", type="primary", disabled=pending_frame.empty or not semantic_assessment.valid):
                    component = dict(pending)
                    component["component_id"] = uuid.uuid4().hex
                    studio["components"].append(component)
                    studio["pending"] = None
                    st.rerun()
                if discard_col.button("Discard result", key=f"discard_pending_{key}"):
                    studio["pending"] = None
                    st.rerun()
                if pending_frame.empty:
                    st.caption("Empty query results cannot be added to the dashboard. Re-run with a corrected question or filters.")

    if studio["components"]:
        st.markdown('<div class="axo-section-title">Your dashboard canvas</div>', unsafe_allow_html=True)
        st.markdown('<div class="axo-section-copy">Arrange components, apply shared filters, and refresh them when you want the latest data.</div>', unsafe_allow_html=True)
        layout_options = {"One column": 1, "Two columns": 2, "Three columns": 3}
        saved_layout = int(studio.get("layout_columns", 2))
        selected_layout = st.selectbox(
            "Canvas layout", options=list(layout_options),
            index=min(range(len(layout_options)), key=lambda i: abs(list(layout_options.values())[i] - saved_layout)),
            key=f"canvas_layout_{key}",
        )
        studio["layout_columns"] = layout_options[selected_layout]
        canvas_columns = st.columns(studio["layout_columns"])
        if st.button("Refresh dashboard data", key=f"refresh_dashboard_{key}", disabled=runtime is None, help="Re-run each component question against the connected data source."):
            service = NaturalLanguageQueryService(runtime.connection)
            with st.spinner("Refreshing saved component queries…"):
                for component in studio["components"]:
                    try:
                        refreshed = service.answer(
                            question=component.get("question", component.get("title", "")),
                            state=state,
                            database=runtime.config.snowflake.database,
                            schema=(state.mart_plan.schema_name if state.mart_plan else os.getenv("SNOWFLAKE_CURATED_SCHEMA", "CURATED")),
                            conversation=[],
                            use_cache=False,
                        )
                        component.update({"rows": refreshed.get("rows", []), "columns": refreshed.get("columns", []), "sql": refreshed.get("sql"), "query_id": refreshed.get("query_id"), "answer": refreshed.get("answer", ""), "query_shape": refreshed.get("query_shape", component.get("query_shape", {"is_aggregated": None, "classification": "unknown", "confidence": "low"})), "last_refreshed_at": datetime.now(timezone.utc).isoformat(), "last_refresh_error": None})
                    except Exception as exc:
                        component["last_refresh_error"] = str(exc)
            refresh_failures = sum(1 for component in studio["components"] if component.get("last_refresh_error"))
            if refresh_failures:
                st.warning("Some components couldn't refresh. Their last successful results have been kept.")
            else:
                st.success("Dashboard data refreshed.")
            st.rerun()

        # Shared dimension values become dashboard-wide filters when multiple
        # query results expose the same field. This is data-driven: no field
        # names or business domains are assumed.
        component_frames = [pd.DataFrame(component.get("rows", [])) for component in studio["components"]]
        common_columns = set(component_frames[0].columns) if component_frames and not component_frames[0].empty else set()
        for candidate_frame in component_frames[1:]:
            if not candidate_frame.empty:
                common_columns &= set(candidate_frame.columns)
        shared_columns = sorted(common_columns)
        if shared_columns:
            global_col_options = ["(none)"] + shared_columns
            old_global = (studio.get("global_filter") or {}).get("column")
            global_col = st.selectbox("Dashboard-wide filter", global_col_options, index=global_col_options.index(old_global) if old_global in global_col_options else 0, key=f"global_filter_col_{key}")
            if global_col != "(none)":
                all_values = sorted({str(value) for candidate_frame in component_frames if global_col in candidate_frame.columns for value in candidate_frame[global_col].dropna().unique()}, key=str.casefold)
                global_values = st.multiselect("Apply filter to every matching component", all_values[:500], key=f"global_filter_values_{key}")
                studio["global_filter"] = {"column": global_col, "values": global_values}
            else:
                studio["global_filter"] = {"column": None, "values": []}
        active_cross_filter = studio.get("cross_filter")
        if active_cross_filter:
            cross_col, cross_value = active_cross_filter.get("column"), active_cross_filter.get("value")
            st.info(f"Showing **{humanize_identifier(cross_col)} = {cross_value}** across charts where that field is available.")
            if st.button("Clear chart selection", key=f"clear_cross_filter_{key}"):
                studio["cross_filter"] = None
                st.rerun()

        remove_component = None
        for index, component in enumerate(studio["components"]):
            if not component.get("component_id"):
                component["component_id"] = uuid.uuid4().hex
            component_token = str(component["component_id"])
            is_wide = component.get("layout_width", "standard") == "wide" and len(canvas_columns) > 1
            component_slot = st.container() if is_wide else canvas_columns[index % len(canvas_columns)].container()
            with component_slot:
                with st.container(border=True):
                    title_col, width_col, up_col, down_col, action_col = st.columns([4.5, 1.2, 0.6, 0.6, 1])
                    component["title"] = title_col.text_input(
                        "Component title", value=str(component.get("title") or "Analysis"),
                        key=f"component_title_{key}_{component_token}", label_visibility="collapsed",
                    )
                    refreshed_at = component.get("last_refreshed_at")
                    title_col.caption(f"Last refreshed: {refreshed_at or 'Not recorded'}")
                    selected_width = width_col.selectbox(
                        "Width", ["Standard", "Wide"],
                        index=1 if component.get("layout_width") == "wide" else 0,
                        key=f"width_{key}_{component_token}", label_visibility="collapsed",
                    )
                    component["layout_width"] = selected_width.lower()
                    if up_col.button("↑", key=f"move_up_{key}_{component_token}", disabled=index == 0, help="Move component up"):
                        studio["components"][index - 1], studio["components"][index] = studio["components"][index], studio["components"][index - 1]
                        st.rerun()
                    if down_col.button("↓", key=f"move_down_{key}_{component_token}", disabled=index >= len(studio["components"]) - 1, help="Move component down"):
                        studio["components"][index + 1], studio["components"][index] = studio["components"][index], studio["components"][index + 1]
                        st.rerun()
                    if action_col.button("Remove", key=f"remove_component_{key}_{component_token}"):
                        remove_component = index
                    if component.get("last_refresh_error"):
                        st.warning("This component couldn't refresh. Its last successful result is still available.")
                    st.write(component.get("answer", ""))
                    frame = pd.DataFrame(component.get("rows", []))
                    if not frame.empty:
                        # Apply dimension selected on another chart and shared
                        # dashboard filters to every component exposing the field.
                        cross_filter = studio.get("cross_filter") or {}
                        if cross_filter.get("column") in frame.columns and cross_filter.get("value") is not None:
                            frame = frame[frame[cross_filter["column"]].astype(str) == str(cross_filter["value"])]
                        global_filter = studio.get("global_filter") or {}
                        if global_filter.get("column") in frame.columns and global_filter.get("values"):
                            frame = frame[frame[global_filter["column"]].astype(str).isin([str(v) for v in global_filter["values"]])]
                        columns = list(pd.DataFrame(component.get("rows", [])).columns)
                        if frame.empty:
                            st.info("The current dashboard filters exclude all rows from this component.")
                            continue
                        with st.expander("Customize this chart", expanded=False):
                            st.caption("Change how the returned data is displayed. To change the underlying metric or population, edit the question and refresh the component.")
                            numeric = _dashboard_numeric_columns(frame)
                            date_cols = [c for c in columns if pd.api.types.is_datetime64_any_dtype(frame[c]) or any(t in str(c).lower() for t in ("date", "time", "timestamp"))]
                            ax1, ax2, ax3, ax4 = st.columns([2, 2, 2, 2])
                            default_x = component.get("x_column") if component.get("x_column") in columns else (date_cols[0] if date_cols else columns[0])
                            xcol = ax1.selectbox("Dimension", columns, index=columns.index(default_x), key=f"x_{key}_{component_token}")
                            yopts = ["(table only)"] + [c for c in numeric if c != xcol]
                            default_y = component.get("y_column") if component.get("y_column") in yopts else (yopts[1] if len(yopts) > 1 else yopts[0])
                            ycol = ax2.selectbox("Measure", yopts, index=yopts.index(default_y), key=f"y_{key}_{component_token}")
                            chart_opts = ["Auto", "KPI", "Bar", "Line", "Area", "Scatter", "Pie", "Histogram", "Box", "Table"]
                            current_type = component.get("chart_type", "Auto")
                            typecol = ax3.selectbox("Chart type", chart_opts, index=chart_opts.index(current_type) if current_type in chart_opts else 0, key=f"chart_{key}_{component_token}")
                            query_shape = component.get("query_shape") if isinstance(component.get("query_shape"), dict) else {}
                            source_is_aggregated = query_shape.get("is_aggregated") is True
                            source_shape_verified = query_shape.get("is_aggregated") is False
                            if source_shape_verified:
                                aggregation_options = ["None", "Sum", "Average", "Count", "Distinct count", "Minimum", "Maximum"]
                                aggregation_help = "Apply a presentation-level aggregation to returned row-level data. Large/limited results may be a sample."
                            else:
                                aggregation_options = ["None"]
                                aggregation_help = (
                                    "This query already contains an aggregation or GROUP BY. Keep None to avoid re-aggregating grouped values. Change the question and recreate the preview for a different metric."
                                    if source_is_aggregated else
                                    "The query shape could not be confidently classified. Local aggregation is disabled to avoid double-counting; recreate the query with an explicit aggregate if needed."
                                )
                                st.caption(aggregation_help)
                            current_aggregation = component.get("aggregation", "None")
                            if current_aggregation not in aggregation_options:
                                current_aggregation = "None"
                                component["aggregation"] = "None"
                            aggregation = ax4.selectbox(
                                "Aggregation", aggregation_options,
                                index=aggregation_options.index(current_aggregation),
                                key=f"aggregation_{key}_{component_token}",
                                help=aggregation_help,
                            )
                            component.update({"x_column": xcol, "y_column": None if ycol == "(table only)" else ycol, "chart_type": typecol, "aggregation": aggregation})
                            chart_semantics = assess_chart_semantics(
                                title=str(component.get("title") or "Analysis results"),
                                question=(component.get("question") if str(component.get("title") or "").strip().casefold() == str(component.get("question") or "").strip().casefold() else None),
                                x_column=xcol, y_column=None if ycol == "(table only)" else ycol,
                                aggregation=aggregation, chart_type=typecol,
                            )
                            if not chart_semantics.valid:
                                st.warning(chart_semantics.message or "The chart title and selected measure do not match. Update the title or choose a compatible measure; the returned data table remains available.")
                            chart_height = st.slider("Chart height", min_value=240, max_value=800, value=int(component.get("chart_height", 380)), step=40, key=f"height_{key}_{component_token}")
                            component["chart_height"] = chart_height
    
                            # Per-component filters preserve the governed SQL result; they
                            # are presentation-level filters, not a replacement for a query
                            # predicate when the full population exceeds the result limit.
                            filter_col = st.selectbox("Filter field", ["(none)"] + columns, key=f"filter_col_{key}_{component_token}")
                            filter_values = []
                            numeric_range = None
                            date_range = None
                            if filter_col != "(none)":
                                filter_series = frame[filter_col]
                                if pd.api.types.is_numeric_dtype(filter_series) and filter_series.notna().any():
                                    min_value = float(pd.to_numeric(filter_series, errors="coerce").min())
                                    max_value = float(pd.to_numeric(filter_series, errors="coerce").max())
                                    if min_value < max_value:
                                        numeric_range = st.slider(
                                            "Numeric range", min_value=min_value, max_value=max_value,
                                            value=(min_value, max_value), key=f"filter_range_{key}_{component_token}",
                                        )
                                elif pd.api.types.is_datetime64_any_dtype(filter_series) or any(token in str(filter_col).lower() for token in ("date", "time", "timestamp")):
                                    parsed_dates = pd.to_datetime(filter_series, errors="coerce", utc=True).dropna()
                                    if not parsed_dates.empty:
                                        min_date, max_date = parsed_dates.min().date(), parsed_dates.max().date()
                                        selected_dates = st.date_input(
                                            "Date range", value=(min_date, max_date), key=f"filter_date_{key}_{component_token}",
                                        )
                                        if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
                                            date_range = selected_dates
                                else:
                                    values = sorted([str(v) for v in filter_series.dropna().unique()], key=str.casefold)
                                    filter_values = st.multiselect("Keep values", values[:300], key=f"filter_values_{key}_{component_token}")
                            text_filter = st.text_input("Search rows", key=f"text_filter_{key}_{component_token}", placeholder="Optional text filter")
                            filtered = frame.copy()
                            if filter_col != "(none)" and numeric_range is not None:
                                numeric_values = pd.to_numeric(filtered[filter_col], errors="coerce")
                                filtered = filtered[numeric_values.between(numeric_range[0], numeric_range[1])]
                            elif filter_col != "(none)" and date_range is not None:
                                parsed = pd.to_datetime(filtered[filter_col], errors="coerce", utc=True)
                                filtered = filtered[(parsed.dt.date >= date_range[0]) & (parsed.dt.date <= date_range[1])]
                            elif filter_col != "(none)" and filter_values:
                                filtered = filtered[filtered[filter_col].astype(str).isin(filter_values)]
                            if text_filter.strip():
                                mask = filtered.astype(str).apply(lambda col: col.str.contains(text_filter, case=False, regex=False, na=False)).any(axis=1)
                                filtered = filtered[mask]

                        plot_frame = filtered.copy()
                        plot_ycol = ycol
                        if aggregation != "None" and ycol != "(table only)" and xcol in plot_frame.columns:
                            operation_map = {"Sum": "sum", "Average": "mean", "Distinct count": "nunique", "Minimum": "min", "Maximum": "max"}
                            if typecol == "KPI":
                                # KPI cards summarize the entire returned
                                # population; they must not display the first
                                # row of a grouped chart or series.
                                if aggregation == "Count":
                                    aggregate_value = int(len(plot_frame))
                                else:
                                    aggregate_value = pd.to_numeric(plot_frame[ycol], errors="coerce").agg(operation_map[aggregation])
                                plot_ycol = f"{aggregation} of {ycol}"
                                plot_frame = pd.DataFrame({xcol: [component.get("title", "Metric")], plot_ycol: [aggregate_value]})
                            elif aggregation == "Count":
                                plot_frame = plot_frame.groupby(xcol, dropna=False).size().reset_index(name="Count of rows")
                                plot_ycol = "Count of rows"
                            else:
                                operation = operation_map[aggregation]
                                measure_column = "__dashboard_measure_value__"
                                while measure_column in plot_frame.columns:
                                    measure_column = "_" + measure_column
                                measure_values = pd.to_numeric(plot_frame[ycol], errors="coerce")
                                working_frame = plot_frame.assign(**{measure_column: measure_values})
                                plot_frame = working_frame.groupby(xcol, dropna=False)[measure_column].agg(operation).reset_index(name=f"{aggregation} of {ycol}")
                                plot_ycol = f"{aggregation} of {ycol}"
                            if len(frame) >= NaturalLanguageQueryService.MAX_ROWS:
                                st.warning("This result is very large. For accurate totals over the full dataset, ask for the metric to be aggregated before the data is returned.")
                        if chart_semantics.valid and ycol != "(table only)" and xcol in plot_frame.columns and plot_ycol in plot_frame.columns:
                            plot_frame[plot_ycol] = pd.to_numeric(plot_frame[plot_ycol], errors="coerce")
                            import plotly.express as px
                            try:
                                if typecol == "Auto":
                                    if len(plot_frame) == 1:
                                        render_type = "KPI"
                                    elif xcol in date_cols:
                                        render_type = "Line"
                                    else:
                                        render_type = "Bar"
                                else:
                                    render_type = typecol
                                if render_type == "KPI":
                                    if aggregation == "None" and len(plot_frame) > 1:
                                        st.warning("Choose an aggregation for this KPI card, or ask for a single summary value.")
                                    else:
                                        scalar = plot_frame[plot_ycol].dropna().iloc[0] if plot_frame[plot_ycol].notna().any() else None
                                        st.metric(component.get("title", ycol), _normalize_streamlit_value(scalar))
                                    fig = None
                                elif render_type == "Line": fig = px.line(plot_frame, x=xcol, y=plot_ycol, title=component.get("title"))
                                elif render_type == "Area": fig = px.area(plot_frame, x=xcol, y=plot_ycol, title=component.get("title"))
                                elif render_type == "Bar": fig = px.bar(plot_frame, x=xcol, y=plot_ycol, title=component.get("title"))
                                elif render_type == "Scatter": fig = px.scatter(plot_frame, x=xcol, y=plot_ycol, title=component.get("title"))
                                elif render_type == "Pie": fig = px.pie(plot_frame, names=xcol, values=plot_ycol, title=component.get("title"))
                                elif render_type == "Histogram": fig = px.histogram(plot_frame, x=plot_ycol, title=component.get("title"))
                                elif render_type == "Box": fig = px.box(plot_frame, x=xcol, y=plot_ycol, title=component.get("title"))
                                else: fig = None
                                if fig is not None:
                                    fig.update_layout(height=chart_height)
                                    try:
                                        chart_event = st.plotly_chart(
                                            fig, width="stretch", key=f"component_plot_{key}_{component_token}",
                                            on_select="rerun", selection_mode="points",
                                        )
                                        points = _selected_plotly_points(chart_event)
                                        if points and isinstance(points[0], dict) and points[0].get("x") is not None:
                                            selected_filter = {"column": xcol, "value": str(points[0]["x"])}
                                            if studio.get("cross_filter") != selected_filter:
                                                studio["cross_filter"] = selected_filter
                                                st.rerun()
                                    except TypeError:
                                        st.plotly_chart(fig, width="stretch", key=f"component_plot_fallback_{key}_{component_token}")
                            except Exception as exc:
                                st.warning("This chart style could not be displayed with the selected fields. Try Auto or choose a different chart style.")
                        _safe_st_dataframe(filtered, width="stretch", hide_index=True)
                        with st.expander("Result details"):
                            st.markdown("**Question**")
                            st.write(component.get("question") or component.get("title") or "Saved analysis")
                            st.caption(f"{len(frame):,} rows · {len(frame.columns):,} fields returned")
                            refreshed = component.get("last_refreshed_at")
                            if refreshed:
                                st.caption(f"Last refreshed: {str(refreshed).replace('T', ' ').replace('+00:00', ' UTC')[:25]}")
        if remove_component is not None:
            studio["components"].pop(remove_component)
            st.rerun()

    saved = store.list_saved(project_name=project_name)
    if saved:
        st.markdown("### Saved dashboards")
        chosen_path = st.selectbox("Load a saved version", options=[item["path"] for item in saved], format_func=lambda path: next((item["name"] + " · " + item["saved_at"] for item in saved if item["path"] == path), path), key=f"saved_dashboard_choice_{key}")
        if st.button("Load selected version", key=f"load_dashboard_{key}"):
            payload = store.load(chosen_path)
            studio["components"] = payload.get("components", [])
            studio["global_filter"] = payload.get("global_filter")
            studio["cross_filter"] = payload.get("cross_filter")
            studio["layout_columns"] = int(payload.get("layout_columns", 2))
            st.rerun()

    with st.expander("Import a dashboard definition", expanded=False):
        uploaded_definition = st.file_uploader("Dashboard definition JSON", type=["json"], key=f"import_dashboard_{key}")
        if uploaded_definition is not None and st.button("Import definition", key=f"import_dashboard_submit_{key}"):
            try:
                imported = json.loads(uploaded_definition.getvalue().decode("utf-8"))
                imported_components = imported.get("components") if isinstance(imported, dict) else None
                if not isinstance(imported_components, list) or len(imported_components) > 100:
                    raise ValueError("Dashboard definition must contain between 0 and 100 components.")
                safe_components = []
                for item in imported_components:
                    if not isinstance(item, dict) or not str(item.get("question") or item.get("title") or "").strip():
                        raise ValueError("Each dashboard component must contain a question or title.")
                    safe_components.append({
                        "title": str(item.get("title") or item.get("question"))[:300],
                        "question": str(item.get("question") or item.get("title"))[:2000],
                        "sql": None,
                        "query_id": None,
                        "columns": [],
                        "rows": [],
                        "answer": "Imported definition; refresh through your governed connection to load current data.",
                        "chart_type": str(item.get("chart_type") or "Auto"),
                        "x_column": item.get("x_column"),
                        "y_column": item.get("y_column"),
                        "chart_height": int(item.get("chart_height", 380)),
                        "layout_width": "wide" if item.get("layout_width") == "wide" else "standard",
                        "component_id": uuid.uuid4().hex,
                    })
                studio["components"] = safe_components
                studio["global_filter"] = imported.get("global_filter")
                studio["cross_filter"] = imported.get("cross_filter")
                try:
                    imported_columns = int(imported.get("layout_columns", 2))
                except (TypeError, ValueError):
                    imported_columns = 2
                studio["layout_columns"] = min(3, max(1, imported_columns))
                st.success("Dashboard definition imported. Refresh its components to fetch data under this connection's permissions.")
                st.rerun()
            except Exception:
                st.error("We couldn't import that dashboard definition. Check that the file is a valid AnalytixOS dashboard JSON export.")

    config = {"version": 1, "components": studio["components"], "global_filter": studio.get("global_filter"), "cross_filter": studio.get("cross_filter"), "layout_columns": studio.get("layout_columns", 2), "evaluation_status": getattr(getattr(evaluation, "evaluation_status", None), "value", getattr(evaluation, "evaluation_status", None)), "workflow_run_id": getattr(state, "run_id", None)}
    # Shareable definitions intentionally omit result rows and narrative outputs;
    # recipients refresh through their own governed connection and permissions.
    definition_components = []
    for component in studio["components"]:
        definition_components.append({key_name: value for key_name, value in component.items() if key_name not in {"rows", "answer", "sql_attempts", "last_refresh_error", "sql", "query_id", "columns"}})
    export_definition = {**config, "components": definition_components, "project_name": project_name}
    export_json = json.dumps(export_definition, indent=2, default=str)
    save_col, export_col, csv_col = st.columns(3)
    if save_col.button("Save dashboard version", key=f"save_dashboard_{key}", disabled=not studio["components"]):
        path = store.save(project_name, config)
        st.success("Dashboard saved. You can load it again from Saved dashboards.")
    export_col.download_button("Export dashboard definition", data=export_json, file_name=f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', project_name)}_dashboard.json", mime="application/json", key=f"download_dashboard_{key}")
    export_frames = []
    for component in studio["components"]:
        frame = pd.DataFrame(component.get("rows", []))
        if not frame.empty:
            frame.insert(0, "_dashboard_component", component.get("title", "Analysis"))
            export_frames.append(frame)
    csv_data = pd.concat(export_frames, ignore_index=True, sort=False).to_csv(index=False) if export_frames else ""
    csv_col.download_button("Export component data CSV", data=csv_data, file_name=f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', project_name)}_dashboard_data.csv", mime="text/csv", disabled=not bool(csv_data), key=f"download_dashboard_csv_{key}")


def _column_quality_change_rows(quality_deltas):
    """Return observed per-column profile differences without inferring data edits."""
    changed_rows = []
    for table_name, comparison in (quality_deltas or {}).items():
        if not isinstance(comparison, dict):
            continue
        before = comparison.get("before") or {}
        after = comparison.get("after") or {}
        before_columns = before.get("columns") or {}
        after_columns = after.get("columns") or {}
        if not isinstance(before_columns, dict) or not isinstance(after_columns, dict):
            continue

        def key_token(value):
            return re.sub(r"[^a-z0-9]+", "", str(value).casefold())

        after_by_token = {}
        for after_name, after_stats in after_columns.items():
            after_by_token.setdefault(key_token(after_name), []).append((after_name, after_stats))
        matched_after = set()
        for before_name, before_stats in before_columns.items():
            choices = after_by_token.get(key_token(before_name), [])
            pair = next((item for item in choices if item[0] not in matched_after), None)
            if pair is None:
                changed_rows.append({
                    "Source": str(table_name), "Uploaded column": str(before_name),
                    "Prepared column": "—", "Profile changes": "No matching prepared column profile",
                    "Uploaded type": (before_stats or {}).get("data_type"), "Prepared type": None,
                    "Uploaded NULLs": (before_stats or {}).get("null_count"), "Prepared NULLs": None,
                    "NULL change": None, "Uploaded distinct values": (before_stats or {}).get("distinct_count"),
                    "Prepared distinct values": None,
                })
                continue
            after_name, after_stats = pair
            matched_after.add(after_name)
            before_stats = before_stats if isinstance(before_stats, dict) else {}
            after_stats = after_stats if isinstance(after_stats, dict) else {}
            changes = []
            if str(before_name) != str(after_name):
                changes.append("column name normalized")
            if before_stats.get("data_type") != after_stats.get("data_type"):
                changes.append("data type changed")
            if before_stats.get("null_count") != after_stats.get("null_count"):
                changes.append("missing-value count changed")
            if before_stats.get("distinct_count") != after_stats.get("distinct_count"):
                changes.append("distinct-value count changed")
            if changes:
                before_nulls = before_stats.get("null_count")
                after_nulls = after_stats.get("null_count")
                changed_rows.append({
                    "Source": str(table_name), "Uploaded column": str(before_name),
                    "Prepared column": str(after_name), "Profile changes": "; ".join(changes),
                    "Uploaded type": before_stats.get("data_type"), "Prepared type": after_stats.get("data_type"),
                    "Uploaded NULLs": before_nulls, "Prepared NULLs": after_nulls,
                    "NULL change": (int(after_nulls) - int(before_nulls)) if before_nulls is not None and after_nulls is not None else None,
                    "Uploaded distinct values": before_stats.get("distinct_count"),
                    "Prepared distinct values": after_stats.get("distinct_count"),
                })
        for after_name, after_stats in after_columns.items():
            if after_name not in matched_after:
                after_stats = after_stats if isinstance(after_stats, dict) else {}
                changed_rows.append({
                    "Source": str(table_name), "Uploaded column": "—", "Prepared column": str(after_name),
                    "Profile changes": "No matching uploaded column profile", "Uploaded type": None,
                    "Prepared type": after_stats.get("data_type"), "Uploaded NULLs": None,
                    "Prepared NULLs": after_stats.get("null_count"), "NULL change": None,
                    "Uploaded distinct values": None, "Prepared distinct values": after_stats.get("distinct_count"),
                })
    return changed_rows


def _render_source_preparation_comparison(state):
    """Show evidence-backed source quality before the AI-generated breakdown."""
    report = getattr(state, "data_preparation_report", None)
    deltas = getattr(report, "quality_deltas", {}) if report is not None else {}
    st.markdown("### Data quality before and after preparation")
    st.caption("These measurements compare each uploaded source with its prepared representation. Preparation does not automatically fill missing values or delete duplicates under the default safe policy.")
    rows = []
    for table_name, comparison in (deltas or {}).items():
        if not isinstance(comparison, dict):
            continue
        before = comparison.get("before") or {}
        after = comparison.get("after") or {}
        delta = comparison.get("delta") or {}
        def _completeness(summary):
            cells = int(summary.get("row_count", 0) or 0) * int(summary.get("column_count", 0) or 0)
            nulls = int(summary.get("null_cells", 0) or 0)
            return round(100.0 * (cells - nulls) / cells, 2) if cells > 0 else None
        rows.append({
            "Source": str(table_name),
            "Uploaded rows": int(before.get("row_count", 0) or 0),
            "Prepared rows": int(after.get("row_count", 0) or 0),
            "Row change": int(delta.get("rows", 0) or 0),
            "Uploaded columns": int(before.get("column_count", 0) or 0),
            "Prepared columns": int(after.get("column_count", 0) or 0),
            "Uploaded NULL cells": int(before.get("null_cells", 0) or 0),
            "Prepared NULL cells": int(after.get("null_cells", 0) or 0),
            "NULL change": int(delta.get("null_cells", 0) or 0),
            "Completeness before (%)": _completeness(before),
            "Completeness after (%)": _completeness(after),
            "Duplicate-row change": int(delta.get("exact_duplicate_rows", 0) or 0),
        })
    if rows:
        _safe_st_dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        unchanged = all(row["Row change"] == 0 and row["Uploaded columns"] == row["Prepared columns"] and row["NULL change"] == 0 and row["Duplicate-row change"] == 0 for row in rows)
        if unchanged:
            st.info("No aggregate row, column, missing-value, or exact-duplicate counts changed during preparation. Safe normalization can still change column names, types, or distinct-value counts without changing these totals. Missing values and duplicates are not filled or removed by default.")
        else:
            st.caption("Changes shown here are measured from the original and prepared frames. A change in completeness is not automatically an improvement; review the column-level actions below.")
        column_changes = _column_quality_change_rows(deltas)
        with st.expander("View column-level profile changes", expanded=False):
            if column_changes:
                _safe_st_dataframe(pd.DataFrame(column_changes), width="stretch", hide_index=True)
            else:
                st.info("No column-level name, type, missing-value count, or distinct-value count changes were detected in the recorded profiles. This is consistent with a safe, non-imputing preparation pass when the source already has those values.")
    else:
        raw_profile = getattr(state, "raw_source_profile", None)
        prepared_profile = getattr(state, "source_profile", None)
        if raw_profile is None or prepared_profile is None:
            st.info("The source/prepared comparison is not available for this run yet.")
        else:
            st.info("Detailed before-and-after aggregate evidence was not recorded for this run. The source profiles remain available, but no delta is inferred.")
    recommendations = list(getattr(report, "recommendations", []) or []) if report is not None else []
    applied = [item for item in recommendations if bool(getattr(item, "applied", False) if not isinstance(item, dict) else item.get("applied", False))]
    review = list(getattr(report, "review_required", []) or []) if report is not None else []
    st.caption(f"Preparation actions applied: {len(applied)} · Items requiring review: {len(review)}")
    if applied:
        applied_rows = []
        for item in applied:
            get = (lambda key, default=None: item.get(key, default)) if isinstance(item, dict) else (lambda key, default=None: getattr(item, key, default))
            action = get("action", "unknown")
            applied_rows.append({"Source": get("table", ""), "Column": get("column", ""), "Action": str(getattr(action, "value", action)).replace("_", " ").title(), "Values affected": get("affected_values"), "Rows affected": get("affected_rows"), "Reason": get("rationale", "")})
        with st.expander("View applied preparation actions", expanded=False):
            _safe_st_dataframe(pd.DataFrame(applied_rows), width="stretch", hide_index=True)
    if review:
        with st.expander("Review cleaning recommendations", expanded=False):
            review_rows = []
            for item in review:
                get = (lambda key, default=None: item.get(key, default)) if isinstance(item, dict) else (lambda key, default=None: getattr(item, key, default))
                action = get("action", "unknown")
                review_rows.append({"Source": get("table", ""), "Column": get("column", ""), "Recommendation": str(getattr(action, "value", action)).replace("_", " ").title(), "Reason": get("rationale", ""), "Applied": bool(get("applied", False))})
            _safe_st_dataframe(pd.DataFrame(review_rows), width="stretch", hide_index=True)


def render_dashboard(
    state,
    pivot_frames=None,
    runtime=None,
    include_diagnostics=False,
    include_text_insights=False,
):
    """Render the business KPI dashboard; engineering details are opt-in."""
    st.markdown('<div class="axo-section-title">Performance at a glance</div>', unsafe_allow_html=True)
    st.markdown('<div class="axo-section-copy">Key metrics and trends computed from this analysis.</div>', unsafe_allow_html=True)

    reconciliation_status = getattr(state, "kpi_reconciliation_report", {}) or {}
    reconciliation_counts = reconciliation_status.get("counts", {}) or {}
    mismatch_count = int(reconciliation_counts.get("mismatch", 0) or 0)
    if mismatch_count and include_diagnostics:
        st.warning(
            f"{mismatch_count} KPI result(s) differ from independently computed upload controls. "
            "Differences can be legitimate after filters, transformations or joins; review the metric evidence before relying on them."
        )

    if include_diagnostics:
        # Display source quality before remediation alongside the prepared profile.
        # Each source remains separate; no artificial NULLs can be introduced by a
        # cross-schema vertical concatenation for the purpose of profiling.
        raw_source_profile = getattr(state, "raw_source_profile", None)
        source_profile = getattr(state, "source_profile", None)
        profiles_for_display = []
        if raw_source_profile and getattr(raw_source_profile, "tables", None):
            profiles_for_display.append(("Uploaded source", raw_source_profile))
        if source_profile and getattr(source_profile, "tables", None):
            profiles_for_display.append(("Prepared source", source_profile))
        if profiles_for_display:
            with st.expander("Source-aware data quality", expanded=False):
                quality_rows = []
                for profile_stage, profile in profiles_for_display:
                    for table_profile in profile.tables:
                        quality_rows.append({
                            "Profile stage": profile_stage,
                            "Source": table_profile.name,
                            "Rows": table_profile.row_count,
                            "Columns": len(table_profile.columns),
                            "NULL cells": sum(int(column.null_count) for column in table_profile.columns),
                            "Columns with NULLs": sum(1 for column in table_profile.columns if int(column.null_count) > 0),
                        })
                _safe_st_dataframe(pd.DataFrame(quality_rows), width="stretch", hide_index=True)
                prep_report = getattr(state, "data_preparation_report", None)
                near_dups = getattr(prep_report, "near_duplicate_candidates", {}) if prep_report is not None else {}
                if near_dups:
                    st.warning("Potential duplicate events require review; no near-duplicate rows were automatically removed.")
                    _safe_st_dataframe(pd.DataFrame([item for rows in near_dups.values() for item in rows]), width="stretch", hide_index=True)
                if getattr(prep_report, "duplicate_row_counts", None):
                    st.caption("Exact duplicate rows detected before remediation: " + json.dumps(prep_report.duplicate_row_counts, default=str))

        # These controls are computed directly from each uploaded source before
        # cleaning, joins, marts, or KPI generation. They provide an independent
        # numeric reference for auditing generated metrics.
        prep_report = getattr(state, "data_preparation_report", None)
        source_audit = getattr(prep_report, "source_audit_summary", {}) if prep_report is not None else {}
        relationship_audits = getattr(prep_report, "relationship_audit_results", []) if prep_report is not None else []
        if source_audit:
            with st.expander("Source control totals and metric reconciliation", expanded=False):
                source_rows = []
                numeric_rows = []
                category_rows = []
                for source_name, audit in source_audit.items():
                    near_dup_count = len((getattr(prep_report, "near_duplicate_candidates", {}) or {}).get(source_name, []))
                    source_rows.append({
                        "Source": source_name,
                        "Rows": audit.get("rows", 0),
                        "Columns": audit.get("columns", 0),
                        "Cells": audit.get("cells", 0),
                        "Source NULL cells": audit.get("source_null_cells", 0),
                        "Exact duplicate rows": audit.get("exact_duplicate_rows", 0),
                        "Near-duplicate candidates": near_dup_count,
                    })
                    for metric in audit.get("numeric_summaries", []) or []:
                        numeric_rows.append({"Source": source_name, **metric})
                    for distribution in audit.get("categorical_distributions", []) or []:
                        category_rows.append({
                            "Source": source_name,
                            "Column": distribution.get("column"),
                            "Distinct values": distribution.get("distinct_values"),
                            "Distribution": ", ".join(
                                f"{entry.get('value')}: {entry.get('count')}"
                                for entry in distribution.get("counts", [])
                            ),
                        })
                if source_rows:
                    st.markdown("**Uploaded-source controls (before joins and transformations)**")
                    _safe_st_dataframe(pd.DataFrame(source_rows), width="stretch", hide_index=True)
                if numeric_rows:
                    st.markdown("**Numeric control totals**")
                    numeric_frame = pd.DataFrame(numeric_rows)
                    # Sums remain text to preserve exact decimal precision in audit output.
                    _safe_st_dataframe(numeric_frame, width="stretch", hide_index=True)
                if category_rows:
                    st.markdown("**Low-cardinality distributions**")
                    _safe_st_dataframe(pd.DataFrame(category_rows), width="stretch", hide_index=True)
                risky_relationships = [item for item in relationship_audits if item.get("fanout_risk")]
                if relationship_audits:
                    st.markdown("**Observed relationship / join checks**")
                    relation_rows = [{
                        "Relationship": f"{item.get('left_table')}.{item.get('left_column')} → {item.get('right_table')}.{item.get('right_column')}",
                        "Candidate validated": item.get("validated_candidate"),
                        "Cardinality": item.get("cardinality"),
                        "Matched left rows": item.get("matched_left_rows"),
                        "Matched right rows": item.get("matched_right_rows"),
                        "Inner-join rows": item.get("inner_join_rows"),
                        "Fan-out risk": item.get("fanout_risk"),
                    } for item in relationship_audits]
                    _safe_st_dataframe(pd.DataFrame(relation_rows), width="stretch", hide_index=True)
                if risky_relationships:
                    st.warning(
                        f"{len(risky_relationships)} detected relationship(s) can multiply rows when joined. "
                        "Aggregate each source at its own grain before combining measures."
                    )
                reconciliation = getattr(state, "kpi_reconciliation_report", {}) or {}
                reconciliation_rows = reconciliation.get("results", []) or []
                if reconciliation_rows:
                    st.markdown("**KPI values versus independent upload controls**")
                    st.caption(reconciliation.get("comparison_scope", "Only unambiguous source-level aggregates are compared."))
                    st.caption(
                        "Matched: {matched} · Mismatches to review: {mismatch} · Not comparable: {not_comparable}".format(
                            **(reconciliation.get("counts", {}) or {})
                        )
                    )
                    display_rows = [{
                        "KPI": item.get("kpi_name"),
                        "Comparison": item.get("comparison"),
                        "Source table": item.get("source_table"),
                        "Source field": item.get("source_column"),
                        "Expected source value": item.get("expected_source_value"),
                        "Executed result": item.get("actual_value"),
                        "Delta": item.get("delta"),
                        "Explanation": item.get("reason"),
                    } for item in reconciliation_rows]
                    _safe_st_dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)
                    if reconciliation.get("status") == "unavailable":
                        st.warning(reconciliation.get("warning", "Source reconciliation could not be completed."))

    current_run_id = (
        getattr(state, "correlation_id", None)
        or getattr(getattr(state, "workflow_run", None), "run_id", None)
    )
    all_kpi_results = list(state.kpi_execution_results or [])
    successful_kpis = [
        execution for execution in all_kpi_results
        if getattr(getattr(execution, "status", None), "value", getattr(execution, "status", None)) == "success"
        and bool(current_run_id)
        and getattr(execution, "run_id", None) == current_run_id
        # Selection controls which metrics are pinned on Overview; it does not
        # gate a KPI definition that was validated and computed successfully.
        and str(getattr(execution, "approval_status", None) or "not_required").lower() in {"approved", "not_approved", "not_required"}
        and bool(getattr(execution, "definition_fingerprint", None))
        and bool(getattr(execution, "result_fingerprint", None))
        and bool(getattr(execution, "sql", None))
        and bool(getattr(execution, "query_id", None))
    ]
    unverifiable_successes = sum(
        1 for execution in all_kpi_results
        if getattr(getattr(execution, "status", None), "value", getattr(execution, "status", None)) == "success"
        and execution not in successful_kpis
    )
    if unverifiable_successes and include_diagnostics:
        st.warning(
            f"{unverifiable_successes} successful KPI result(s) do not have complete current-run result lineage and were not shown. Re-run the analysis to refresh them."
        )

    st.markdown("### Key performance indicators")
    st.caption("Computed metrics from this analysis. Customize the cards shown above without rerunning the workflow.")

    all_visualization_results = list(getattr(state, "visualization_execution_results", None) or [])
    visualization_results = [
        result for result in all_visualization_results
        if visualization_result_is_usable(result)
        and bool(current_run_id)
        and getattr(result, "run_id", None) == current_run_id
        and bool(getattr(result, "plan_fingerprint", None))
        and bool(getattr(result, "result_fingerprint", None))
        and bool(getattr(result, "sql", None))
        and bool(getattr(result, "query_id", None))
    ]
    visualization_failures = [
        result for result in all_visualization_results
        if result not in visualization_results
    ]
    unverifiable_charts = sum(
        1 for result in all_visualization_results
        if visualization_result_is_usable(result) and result not in visualization_results
    )
    if unverifiable_charts and include_diagnostics:
        st.warning(
            f"{unverifiable_charts} chart result(s) were withheld because their current-run plan/result lineage could not be verified."
        )
    visualization_stage_records = [
        item for item in (getattr(state, "stage_results", []) or [])
        if str(item.get("stage", "")).lower() == "visualization"
    ]
    latest_visualization_stage = visualization_stage_records[-1] if visualization_stage_records else {}
    latest_visualization_failure_details = unique_stage_failure_details(
        visualization_failures,
        latest_visualization_stage.get("failure_details", []) or [],
    )
    unique_visualization_failures = unique_visualization_failure_count(
        visualization_failures,
        latest_visualization_stage.get("failure_details", []) or [],
    )

    if not successful_kpis:
        if visualization_results:
            st.info(
                "KPI execution results are not available yet; the visualizations below "
                "were generated from the current analytical model and available data."
            )
        else:
            st.info(
                "Your computed metrics are being prepared. You do not need to restart the upload; available results will appear here when analysis finishes."
            )

    st.caption("Metric cards and charts use calculations completed for this analysis.")
    if include_diagnostics and current_run_id:
        st.caption(f"Current analytical run: `{current_run_id}`")
    if include_diagnostics:
        model_type = getattr(getattr(state, "analytical_model_plan", None), "model_type", None)
        if model_type:
            st.caption(f"Analytical model: {model_type.value}")

        assessment = getattr(state, "cortex_capability_assessment", None)
        if assessment is not None:
            needed = [d.capability.value for d in assessment.decisions if d.available and d.needed]
            if needed:
                st.caption("Cortex capabilities selected: " + ", ".join(needed))

    if include_text_insights:
        # Narrative text is profiled from observed values. Classification labels are
        # discovered from sampled source content, and the report stores aggregates
        # only; dashboard rendering never depends on a column called "description".
        text_report = getattr(state, "text_intelligence_report", None)
        if text_report is not None:
            st.markdown("### Cortex Text Intelligence")
            st.caption(
                f"Status: {text_report.status} · "
                f"Narrative fields detected: {text_report.fields_detected} · "
                f"Fields analyzed: {text_report.fields_analyzed} · "
                f"Rows analyzed: {text_report.rows_analyzed}"
            )
            for field_result in text_report.fields:
                label = f"{_format_display_label(field_result.source_table)} · {_format_display_label(field_result.source_column)}"
                with st.expander(label, expanded=(field_result.status in {"success", "partial"})):
                    st.caption(f"Status: {field_result.status} · Source: {field_result.physical_table}")
                    metric_columns = st.columns(4)
                    with metric_columns[0]:
                        st.metric("Rows analyzed", int(field_result.rows_analyzed))
                    with metric_columns[1]:
                        st.metric("AI classification", "On" if field_result.classification_enabled else "Off")
                    with metric_columns[2]:
                        st.metric("AI sentiment", "On" if field_result.sentiment_enabled else "Off")
                    with metric_columns[3]:
                        score = field_result.average_sentiment
                        st.metric("Average sentiment", f"{score:.2f}" if score is not None else "N/A")
                    if field_result.classification_enabled and field_result.classification_distribution:
                        class_frame = pd.DataFrame([
                            {"Category": item.category, "Records": item.record_count}
                            for item in field_result.classification_distribution
                        ])
                        if not class_frame.empty:
                            st.markdown("**Classification distribution**")
                            st.bar_chart(class_frame.set_index("Category")["Records"])
                            st.dataframe(class_frame, width="stretch", hide_index=True)
                    if field_result.sentiment_distribution:
                        sentiment_frame = pd.DataFrame([
                            {"Sentiment": key.title(), "Records": value}
                            for key, value in field_result.sentiment_distribution.items()
                        ])
                        if not sentiment_frame.empty:
                            st.markdown("**Sentiment distribution**")
                            st.bar_chart(sentiment_frame.set_index("Sentiment")["Records"])
                    if field_result.sampled:
                        st.caption(f"Results are based on a bounded sample (limit {field_result.sample_limit:,}) to control AI cost.")
                    if field_result.warnings:
                        st.warning(" · ".join(field_result.warnings[:3]))
            if text_report.warnings:
                with st.expander("Text AI diagnostics", expanded=False):
                    for warning in text_report.warnings[:10]:
                        st.write(f"- {warning}")
            if text_report.status == "no_applicable_fields":
                st.info("No narrative text fields were detected from observed values. Short categorical columns remain available for standard analytics.")

    # ======================================================
    # SCALAR KPI CARDS
    # ======================================================

    scalar_kpis = [
        execution
        for execution in successful_kpis
        if _structured_kpi_rows(execution.value) is None
    ]
    if scalar_kpis:
        preference_store = DashboardStore()
        saved_selection = preference_store.load_kpi_preferences(str(state.project_name))
        recommended = list(
            getattr(getattr(state, "kpi_scoring_artifact", None), "selected_kpis", None)
            or getattr(state, "kpi_selected_portfolio", []) or []
        )
        if saved_selection is None:
            selected_names = {str(name).strip().casefold() for name in recommended}
            scalar_selected = [item for item in scalar_kpis if str(item.kpi_name).strip().casefold() in selected_names]
            # If no recommendations match successfully computed scalar results,
            # show the available metrics rather than leaving the KPI area empty.
            if not scalar_selected:
                scalar_selected = scalar_kpis
        else:
            selected_names = {str(name).strip().casefold() for name in saved_selection}
            scalar_selected = [item for item in scalar_kpis if str(item.kpi_name).strip().casefold() in selected_names]
        if scalar_selected:
            columns = st.columns(min(4, len(scalar_selected)))
            for index, execution in enumerate(scalar_selected):
                with columns[index % len(columns)]:
                    st.metric(
                        _kpi_display_label(state, execution.kpi_name),
                        _format_kpi_display_value(execution.kpi_name, execution.value),
                    )
        elif saved_selection is not None:
            st.caption("No KPI cards are pinned. Open Customize KPI cards to choose metrics for this Overview.")

    if include_diagnostics and successful_kpis:
        with st.expander("View KPI execution lineage", expanded=False):
            lineage_rows = []
            for execution in successful_kpis:
                lineage_rows.append({
                    "KPI": execution.kpi_name,
                    "Run ID": getattr(execution, "run_id", None),
                    "Approval": getattr(execution, "approval_status", None),
                    "Capability": getattr(execution, "capability", None),
                    "Query ID": getattr(execution, "query_id", None),
                    "Definition fingerprint": getattr(execution, "definition_fingerprint", None),
                    "Plan fingerprint": getattr(execution, "plan_fingerprint", None),
                    "Result fingerprint": getattr(execution, "result_fingerprint", None),
                })
            _safe_st_dataframe(pd.DataFrame(lineage_rows), width="stretch", hide_index=True)

    # ======================================================
    # AUTOMATIC VISUALIZATIONS + FAILURE DIAGNOSTICS
    # ======================================================

    if visualization_results:
        st.markdown("### Trends & breakdowns")
        import plotly.express as px

        planned_items = getattr(getattr(state, "visualization_plan", None), "items", []) or []
        plans_by_title = {str(getattr(item, "title", "")): item for item in planned_items}

        def _show_chart_evidence(result, frame, plan_item):
            expander_label = "View chart execution details" if include_diagnostics else "View supporting data"
            with st.expander(expander_label, expanded=False):
                _safe_st_dataframe(frame.head(1000), width="stretch", hide_index=True)
                if len(frame) > 1000:
                    st.caption(f"Showing first 1,000 of {len(frame):,} returned rows.")
                if include_diagnostics and getattr(result, "query_id", None):
                    st.caption(f"Query ID: {result.query_id}")
                if include_diagnostics:
                    if getattr(result, "run_id", None):
                        st.caption(f"Run ID: {result.run_id}")
                    if getattr(result, "plan_fingerprint", None):
                        st.caption(f"Plan fingerprint: {result.plan_fingerprint}")
                    if getattr(result, "result_fingerprint", None):
                        st.caption(f"Result fingerprint: {result.result_fingerprint}")
                    if getattr(result, "sql", None):
                        st.code(result.sql, language="sql")
                    if getattr(plan_item, "reason", None):
                        st.caption(f"Planning rationale: {plan_item.reason}")

        def render_visualization_card(result, visualization_index: int):
            frame = _streamlit_safe_dataframe(pd.DataFrame(result.rows))
            raw_chart_type = str(getattr(getattr(result, "visualization_type", None), "value", getattr(result, "visualization_type", "table"))).lower()
            plan_item = plans_by_title.get(str(result.title))

            with st.container(border=True):
                st.markdown(f"**{_chart_display_title(result.title)}**")
                if getattr(result, "quality_reason", None) and include_diagnostics:
                    st.caption(str(result.quality_reason))
                if frame.empty:
                    st.info(f"There isn't enough matching data to display {result.title} yet.")
                    _show_chart_evidence(result, frame, plan_item)
                    return

                # Histogram, scalar KPI, and table outputs have their own schemas.
                # They must be handled before requiring DIMENSION + VALUE.
                if raw_chart_type == "histogram":
                    if "VALUE" not in {str(c).upper() for c in frame.columns}:
                        st.warning("This distribution could not be charted, so the available values are shown instead.")
                        _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                    else:
                        value_col = next(c for c in frame.columns if str(c).upper() == "VALUE")
                        chart_frame = prepare_numeric_chart_frame(frame.rename(columns={value_col: "VALUE"}), "VALUE")
                        if chart_frame.empty:
                            st.warning("There aren't enough numeric values to display this distribution.")
                            _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                        else:
                            measure_label = _chart_measure_display_label(state, plan_item, result)
                            figure = px.histogram(chart_frame, x="VALUE", title=None, labels={"VALUE": measure_label}, color_discrete_sequence=["#4388FF"])
                            figure.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320)
                            st.plotly_chart(figure, width="stretch", key=f"business_viz_{state.project_name}_{visualization_index}_histogram")
                    _show_chart_evidence(result, frame, plan_item)
                    return

                if raw_chart_type == "kpi":
                    value_col = next((c for c in frame.columns if str(c).upper() == "VALUE"), None)
                    display_values = (
                        prepare_numeric_chart_frame(frame.rename(columns={value_col: "VALUE"}), "VALUE")
                        if value_col is not None else pd.DataFrame()
                    )
                    if not display_values.empty:
                        st.metric(_chart_measure_display_label(state, plan_item, result), _normalize_streamlit_value(display_values["VALUE"].iloc[0]))
                    else:
                        st.warning("This metric has no displayable numeric value yet; the available results are shown below.")
                        _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                    _show_chart_evidence(result, frame, plan_item)
                    return

                if raw_chart_type == "table":
                    _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                    _show_chart_evidence(result, frame, plan_item)
                    return

                if raw_chart_type == "grouped_bar":
                    # Multi-measure category comparisons use a wide SQL result
                    # (DIMENSION, SERIES_1, SERIES_2, ...), then a local melt for
                    # plotting. Category/measure names come from plan provenance.
                    dimension_col = next((c for c in frame.columns if str(c).upper() == "DIMENSION"), None)
                    series_cols = sorted(
                        [c for c in frame.columns if str(c).upper().startswith("SERIES_")],
                        key=lambda c: int(str(c).split("_")[-1]) if str(c).split("_")[-1].isdigit() else 999,
                    )
                    if dimension_col is None or len(series_cols) < 2:
                        st.warning("This grouped comparison is missing its expected measure series. The returned values are shown below.")
                        _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                        _show_chart_evidence(result, frame, plan_item)
                        return
                    source_measures = list(getattr(result, "y_columns", []) or getattr(plan_item, "y_columns", []) or [])
                    series_labels = {
                        column: humanize_identifier(source_measures[index]) if index < len(source_measures) else f"Measure {index + 1}"
                        for index, column in enumerate(series_cols)
                    }
                    wide = frame[[dimension_col, *series_cols]].copy()
                    for column in series_cols:
                        wide[column] = pd.to_numeric(wide[column], errors="coerce")
                    wide[dimension_col] = wide[dimension_col].map(format_category_label)
                    wide = wide.dropna(subset=[dimension_col])
                    wide["_magnitude"] = wide[series_cols].abs().fillna(0).sum(axis=1)
                    if len(wide) > 15:
                        wide = wide.sort_values("_magnitude", ascending=False).head(15)
                        st.caption(f"Showing the 15 categories with the largest combined absolute values; all {len(frame):,} rows are available below.")
                    wide = wide.drop(columns="_magnitude")
                    long_frame = wide.melt(id_vars=[dimension_col], value_vars=series_cols, var_name="SERIES", value_name="VALUE")
                    long_frame["SERIES"] = long_frame["SERIES"].map(series_labels)
                    long_frame = long_frame.dropna(subset=["VALUE"])
                    if long_frame.empty:
                        st.info("The grouped measures returned no numeric values for display. The underlying result is available below.")
                        _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                        _show_chart_evidence(result, frame, plan_item)
                        return
                    categories = list(wide[dimension_col].drop_duplicates())
                    vertical = len(categories) <= 8
                    if vertical:
                        figure = px.bar(
                            long_frame, x=dimension_col, y="VALUE", color="SERIES", barmode="group",
                            labels={dimension_col: humanize_identifier(getattr(result, "x_column", None) or dimension_col), "VALUE": "Value", "SERIES": "Measure"},
                            color_discrete_sequence=["#4388FF", "#38A169", "#8B7CFF", "#F59E0B"],
                        )
                    else:
                        figure = px.bar(
                            long_frame, x="VALUE", y=dimension_col, color="SERIES", barmode="group", orientation="h",
                            labels={dimension_col: humanize_identifier(getattr(result, "x_column", None) or dimension_col), "VALUE": "Value", "SERIES": "Measure"},
                            color_discrete_sequence=["#4388FF", "#38A169", "#8B7CFF", "#F59E0B"],
                        )
                    figure.update_layout(
                        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        height=max(300, min(500, 50 * len(categories) + 120)) if not vertical else 360,
                        margin=dict(l=12, r=16, t=12, b=22),
                        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#C7D6EB"),
                        legend_title_text="Measure", barmode="group",
                    )
                    figure.update_xaxes(automargin=True, showgrid=not vertical, gridcolor="#253650", zeroline=True)
                    figure.update_yaxes(automargin=True, showgrid=False, zeroline=True)
                    st.plotly_chart(figure, width="stretch", key=f"business_viz_{state.project_name}_{visualization_index}_grouped_bar")
                    with st.expander("View grouped values", expanded=False):
                        _safe_st_dataframe(frame.head(1000), width="stretch", hide_index=True)
                    _show_chart_evidence(result, frame, plan_item)
                    return

                columns_upper = {str(c).upper() for c in frame.columns}
                if not {"DIMENSION", "VALUE"}.issubset(columns_upper):
                    st.warning("This chart isn't available in the expected format yet. The available results are shown below.")
                    _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                    _show_chart_evidence(result, frame, plan_item)
                    return

                dimension_col = next(c for c in frame.columns if str(c).upper() == "DIMENSION")
                value_col = next(c for c in frame.columns if str(c).upper() == "VALUE")
                measure_label = _chart_measure_display_label(state, plan_item, result)
                dimension_label = humanize_identifier(getattr(plan_item, "x_column", None) or dimension_col)
                axis_labels = {"VALUE": measure_label, "DISPLAY_DIMENSION": dimension_label, "DIMENSION": dimension_label}
                declared_grain = getattr(plan_item, "grain", None) if plan_item is not None else None
                display_type, suitability_note = choose_display_chart_type(raw_chart_type, frame.rename(columns={dimension_col: "DIMENSION", value_col: "VALUE"}), x_column="DIMENSION", grain=declared_grain)
                chart_frame = frame.rename(columns={dimension_col: "DIMENSION", value_col: "VALUE"}).copy()
                chart_frame["DISPLAY_DIMENSION"] = chart_frame["DIMENSION"].map(format_category_label)
                if display_type in {"bar", "pie"} and len(chart_frame) > 15:
                    chart_frame["_sort_value"] = pd.to_numeric(chart_frame["VALUE"], errors="coerce")
                    chart_frame = chart_frame.sort_values("_sort_value", ascending=False).head(15).drop(columns="_sort_value")
                if suitability_note:
                    st.caption(suitability_note)
                if display_type in {"bar", "pie"} and len(frame) > 15:
                    st.caption(f"Showing the 15 highest result rows for readability; all {len(frame):,} rows are available below.")
                try:
                    plot_frame = prepare_numeric_chart_frame(chart_frame, "VALUE")
                    if plot_frame.empty:
                        st.info("The query returned no usable numeric values for this chart. The original result is available below.")
                        _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                        _show_chart_evidence(result, frame, plan_item)
                        return
                    figure = None
                    if display_type == "line":
                        time_values = pd.to_datetime(plot_frame["DIMENSION"], errors="coerce", utc=True)
                        if len(time_values) and time_values.notna().mean() >= 0.8:
                            plot_frame["DISPLAY_DIMENSION"] = time_values
                            plot_frame = plot_frame.sort_values("DISPLAY_DIMENSION")
                        figure = px.line(plot_frame, x="DISPLAY_DIMENSION", y="VALUE", markers=True, title=None, labels=axis_labels, color_discrete_sequence=["#4388FF"])
                    elif display_type == "area":
                        figure = px.area(plot_frame, x="DISPLAY_DIMENSION", y="VALUE", title=None, labels=axis_labels, color_discrete_sequence=["#4388FF"])
                    elif display_type == "bar":
                        plot_frame = plot_frame.sort_values("VALUE", ascending=True)
                        figure = px.bar(plot_frame, x="VALUE", y="DISPLAY_DIMENSION", orientation="h", title=None, labels=axis_labels, color_discrete_sequence=["#4388FF"])
                    elif display_type == "pie":
                        # Keep pies for small category counts; percent-only labels
                        # avoid slice text/legend collisions in dashboard cards.
                        if 2 <= len(plot_frame) <= 4:
                            figure = px.pie(plot_frame, names="DISPLAY_DIMENSION", values="VALUE", title=None, labels=axis_labels, hole=0.56, color_discrete_sequence=["#4388FF", "#43C9F5", "#8B7CFF", "#60A5FA"])
                        else:
                            display_type = "bar"
                            plot_frame = plot_frame.sort_values("VALUE", ascending=True)
                            figure = px.bar(plot_frame, x="VALUE", y="DISPLAY_DIMENSION", orientation="h", title=None, labels=axis_labels, color_discrete_sequence=["#4388FF"])
                    elif display_type == "scatter":
                        figure = px.scatter(plot_frame, x="DISPLAY_DIMENSION", y="VALUE", title=None, labels=axis_labels, color_discrete_sequence=["#4388FF"])
                    elif display_type == "table":
                        _safe_st_dataframe(frame.head(500), width="stretch", hide_index=True)
                    if figure is not None:
                        chart_height = max(260, min(500, 35 * len(plot_frame) + 100)) if display_type == "bar" else 320
                        figure.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=(340 if display_type == "pie" else chart_height), margin=dict(l=12, r=12, t=12, b=18), font=dict(family="Inter, system-ui, sans-serif", size=12, color="#C7D6EB"), showlegend=False if display_type == "pie" else (display_type == "scatter"), uniformtext_minsize=10, uniformtext_mode="hide")
                        if display_type == "pie":
                            figure.update_traces(textposition="inside", textinfo="percent", insidetextorientation="radial", textfont_size=11, hovertemplate="%{label}<br>%{value:,.2f}<br>%{percent}<extra></extra>")
                        figure.update_xaxes(automargin=True, showgrid=display_type not in {"pie"}, gridcolor="#253650", zeroline=False)
                        figure.update_yaxes(automargin=True, showgrid=False, title=None)
                        st.plotly_chart(figure, width="stretch", key=f"business_viz_{state.project_name}_{visualization_index}_{display_type}")
                        if display_type == "pie":
                            st.caption("Percentages are shown on the slices. Hover for category labels, or open Category values for the exact figures.")
                            with st.expander("Category values", expanded=False):
                                category_values = plot_frame[["DISPLAY_DIMENSION", "VALUE"]].rename(columns={"DISPLAY_DIMENSION": "Category", "VALUE": "Value"})
                                _safe_st_dataframe(category_values, width="stretch", hide_index=True)
                    _show_chart_evidence(result, frame, plan_item)
                except Exception as exc:
                    if include_diagnostics:
                        st.warning(f"Unable to render this chart. Reason: {exc}")
                        if getattr(result, "query_id", None):
                            st.caption(f"Query ID: {result.query_id}")
                        if getattr(result, "sql", None):
                            st.code(result.sql, language="sql")
                    else:
                        st.warning("This chart could not be displayed, but its available data is retained below.")
                    _safe_st_dataframe(frame.head(1000), width="stretch", hide_index=True)

        # Keep the whole approved chart collection visible on Overview. Customers
        # should not have to open a hidden expander to find charts produced by the run.
        chart_columns = st.columns(2)
        for index, result in enumerate(visualization_results):
            with chart_columns[index % 2]:
                render_visualization_card(result, index)

    # A result can be useful for review even when it cannot be rendered as a
    # chart. Keep only current-run rows and expose the aggregate result table,
    # not internal planner explanations or SQL policy diagnostics.
    reviewable_chart_failures = [
        result for result in visualization_failures
        if bool(current_run_id)
        and getattr(result, "run_id", None) == current_run_id
        and isinstance(getattr(result, "rows", None), list)
        and bool(getattr(result, "rows", None))
    ]
    if reviewable_chart_failures:
        with st.expander("Review results that could not be charted", expanded=False):
            for index, result in enumerate(reviewable_chart_failures):
                st.markdown(f"**{getattr(result, 'title', None) or 'Analytical result'}**")
                st.caption("This result did not pass chart display checks. The returned values are preserved for review.")
                _safe_st_dataframe(pd.DataFrame(result.rows).head(500), width="stretch", hide_index=True)

    if visualization_results and (visualization_failures or latest_visualization_failure_details):
        if include_diagnostics:
            with st.expander("Visualization diagnostics", expanded=False):
                for failure_index, result in enumerate(visualization_failures, start=1):
                    st.markdown(f"**{failure_index}. {getattr(result, 'title', 'Chart result')}**")
                    status_value = getattr(getattr(result, "status", None), "value", getattr(result, "status", "unknown"))
                    st.caption(f"Status: {status_value} · Quality: {getattr(result, 'quality_status', 'not_checked')}")
                    error_text = getattr(result, "error", None) or getattr(result, "quality_reason", None) or "The result was empty or did not match its chart output contract."
                    st.error(str(error_text))
                    if getattr(result, "query_id", None):
                        st.caption(f"Query ID: {result.query_id}")
                    if getattr(result, "sql", None):
                        st.code(result.sql, language="sql")
                for detail in latest_visualization_failure_details:
                    st.markdown(f"**{detail.get('kind', 'visualization').replace('_', ' ').title()}**")
                    if detail.get("error"):
                        st.error(str(detail["error"]))
                    if detail.get("sql"):
                        st.code(detail["sql"], language="sql")
        else:
            st.caption(f"{unique_visualization_failures:,} unique chart failure(s) could not be displayed.")

    if not visualization_results:
        planned_count = len(getattr(getattr(state, "visualization_plan", None), "items", []) or [])
        failed_count = unique_visualization_failures
        if planned_count and failed_count:
            st.info(f"We prepared {planned_count} chart idea(s), but {failed_count} result(s) did not pass execution or data-quality checks. Your other results remain available. Try a different metric or review the run after adjusting the source/model.")
        elif planned_count:
            st.info(f"We identified {planned_count} possible chart(s), but none produced a display-ready result. Try a metric with a numeric measure and a category with more than one observed value.")
        elif all_visualization_results or latest_visualization_stage:
            st.info("No chartable query was produced for this run. The planner needs a compatible numeric measure and a usable category, or enough observed dates for a time trend. Other available results remain reviewable.")
        else:
            st.info("Charts will appear here when suitable data is available.")
        if include_diagnostics and (visualization_failures or latest_visualization_failure_details):
            with st.expander("Chart diagnostics", expanded=False):
                plan_diagnostics = getattr(getattr(state, "visualization_plan", None), "diagnostics", []) or []
                if plan_diagnostics:
                    st.markdown("**Planner evidence**")
                    st.json(plan_diagnostics)
                for failure_index, result in enumerate(visualization_failures, start=1):
                    st.markdown(f"**{failure_index}. {getattr(result, 'title', 'Chart result')}**")
                    st.caption(f"Status: {getattr(getattr(result, 'status', None), 'value', getattr(result, 'status', 'unknown'))} · Quality: {getattr(result, 'quality_status', 'not_checked')}")
                    error_text = getattr(result, "error", None) or getattr(result, "quality_reason", None) or "The result was empty or did not match its chart output contract."
                    st.error(str(error_text))
                    if getattr(result, "query_id", None):
                        st.caption(f"Query ID: {result.query_id}")
                    if getattr(result, "sql", None):
                        st.code(result.sql, language="sql")
                for detail in latest_visualization_failure_details:
                    st.markdown(f"**{detail.get('kind', 'visualization').replace('_', ' ').title()}**")
                    if detail.get("title"):
                        st.caption(str(detail["title"]))
                    if detail.get("error"):
                        st.error(str(detail["error"]))
                    if detail.get("query_id"):
                        st.caption(f"Query ID: {detail['query_id']}")
                    if detail.get("sql"):
                        st.code(detail["sql"], language="sql")


    # ======================================================
    # GROUPED KPI RESULTS
    # ======================================================

    grouped_kpis = [
        execution for execution in successful_kpis
        if _structured_kpi_rows(execution.value) is not None
    ]

    def render_grouped_kpi(execution, grouped_index: int):
        rows = _structured_kpi_rows(execution.value)
        if rows is None:
            return
        st.markdown(f"#### {_format_display_label(execution.kpi_name)}")
        numeric_rows = [
            row for row in rows
            if isinstance(row["Measure Value"], (int, float, Decimal))
        ]
        if numeric_rows:
            chart_data = pd.DataFrame([
                {"Dimension": row["Value"], "Value": float(row["Measure Value"])}
                for row in numeric_rows
            ])
            chart_data["Display dimension"] = chart_data["Dimension"].map(format_category_label)
            chart_data = chart_data.sort_values("Value", ascending=True)
            display_chart = chart_data.tail(15) if len(chart_data) > 15 else chart_data
            if len(chart_data) > 15:
                st.caption(f"Showing the top 15 of {len(chart_data):,} groups; the full result is below.")
            try:
                import plotly.express as px
                figure = px.bar(
                    display_chart, x="Value", y="Display dimension", orientation="h", title=None,
                    labels={"Value": _format_display_label(execution.kpi_name), "Display dimension": ""},
                    color_discrete_sequence=["#4388FF"],
                )
                figure.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=max(260, min(520, 34 * len(display_chart) + 90)),
                    margin=dict(l=12, r=18, t=16, b=22), showlegend=False,
                    font=dict(family="Inter, system-ui, sans-serif", size=12, color="#C7D6EB"),
                )
                figure.update_xaxes(showgrid=True, gridcolor="#253650", zeroline=False, automargin=True)
                figure.update_yaxes(showgrid=False, automargin=True, title=None)
                st.plotly_chart(
                    figure, width="stretch",
                    key=f"grouped_kpi_{state.project_name}_{_dashboard_studio_state_key(execution.kpi_name)}_{grouped_index}",
                )
            except Exception:
                st.bar_chart(display_chart.set_index("Display dimension")["Value"], horizontal=True)
        with st.expander("View underlying grouped values", expanded=False):
            display_rows = [
                {"Dimension": row["Dimension"], "Value": row["Value"], "Measure": row["Measure"], "Measure Value": row["Measure Value"]}
                for row in rows
            ]
            _safe_st_dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)

    for grouped_index, execution in enumerate(grouped_kpis[:3]):
        render_grouped_kpi(execution, grouped_index)
    if len(grouped_kpis) > 3:
        with st.expander(f"Explore {len(grouped_kpis) - 3:,} more KPI breakdowns", expanded=False):
            for grouped_index, execution in enumerate(grouped_kpis[3:], start=3):
                render_grouped_kpi(execution, grouped_index)

    if include_text_insights:
        # ======================================================
        # CORTEX TEXT AI RESULTS
        # ======================================================

        text_ai_results = []
        for execution in successful_kpis:
            value = execution.value
            if not isinstance(value, list) or not value or not all(isinstance(row, dict) and len(row) == 1 for row in value):
                continue
            key = next(iter(value[0].keys()))
            text_ai_results.append((execution.kpi_name, key, value))

        if text_ai_results:
            st.markdown("### Cortex Text AI Results")
            for text_index, (kpi_name, _, value) in enumerate(text_ai_results):
                frame = _streamlit_safe_dataframe(pd.DataFrame(value))
                st.markdown(f"**{_format_display_label(kpi_name)}**")
                _safe_st_dataframe(frame, width="stretch", hide_index=True)

    # ======================================================
    # USER-REQUESTED KPI
    # ======================================================

    if runtime is not None and state.mart_plan is not None and state.semantic_model is not None:
        with st.expander("Add another metric"):
            st.caption("Describe the number or rate you want to track. AnalytixOS checks the definition against your available data before adding a result.")
            request_text = st.text_input(
                "What would you like to measure?",
                key=f"user_kpi_request_{state.project_name}",
                placeholder="e.g. average order value",
            )
            if st.button("Create metric", key=f"user_kpi_submit_{state.project_name}"):
                if not request_text.strip():
                    st.warning("Describe the metric you would like to see first.")
                else:
                    try:
                        with st.spinner("Building and checking your metric…"):
                            new_state, generated, result = runtime.request_kpi(state, request_text)
                        update_run_state(state.project_name, new_state)
                        if result is None:
                            st.info(f"Your existing metric **{generated.name}** is available in this workspace.")
                        elif result.status.value == "success":
                            st.success(f"Your metric **{generated.name}** is ready to explore.")
                        else:
                            logger.warning("customer_kpi_request_execution_failed", extra={"project": str(state.project_name), "metric_name": str(getattr(generated, "name", "unknown")), "error": str(getattr(result, "error_message", "unknown error"))})
                            st.error("We couldn't calculate that metric from the current data. Try a simpler definition or choose a suggested metric.")
                        st.rerun()
                    except Exception:
                        logger.exception("customer_kpi_request_failed", extra={"project": str(state.project_name)})
                        st.error("We couldn’t create that metric from the current data. Try rephrasing the request or choose one of the suggested metrics.")

    if include_diagnostics:
        # ======================================================
        # DESCRIPTIVE ANALYTICS
        # ======================================================

        if getattr(
            state,
            "descriptive_profiles",
            None,
        ):

            with st.expander(
                "Descriptive analytics",
                expanded=True,
            ):

                for profile in (
                    state.descriptive_profiles
                ):

                    st.markdown(
                        f"**{_format_display_label(profile.table)}** "
                        f"· {profile.row_count:,} rows"
                    )

                    if profile.numeric_summary:

                        _safe_st_dataframe(
                            pd.DataFrame(
                                profile.numeric_summary
                            ),
                            width="stretch",
                            hide_index=True,
                        )

                    if profile.categorical_summary:

                        st.json(
                            profile.categorical_summary
                        )

        # ======================================================
        # DIAGNOSTIC ANALYTICS
        # ======================================================

        if getattr(
            state,
            "diagnostic_profiles",
            None,
        ):

            with st.expander(
                "Diagnostic analytics",
                expanded=True,
            ):

                st.caption(
                    "Correlations describe association; "
                    "they do not establish causation."
                )

                for profile in (
                    state.diagnostic_profiles
                ):

                    st.markdown(
                        f"**{_format_display_label(profile.table)}**"
                    )

                    if profile.correlations:

                        _safe_st_dataframe(
                            pd.DataFrame(
                                profile.correlations
                            ),
                            width="stretch",
                            hide_index=True,
                        )

                    if profile.drivers:

                        _safe_st_dataframe(
                            pd.DataFrame(
                                profile.drivers[:20]
                            ),
                            width="stretch",
                            hide_index=True,
                        )

        # ======================================================
        # DATA QUALITY
        # ======================================================

        if getattr(
            state,
            "data_quality_profile",
            None,
        ):

            with st.expander(
                "Data quality & NULL handling"
            ):

                dq = (
                    state.data_quality_profile
                )

                q1, q2, q3 = st.columns(3)

                q1.metric(
                    "NULL cells",
                    f"{dq.total_null_cells:,}",
                )

                q2.metric(
                    "Cells",
                    f"{dq.total_cells:,}",
                )

                q3.metric(
                    "Duplicate rows",
                    f"{dq.duplicate_rows:,}",
                )

                classifications = getattr(dq, "null_classification_counts", None) or {}
                if classifications:
                    st.caption("NULL cause classification. Unknown causes remain unclassified rather than being guessed.")
                    _safe_st_dataframe(
                        pd.DataFrame([
                            {"Classification": name.replace("_", " ").title(), "Cells": int(count)}
                            for name, count in sorted(classifications.items())
                        ]),
                        width="stretch", hide_index=True,
                    )

                if dq.recommendations:

                    _safe_st_dataframe(
                        pd.DataFrame(
                            [
                                r.model_dump()
                                for r in dq.recommendations
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )

                else:

                    st.success(
                        "No NULL-driven treatment is currently required."
                    )

        # ======================================================
        # PIVOT EXPLORER
        # ======================================================

        pivot_frames = pivot_frames or {}

        if pivot_frames:

            with st.expander(
                "Pivot explorer"
            ):

                table_name = st.selectbox(
                    "Table",
                    list(pivot_frames),
                    key=(
                        f"pivot_table_"
                        f"{state.project_name}"
                    ),
                )

                frame = pivot_frames[
                    table_name
                ]

                cols = list(
                    frame.columns
                )

                numeric_cols = [
                    c
                    for c in cols
                    if pd.api.types.is_numeric_dtype(
                        frame[c]
                    )
                ]

                if (
                    len(cols) >= 3
                    and numeric_cols
                ):

                    p1, p2, p3 = st.columns(3)

                    index_col = p1.selectbox(
                        "Rows",
                        cols,
                        key=(
                            f"pivot_rows_"
                            f"{state.project_name}"
                        ),
                    )

                    column_options = [
                        c
                        for c in cols
                        if c != index_col
                    ]

                    pivot_col = p2.selectbox(
                        "Columns",
                        column_options,
                        key=(
                            f"pivot_cols_"
                            f"{state.project_name}"
                        ),
                    )

                    value_col = p3.selectbox(
                        "Measure",
                        numeric_cols,
                        key=(
                            f"pivot_value_"
                            f"{state.project_name}"
                        ),
                    )

                    agg = st.selectbox(
                        "Aggregation",
                        [
                            "sum",
                            "mean",
                            "median",
                            "count",
                            "min",
                            "max",
                        ],
                        key=(
                            f"pivot_agg_"
                            f"{state.project_name}"
                        ),
                    )

                    try:

                        pivot = AnalyticsService().pivot(
                            frame,
                            index_col,
                            pivot_col,
                            value_col,
                            agg,
                        )

                        _safe_st_dataframe(
                            pivot,
                            width="stretch",
                        )

                    except Exception as exc:

                        st.warning(
                            f"Pivot could not be built: {exc}"
                        )

                else:

                    st.info(
                        "Pivot explorer needs at least three "
                        "columns and one numeric measure."
                    )

        # ======================================================
        # METRIC SUMMARY
        # ======================================================

        st.subheader(
            "Metric Summary"
        )

        summary_rows = []

        for execution in successful_kpis:

            structured = _structured_kpi_rows(
                execution.value
            )

            summary_rows.append(
                {
                    "Metric": _format_display_label(
                        execution.kpi_name
                    ),
                    "Value": (
                        "Grouped result"
                        if structured is not None
                        else _normalize_streamlit_value(
                            execution.value
                        )
                    ),
                    "Status": (
                        execution.status.value.title()
                    ),
                }
            )

        if summary_rows:

            _safe_st_dataframe(
                _streamlit_safe_dataframe(pd.DataFrame(summary_rows)),
                width="stretch",
                hide_index=True,
            )

        else:

            st.info(
                "No KPI summary is available yet."
            )

        # ======================================================
        # AI VISUALIZATION ADVISOR
        # ======================================================

        if runtime is not None:

            with st.expander(
                "AI Visualization Advisor",
                expanded=False,
            ):

                _render_ai_visualization_advisor(
                    state,
                    runtime,
                    pivot_frames=pivot_frames,
                )

    # Keep this customer-facing section outside the diagnostics-only branch.
    # render_overview places AI-generated breakdown after render_dashboard, so
    # Data Quality remains near the end of Overview as requested.
    _render_source_preparation_comparison(state)


# ==========================================================
# NATURAL LANGUAGE QUERY
# ==========================================================

def render_nlp(
    state,
    runtime,
):

    if state.semantic_model is None:

        st.info(
            "Your analytical workspace is not ready yet. Return to Overview after the analysis run finishes."
        )

        return

    st.caption("Ask a question in plain English and explore answers grounded in your data.")

    if "chat_history" not in st.session_state:

        st.session_state.chat_history = {}

    history = (
        st.session_state.chat_history.setdefault(
            state.project_name,
            [],
        )
    )

    for message in history:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(normalize_markdown_response(message.get("content", "")))
            rows = message.get("rows") or []
            if message.get("role") == "assistant" and rows:
                expanded = message is history[-1]
                with st.expander(f"View query results · {len(rows):,} row(s)", expanded=expanded):
                    result_frame = pd.DataFrame(rows)
                    _safe_st_dataframe(result_frame, width="stretch", hide_index=True)
                    if len(result_frame) > 100:
                        st.caption(f"Showing {len(result_frame):,} returned row(s). The query result is capped by the configured query limit.")
                if message.get("sql"):
                    with st.expander("View SQL", expanded=False):
                        st.code(message["sql"], language="sql")
                        if message.get("query_id"):
                            st.caption(f"Snowflake query ID: {message['query_id']}")


    pending_question_key = f"pending_nl_question_{state.project_name}"
    question = st.session_state.pop(pending_question_key, None)
    if not question:
        question = st.chat_input(
            "Ask anything about this project's data…",
            key=(
                f"nlp_chat_"
                f"{state.project_name}"
            ),
        )

    if not question:
        return

    history.append(
        {
            "role": "user",
            "content": question,
        }
    )

    try:

        service = NaturalLanguageQueryService(
            runtime.connection
        )

        with st.spinner(
            "Running the query and preparing your answer…"
        ):

            answer = service.answer(
                question=question,
                state=state,
                database=(
                    runtime.config.snowflake.database
                ),
                schema=(state.mart_plan.schema_name if state.mart_plan else os.getenv("SNOWFLAKE_CURATED_SCHEMA", "CURATED")),
                conversation=history[:-1],
            )

        # Normalize presentation only; governed SQL and result rows are unchanged.
        content = normalize_markdown_response(answer.get("answer", "No answer was returned."))

        history.append(
            {
                "role": "assistant",
                "content": content,
                "sql": answer.get("sql"),
                "query_id": answer.get("query_id"),
                "rows": answer.get("rows", []),
                "sql_attempts": answer.get("sql_attempts", []),
                "run_id": answer.get("run_id"),
                "definition_fingerprint": answer.get("definition_fingerprint"),
                "result_fingerprint": answer.get("result_fingerprint"),
                "source_kpi_evidence": answer.get("source_kpi_evidence", []),
            }
        )

        st.rerun()

    except Exception:
        logger.exception(
            "customer_natural_language_query_failed",
            extra={"project": str(state.project_name), "question_length": len(question)},
        )
        history.append(
            {
                "role": "assistant",
                "content": "I couldn't get an answer from the available data. Try a more specific question or choose one of the suggested questions. Your source data was not changed.",
            }
        )
        st.rerun()


# ==========================================================
# AI VISUALIZATION ADVISOR
# ==========================================================

def _render_ai_visualization_advisor(
    state,
    runtime,
    pivot_frames=None,
):

    st.subheader(
        "AI Visualization Advisor"
    )

    st.caption(
        "A separate AI analyzes the observed data shape "
        "and recommends useful visualizations. It does not "
        "invent a business domain or alter governed metrics."
    )

    frames = pivot_frames or {}

    if not frames:

        st.info(
            "Upload data to enable AI visualization recommendations."
        )

        return

    table_name = st.selectbox(
        "Analyze dataset",
        list(frames),
        key=(
            f"ai_chart_table_"
            f"{state.project_name}"
        ),
    )

    frame = frames[
        table_name
    ]

    question = st.text_input(
        "Optional visualization goal",
        placeholder=(
            "e.g. Show the most important "
            "trends and comparisons"
        ),
        key=(
            f"ai_chart_goal_"
            f"{state.project_name}"
        ),
    )

    if not st.button(
        "Ask AI for charts",
        key=(
            f"ai_chart_button_"
            f"{state.project_name}"
        ),
    ):

        return

    try:

        advisor = ChartAdvisor(
            runtime.connection
        )

        with st.spinner(
            "AI is selecting appropriate visualizations…"
        ):

            recommendations = advisor.recommend(
                frame,
                question,
            )

        if not recommendations:

            st.info(
                "AI could not identify a reliable "
                "chart from the observed data."
            )

            return

        import plotly.express as px

        for index, chart in enumerate(
            recommendations
        ):

            st.markdown(
                f"**{chart['title']}**"
            )

            st.caption(
                chart.get(
                    "reason",
                    "",
                )
            )
            if chart.get("recommended_chart_type") and chart.get("recommended_chart_type") != chart.get("chart_type"):
                st.caption("The chart style was adjusted to make the result easier to read.")

            ctype = chart[
                "chart_type"
            ]

            x = chart.get(
                "x"
            )

            y = chart.get(
                "y"
            )

            data = frame.copy()

            # --------------------------------------------------
            # BAR / LINE / AREA
            # --------------------------------------------------

            if ctype in {
                "bar",
                "line",
                "area",
            }:

                if chart.get(
                    "aggregation"
                ) == "count":

                    plot = (
                        data
                        .groupby(
                            x,
                            dropna=False,
                        )
                        .size()
                        .reset_index(
                            name="COUNT"
                        )
                    )

                    y_col = "COUNT"

                elif (
                    y
                    and chart.get(
                        "aggregation"
                    ) in {
                        "sum",
                        "mean",
                    }
                ):

                    agg = chart[
                        "aggregation"
                    ]

                    plot = (
                        data
                        .groupby(
                            x,
                            dropna=False,
                        )[y]
                        .agg(agg)
                        .reset_index()
                    )

                    y_col = y

                elif y:

                    plot = data[
                        [
                            x,
                            y,
                        ]
                    ].dropna()

                    y_col = y

                else:

                    plot = (
                        data
                        .groupby(
                            x,
                            dropna=False,
                        )
                        .size()
                        .reset_index(
                            name="COUNT"
                        )
                    )

                    y_col = "COUNT"

                plot_function = {
                    "bar": px.bar,
                    "line": px.line,
                    "area": px.area,
                }[ctype]
                plot = plot.copy()
                x_series = data[x].dropna()
                is_temporal = pd.api.types.is_datetime64_any_dtype(x_series)
                if not is_temporal and (pd.api.types.is_object_dtype(x_series) or pd.api.types.is_string_dtype(x_series)) and len(x_series):
                    date_like = x_series.astype(str).str.strip().str.match(
                        r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[Tt\s].*)?$"
                    )
                    if float(date_like.mean()) >= 0.8:
                        is_temporal = pd.to_datetime(x_series, errors="coerce", utc=True).notna().mean() >= 0.8
                if ctype == "bar" and not is_temporal:
                    plot[x] = plot[x].map(format_category_label)

                fig = plot_function(
                    plot,
                    x=x,
                    y=y_col,
                    labels={x: humanize_identifier(x), y_col: humanize_identifier(y_col)},
                )

            # --------------------------------------------------
            # SCATTER
            # --------------------------------------------------

            elif ctype == "scatter":

                if not y:
                    continue

                fig = px.scatter(
                    data,
                    x=x,
                    y=y,
                    labels={x: humanize_identifier(x), y: humanize_identifier(y)},
                )

            # --------------------------------------------------
            # HISTOGRAM
            # --------------------------------------------------

            elif ctype == "histogram":

                fig = px.histogram(
                    data,
                    x=x,
                    labels={x: humanize_identifier(x)},
                )

            # --------------------------------------------------
            # PIE
            # --------------------------------------------------

            elif ctype == "pie":

                # Honor the model's selected measure. Previously this branch
                # always rendered row counts, even when the SLM requested sum(y).
                if y and y in data.columns and chart.get("aggregation") in {"sum", "mean"}:
                    counts = data.groupby(x, dropna=False)[y].agg(chart["aggregation"]).reset_index()
                    value_column = y
                else:
                    counts = data[x].value_counts(dropna=False).reset_index()
                    counts.columns = [x, "COUNT"]
                    value_column = "COUNT"
                counts = counts.copy()
                counts[x] = counts[x].map(format_category_label)
                fig = px.pie(
                    counts, names=x, values=value_column, hole=0.45,
                    labels={x: humanize_identifier(x), value_column: humanize_identifier(value_column)},
                )

            else:

                _safe_st_dataframe(
                    data.head(500),
                    width="stretch",
                    hide_index=True,
                )

                continue

            fig.update_layout(
                height=430
            )

            st.plotly_chart(
                fig,
                width="stretch",
                key=(
                    f"ai_chart_"
                    f"{state.project_name}_"
                    f"{index}"
                ),
            )

    except Exception as exc:

        st.warning(
            f"AI visualization could not be rendered: {exc}"
        )


# ==========================================================
# KPI APPROVAL
# ==========================================================

def render_kpi_preferences(
    state,
    runtime=None,
):
    """Let users pin computed KPI cards without interrupting/re-running analysis."""
    catalog = getattr(state, "kpi_catalog", None)
    if catalog is None:
        st.caption("No computed KPI catalog is available for this run.")
        return

    results_by_name = {
        str(getattr(result, "kpi_name", "")).strip().casefold(): result
        for result in (getattr(state, "kpi_execution_results", []) or [])
    }
    validated_names = {
        str(name).strip().casefold()
        for name in (getattr(getattr(state, "kpi_validation_report", None), "approved_kpis", []) or [])
    }
    eligible_kpis = []
    for kpi in (getattr(catalog, "kpis", []) or []):
        name = str(getattr(kpi, "name", "")).strip()
        result = results_by_name.get(name.casefold())
        status = str(getattr(getattr(result, "status", None), "value", getattr(result, "status", ""))).casefold()
        if (
            name and result is not None and status == "success"
            and getattr(kpi, "computable", False)
            and getattr(kpi, "status", None) != KPIStatus.REJECTED
            and (not validated_names or name.casefold() in validated_names)
            and _structured_kpi_rows(getattr(result, "value", None)) is None
        ):
            eligible_kpis.append(kpi)

    store = DashboardStore()
    saved_selection = store.load_kpi_preferences(str(state.project_name))
    recommended_portfolio = list(
        getattr(getattr(state, "kpi_scoring_artifact", None), "selected_kpis", None)
        or getattr(state, "kpi_selected_portfolio", []) or []
    )
    eligible_by_name = {str(kpi.name).strip().casefold(): str(kpi.name) for kpi in eligible_kpis}
    recommended_defaults = []
    for name in recommended_portfolio:
        actual = eligible_by_name.get(str(name).strip().casefold())
        if actual and actual not in recommended_defaults:
            recommended_defaults.append(actual)
        if len(recommended_defaults) >= 6:
            break
    if not recommended_defaults:
        recommended_defaults = [str(kpi.name) for kpi in eligible_kpis[:6]]

    if not eligible_kpis:
        st.caption("No successfully computed scalar KPI cards are available yet. Other query results remain available in Ask Your Data.")
        return

    defaults = recommended_defaults if saved_selection is None else [
        eligible_by_name[name.casefold()] for name in saved_selection if name.casefold() in eligible_by_name
    ]
    st.caption(f"{len(eligible_kpis):,} computed KPI card(s) available. The recommended set is selected by default.")
    selected_kpis = st.multiselect(
        "Metrics to show on Overview",
        options=[str(kpi.name) for kpi in eligible_kpis],
        default=defaults,
        format_func=lambda value: _kpi_display_label(state, value),
        key=f"kpi_preferences_{state.project_name}",
        help="This only changes which KPI cards are pinned. It does not rerun data analysis.",
    )
    detail_rows = []
    for kpi in eligible_kpis:
        result = results_by_name.get(str(kpi.name).strip().casefold())
        detail_rows.append({
            "Metric": _kpi_display_label(state, str(kpi.name)),
            "What it measures": getattr(kpi, "description", None) or "A measure derived from the available data.",
            "Computed result": _format_kpi_display_value(str(kpi.name), getattr(result, "value", None)),
            "Default recommendation": "Yes" if str(kpi.name).casefold() in {x.casefold() for x in recommended_defaults} else "No",
        })
    _safe_st_dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        if st.button("Save KPI cards", type="primary", key=f"save_kpi_preferences_{state.project_name}"):
            store.save_kpi_preferences(str(state.project_name), selected_kpis)
            st.success("Your Overview KPI preferences have been saved. The analysis was not rerun.")
    with right:
        if st.button("Restore recommendations", key=f"reset_kpi_preferences_{state.project_name}"):
            store.save_kpi_preferences(str(state.project_name), recommended_defaults)
            st.success("Recommended KPI cards restored.")


# ==========================================================
# SEMANTIC MODEL APPROVAL
# ==========================================================

# Semantic validation, evaluation, and governance run automatically; KPI cards are user preferences.


def render_artifacts(
    state,
):

    if state.source_profile:

        with st.expander(
            "Source Profile"
        ):

            for table in (
                state.source_profile.tables
            ):

                st.write(
                    {
                        "table": table.name,
                        "rows": table.row_count,
                        "columns": [
                            column.name
                            for column
                            in table.columns
                        ],
                    }
                )

                profile_rows = []

                for column in (
                    table.columns
                ):

                    profile_rows.append(
                        {
                            "Column": (
                                column.name
                            ),
                            "Data Type": (
                                column.data_type
                            ),
                            "Nullable": (
                                column.nullable
                            ),
                            "Null Count": (
                                column.null_count
                            ),
                            "Distinct Count": (
                                column.distinct_count
                            ),
                            "Min": (
                                column.min_value
                            ),
                            "Max": (
                                column.max_value
                            ),
                            "Average": (
                                column.avg_value
                            ),
                        }
                    )

                if profile_rows:

                    _safe_st_dataframe(
                        pd.DataFrame(
                            profile_rows
                        ),
                        width="stretch",
                    )

    if state.business_ontology:

        with st.expander(
            "Business Understanding"
        ):

            st.json(
                state.business_ontology.model_dump(
                    mode="json"
                )
            )

    if state.entity_blueprint:

        with st.expander(
            "Analytical Model"
        ):

            st.json(
                state.entity_blueprint.model_dump(
                    mode="json"
                )
            )

    if state.mart_plan:

        with st.expander(
            "CURATED Mart"
        ):

            st.json(
                state.mart_plan.model_dump(
                    mode="json"
                )
            )

    if state.kpi_catalog:

        with st.expander(
            "Generated KPI Catalog"
        ):

            st.json(
                state.kpi_catalog.model_dump(
                    mode="json"
                )
            )

    if state.semantic_model:

        with st.expander(
            "Semantic Model"
        ):

            st.json(
                state.semantic_model.model_dump(
                    mode="json"
                )
            )

    if state.evaluation_report:

        with st.expander(
            "Evaluation"
        ):

            st.json(
                state.evaluation_report.model_dump(
                    mode="json"
                )
            )

    # ======================================================
    # KPI EXECUTION RESULTS
    # ======================================================

    if state.kpi_execution_results:

        with st.expander(
            "KPI Execution Results"
        ):

            rows = []

            for execution in (
                state.kpi_execution_results
            ):

                value = execution.value

                if isinstance(
                    value,
                    (dict, list),
                ):

                    value = json.dumps(
                        value,
                        default=str,
                    )

                elif value is not None and not isinstance(
                    value,
                    (
                        str,
                        int,
                        float,
                        bool,
                    ),
                ):

                    value = str(
                        value
                    )

                rows.append(
                    {
                        "KPI": (
                            execution.kpi_name
                        ),
                        "Status": (
                            execution.status.value
                        ),
                        "Value": value,
                        "Query ID": (
                            execution.query_id
                        ),
                        "Error": (
                            execution.error_message
                        ),
                    }
                )

            _safe_st_dataframe(
                pd.DataFrame(
                    rows
                ),
                width="stretch",
                hide_index=True,
            )

    if state.errors:

        with st.expander(
            "Warnings / Errors",
            expanded=True,
        ):

            for error in state.errors:

                st.warning(
                    error
                )


# Initial experience: central upload-first AnalytixOS landing page.
# Keep the sidebar compact; upload and analysis are the primary actions in the main canvas.
if not st.session_state.runs:
    st.markdown(
        """
        <div class="axo-landing">
          <div class="axo-eyebrow"><span class="axo-live-dot"></span> AUTONOMOUS ANALYTICS WORKSPACE</div>
          <div class="axo-title">Your data has answers.<br><span class="axo-title-gradient">Let's uncover them.</span></div>
          <div class="axo-subtitle">Bring your files. AnalytixOS discovers the structure, validates relationships and metrics, and turns raw data into interactive dashboards and evidence-backed answers.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    upload_left, upload_center, upload_right = st.columns([1.25, 5.0, 1.25], gap="large")
    with upload_center:
        with st.container(border=True):
            st.markdown(
                """
                <div style="text-align:center;padding:7px 4px 4px;">
                  <div class="axo-upload-icon">⇧</div>
                  <div class="axo-upload-heading">Drop your files here</div>
                  <div class="axo-upload-copy">Start with CSV or Excel. Upload one file or a set of related datasets.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            uploaded_files = st.file_uploader(
                "Drop CSV or Excel files here, or browse", type=["csv", "xlsx"],
                accept_multiple_files=True, key="landing_uploaded_files", label_visibility="collapsed",
                help="Supported inputs: CSV and XLSX. Multiple files can be analysed together.",
            )
            if uploaded_files:
                total_bytes = sum(getattr(file, "size", 0) or 0 for file in uploaded_files)
                file_names = " · ".join(html_escape(file.name) for file in uploaded_files)
                st.markdown(
                    f"<div style='margin:6px 0 12px;padding:10px 12px;border:1px solid #24456E;border-radius:10px;background:rgba(23,56,95,.24);color:#BBD7FA;font-size:.8rem;'>"
                    f"<b style='color:#E6F2FF;'>{len(uploaded_files)} file(s) selected</b> · {total_bytes / (1024 * 1024):.2f} MB<br>"
                    f"<span style='color:#91AACA;'>{file_names}</span></div>",
                    unsafe_allow_html=True,
                )
            analyze_clicked = st.button(
                "Analyse my data  →", type="primary", width="stretch",
                disabled=not uploaded_files, key="landing_analyze_button",
            )
            st.markdown(
                "<div class='axo-file-note'>CSV · XLSX &nbsp;&nbsp;|&nbsp;&nbsp; Multiple files supported &nbsp;&nbsp;|&nbsp;&nbsp; Metrics are validated before release</div>",
                unsafe_allow_html=True,
            )
    st.markdown("<div class='axo-flow-label'>From files to business clarity</div>", unsafe_allow_html=True)
    feature_columns = st.columns(3, gap="medium")
    feature_items = [
        ("01", "Discover your data", "Profile schemas, find relationships and assess data quality."),
        ("02", "Generate trusted metrics", "Build governed KPIs and validate calculations before use."),
        ("03", "Ask. Explore. Decide.", "Explore visual insights and ask questions in plain English."),
    ]
    for column, (number, title, copy) in zip(feature_columns, feature_items):
        with column:
            with st.container(border=True):
                st.markdown(f"<div style='color:#4388FF;font-size:.70rem;font-weight:800;letter-spacing:.13em;margin-bottom:8px;'>{number} / ANALYTIXOS</div><div class='axo-feature-title'>{title}</div><div class='axo-feature-copy'>{copy}</div>", unsafe_allow_html=True)
    st.markdown("<div class='axo-footer-note'>Designed for evidence-backed decisions · Snowflake + Cortex AI · Governed SQL execution</div>", unsafe_allow_html=True)

# ==========================================================
# ANALYZE DATASET(S)
# ==========================================================

if analyze_clicked:

    if not uploaded_files:

        st.error(
            "Please upload at least one CSV or XLSX file."
        )

        st.stop()

    filenames = [
        uploaded_file.name
        for uploaded_file
        in uploaded_files
    ]

    upload_dir = None
    runtime = None

    try:
        frames = {}
        staging_root = Path(os.getenv("ANALYTIXOS_UPLOAD_STAGING_DIR", "outputs/upload_staging")).expanduser()
        staging_root.mkdir(parents=True, exist_ok=True)
        upload_dir = Path(tempfile.mkdtemp(prefix="analysis-", dir=str(staging_root)))
        paths = []
        safe_filenames = []
        for index, uploaded_file in enumerate(uploaded_files):
            safe_name = Path(uploaded_file.name).name or f"source_{index + 1}.csv"
            # Avoid overwriting same-named inputs within a multi-file upload.
            candidate_name = safe_name
            if candidate_name.casefold() in {p.name.casefold() for p in paths}:
                source_path = Path(safe_name)
                candidate_name = f"{source_path.stem}_{index + 1}{source_path.suffix}"
            file_path = upload_dir / candidate_name
            file_path.write_bytes(uploaded_file.getbuffer())
            paths.append(file_path)
            safe_filenames.append(safe_name)
            if file_path.suffix.lower() == ".csv":
                frame = pd.read_csv(file_path)
            else:
                frame = pd.read_excel(file_path)
            frame.columns = [str(c).strip().upper() for c in frame.columns]
            frames[file_path.stem] = frame

        tenant_id = os.getenv("ANALYTIXOS_TENANT_ID") or None
        task = ANALYSIS_TASKS.submit(
            paths=paths, upload_dir=upload_dir, filenames=safe_filenames, frames=frames,
            tenant_id=tenant_id, run_id=uuid.uuid4().hex,
        )
        st.session_state.active_analysis_task = task.task_id
        st.session_state.active_run_id = task.run_id
        # The worker now owns the Snowflake runtime and temporary input files.
        # The polling fragment renders progress and cancellation without blocking.
        st.rerun()

    except Exception as exc:
        if upload_dir is not None and Path(upload_dir).exists():
            shutil.rmtree(upload_dir, ignore_errors=True)
        # The Streamlit page shows a concise error, while the terminal keeps
        # the traceback so a failed live stage is attributable to its callsite.
        logger.exception(
            "analysis_workflow_failed",
            extra={"project_key": locals().get("project_key")},
        )

        # If the workflow produced a state before an unexpected exception,
        # preserve it as a reviewable project. Do not close the Snowflake
        # runtime or erase previously generated outputs just because a later
        # stage raised.
        recovered_state = getattr(runtime, "last_state", None) if runtime is not None else None
        recovered_key = getattr(recovered_state, "project_name", None) if recovered_state is not None else None
        if recovered_state is not None and recovered_key:
            st.session_state.runs[recovered_key] = {
                "runtime": runtime,
                "state": recovered_state,
                "filenames": locals().get("filenames", [recovered_key]),
                "frames": locals().get("frames", {}),
            }
            st.session_state.active_run_id = recovered_key
            st.warning(
                "The analysis stopped before every result was ready. Any results that could be safely retained remain available below."
            )
            st.rerun()

        if runtime is not None:

            try:
                runtime.close()
            except Exception:
                pass

        st.error(
            "We couldn't finish setting up this analysis. Your saved projects are still available. Please try again, and contact support if the issue continues."
        )


# ==========================================================
# ACTIVE PROJECT + WORKSPACE ROUTER
# ==========================================================

if st.session_state.runs:
    run_ids = list(st.session_state.runs.keys())
    with st.sidebar:
        selected_run_id = st.selectbox(
            "Active project", run_ids,
            index=(run_ids.index(st.session_state.get("active_run_id")) if st.session_state.get("active_run_id") in run_ids else len(run_ids) - 1),
            format_func=lambda key: " + ".join(st.session_state.runs[key].get("filenames", [key])),
            key="active_project_selector",
        )
        st.session_state.active_run_id = selected_run_id

    task_notice = st.session_state.pop("analysis_task_notice", None)
    if task_notice:
        st.info(task_notice)
    record = st.session_state.runs[selected_run_id]
    state = record["state"]
    runtime = record["runtime"]
    filenames = record.get("filenames", [selected_run_id])
    frames = record.get("frames", {})
    try:
        workflow_view = runtime.get_status(state) or {}
    except Exception:
        # Status lookup details stay in the application logs; the workspace
        # should continue rendering any already available artifacts.
        logger.exception("customer_workspace_status_lookup_failed", extra={"project": str(getattr(state, "project_name", "unknown"))})
        workflow_view = {}
    try:
        record_workspace_activity(
            state,
            database=getattr(getattr(getattr(runtime, "config", None), "snowflake", None), "database", None),
        )
    except Exception as retention_exc:
        logger.warning("retention_activity_registration_failed: %s", retention_exc)
    run_presentation = derive_run_status(state, workflow_view)
    customer_result = build_customer_result_contract(state, run_presentation)
    st.markdown(f"### {' + '.join(filenames)}")
    st.caption(f"Workspace status · {customer_result.headline}")
    header_left, header_right = st.columns([4, 1])
    with header_left:
        st.caption("Your business metrics, visual trends and AI-powered takeaways in one workspace.")
    with header_right:
        # A rerun only refreshes Streamlit's rendering. When the prior workflow
        # failed, provide a real retry action that restages the retained source
        # frames and submits a new background analysis instead of a no-op refresh.
        retry_available = not bool(run_presentation.publication_ready)
        action_label = "Retry analysis" if retry_available else "Refresh view"
        if st.button(action_label, width="stretch", type="primary" if retry_available else "secondary"):
            if retry_available:
                try:
                    retry_dir, retry_paths = stage_retry_inputs(frames, filenames)
                    tenant_id = getattr(runtime, "tenant_id", None) or os.getenv("ANALYTIXOS_TENANT_ID") or None
                    task = ANALYSIS_TASKS.submit(
                        paths=retry_paths,
                        upload_dir=retry_dir,
                        filenames=list(filenames),
                        frames=frames,
                        tenant_id=tenant_id,
                        run_id=uuid.uuid4().hex,
                    )
                    st.session_state.active_analysis_task = task.task_id
                    st.session_state.active_run_id = task.run_id
                    st.rerun()
                except Exception:
                    logger.exception("customer_workspace_retry_submit_failed", extra={"project": str(getattr(state, "project_name", "unknown"))})
                    st.error("We couldn't restart this analysis from the saved session data. Please upload the source file again and retry.")
            else:
                st.rerun()

    progress = RUN_CONTROL.snapshot(getattr(state, "correlation_id", "")) if getattr(state, "correlation_id", None) else None
    if progress and progress.get("active"):
        public_stage_labels = {
            "bootstrap": "Preparing your workspace", "ingestion": "Loading your data",
            "schema": "Understanding your data", "data_preparation": "Checking data quality",
            "prepared_quality_gate": "Validating your data", "business": "Discovering business concepts",
            "modeling": "Mapping relationships", "validation": "Validating the data model",
            "repair": "Resolving data-model issues", "mart": "Preparing analytical data",
            "mart_execution": "Preparing analytical data", "cortex_capability": "Checking AI capabilities",
            "text_intelligence": "Analyzing text fields", "kpi": "Preparing business metrics",
            "kpi_evidence": "Preparing analytical evidence", "kpi_discovery": "Discovering business metrics",
            "kpi_validation": "Validating metric definitions", "kpi_selection": "Selecting complementary metrics",
            "kpi_ready": "Draft metrics prepared", "kpi_execution": "Calculating business metrics",
            "visualization": "Preparing visualizations", "semantic": "Checking answer definitions",
            "evaluation": "Checking result quality", "product": "Preparing your workspace",
            "governance": "Finalizing your results",
        }
        stage_key = str(progress.get("stage") or "").replace("_complete", "")
        customer_stage = public_stage_labels.get(stage_key, "Preparing your results")
        st.progress(float(progress.get("progress") or 0.0), text=customer_stage)
        cancel_cols = st.columns([4, 1])
        cancel_cols[0].caption("This analysis is still running. Your workspace opens when the full workflow and publication checks finish.")
        if cancel_cols[1].button("Cancel analysis", key=f"cancel_run_{state.correlation_id}"):
            outcome = runtime.cancel_run(str(state.correlation_id))
            if outcome.get("accepted"):
                st.info("Cancellation requested. The current query will be stopped when the data service supports cancellation, and the workflow will stop at the next safe checkpoint.")
            else:
                st.caption("This analysis is no longer running.")
            st.rerun()

    pending_approval = workflow_view.get("pending_approval")
    if pending_approval and pending_approval.get("type") not in {"kpi_approval", None}:
        st.warning("This analysis needs a fresh setup before all features are available. Start a new analysis to continue.")

    callbacks = {
        "render_dashboard": render_dashboard,
        "render_nlp": render_nlp,
        "render_dashboard_studio": _render_dashboard_studio,
        "render_kpi_preferences": render_kpi_preferences,
    }

    if not run_presentation.publication_ready:
        if customer_result.status == "attention":
            st.warning(customer_result.message)
        else:
            st.info("AnalytixOS is finishing the full analysis and governance checks. Your dashboard will open once the workspace is published.")
        if customer_result.status != "attention":
            st.caption("This includes data preparation, business metrics, visualizations, AI insights, evaluation, and publication.")
        # Never expose the product navigation on an unfinished run. Intermediate
        # artifacts remain attached to the run for retry and internal diagnostics.
    elif active_workspace in {"Ask your data", "Dashboard Studio"} and state.semantic_model is None:
        st.info("Ask Your Data and Dashboard Studio are available when the published workspace includes a usable semantic model.")
    else:
        render_workspace(active_workspace, state, runtime, frames, workflow_view, callbacks)

