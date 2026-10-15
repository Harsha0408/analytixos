from __future__ import annotations

from html import escape

import streamlit as st

from streamlit_app.run_status import derive_run_status, value_of
from streamlit_app.views.ai_insights import render_ai_insights
from app.services.contracts.customer_result import build_customer_result_contract


def _value(obj, attr, default=None):
    return value_of(obj, attr, default)


def render_overview(state, runtime, frames, render_dashboard, render_kpi_preferences=None):
    """Render a customer-oriented executive overview without operator details."""
    status_provider = getattr(runtime, "get_status", None)
    try:
        workflow_view = status_provider(state) if callable(status_provider) else {}
    except Exception:
        # The dashboard should still render retained, verified artifacts if a
        # status lookup is temporarily unavailable. Detailed failure evidence
        # belongs in internal run logs, not the customer workspace.
        workflow_view = {}
    run_status = derive_run_status(state, workflow_view)

    # Public UI consumes a stable customer contract, never internal stage names
    # or gate/error strings from derive_run_status.
    customer_result = build_customer_result_contract(state, run_status)
    status_label = {
        "ready": "Analysis ready",
        "partial": "Results available",
        "attention": "Needs attention",
        "needs_input": "Choose metrics",
        "processing": "Preparing results",
    }.get(customer_result.status, "Results available")
    status_class = customer_result.tone if customer_result.tone in {"success", "warning", "neutral", "info"} else "neutral"

    profiles = _value(state, "raw_source_profile") or _value(state, "source_profile")
    tables = _value(profiles, "tables", []) or []
    source_rows = sum(int(_value(table, "row_count", 0) or 0) for table in tables)
    if not source_rows:
        batch = _value(state, "batch")
        source_rows = int(_value(batch, "records_received", 0) or 0)

    source_count = len(tables)
    source_label = f"{source_count:,} data source{'s' if source_count != 1 else ''}" if source_count else "Your data"
    row_label = f"{source_rows:,} rows across uploaded sources" if source_rows else "Source data connected"
    safe_status = escape(status_label)
    safe_source = escape(source_label)
    safe_rows = escape(row_label)
    st.markdown(
        f"""
        <div class="axo-overview-header">
          <div class="axo-breadcrumb">WORKSPACE <span>›</span> EXECUTIVE OVERVIEW</div>
          <div class="axo-overview-title-row">
            <div>
              <div class="axo-overview-title">Executive Overview</div>
              <div class="axo-overview-subtitle">A clear view of your key metrics, business trends, and evidence-backed AI insights.</div>
            </div>
            <div class="axo-status-chip {status_class}"><span class="axo-status-dot"></span>{safe_status}</div>
          </div>
          <div class="axo-overview-meta"><span>◈ &nbsp;{safe_source}</span><span>▦ &nbsp;{safe_rows}</span><span>✓ &nbsp; Analysis workspace</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Keep partial results useful without showing workflow stage names, gate
    # language, version numbers, or internal release diagnostics to customers.
    has_retained_artifacts = bool(
        _value(state, "kpi_execution_results", [])
        or _value(state, "visualization_execution_results", [])
        or _value(_value(state, "insight_portfolio"), "insights", [])
    )
    if customer_result.status == "partial":
        st.info("Your dashboard will open when the full analysis and publication checks finish.")
    elif customer_result.status == "attention":
        st.warning(customer_result.message)
    elif customer_result.status == "processing":
        st.caption(customer_result.message)
    elif customer_result.status == "needs_input":
        st.info(customer_result.message)

    # KPI personalization is always available after the automatic analysis run.
    # It only saves which computed cards are shown and never resumes the workflow.
    if callable(render_kpi_preferences) and _value(state, "kpi_catalog") is not None:
        with st.expander("Customize KPI cards", expanded=False):
            st.caption("Choose which computed metrics appear on this Overview. This preference does not rerun the analysis.")
            render_kpi_preferences(state, runtime)

    render_dashboard(state, pivot_frames=frames, runtime=runtime, include_diagnostics=False, include_text_insights=False)

    # Merge the old AI Insights screen into Overview so customers do not need to
    # navigate between two pages to understand performance and supporting context.
    st.divider()
    render_ai_insights(state, embedded=True)
