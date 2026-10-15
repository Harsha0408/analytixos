from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app.run_status import derive_run_status, value_of


def _value(obj, name, default=None):
    return getattr(obj, name, default) if obj is not None else default


def render_pipeline_runs(state, runtime, workflow_view):
    st.subheader("Pipeline Runs")
    st.caption("Operational trace for ingestion, normalization, modeling, Cortex, KPI generation, execution and evaluation.")
    run_status = derive_run_status(state, workflow_view)
    status = run_status.label
    stage = workflow_view.get("stage", _value(_value(state, "current_stage"), "value", "unknown"))
    a, b, c, d = st.columns(4)
    a.metric("Workflow status", str(status).replace("_", " ").title())
    b.metric("Current stage", str(stage).replace("_", " ").title())
    c.metric("Retry count", int(_value(state, "retry_count", 0) or 0))
    d.metric("Stage records", len(_value(state, "stage_results", []) or []))
    run_id = _value(state, "run_id") or _value(_value(state, "workflow_run"), "run_id")
    st.caption(f"Project: {_value(state, 'project_name', 'unknown')} · Run ID: {run_id or 'not recorded'}")

    records = _value(state, "stage_results", []) or []
    if records:
        rows = []
        for record in records:
            def field(name, default=None):
                return record.get(name, default) if isinstance(record, dict) else getattr(record, name, default)
            stage_error_items = field("errors", field("fatal", [])) or []
            rows.append({
                "Stage": str(getattr(field("stage", "unknown"), "value", field("stage", "unknown"))),
                "Status": str(getattr(field("status", field("evaluation_status", "not reported")), "value", field("status", field("evaluation_status", "not reported")))),
                "Duration (ms)": field("duration_ms"),
                "Planned": field("planned", field("visualizations_planned")),
                "Succeeded": field("succeeded", field("visualizations_succeeded")),
                "Failed": field("failed", field("visualizations_failed")),
                "Error": field("error") or "; ".join(str(x) for x in stage_error_items[:3]),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        with st.expander("Raw stage payloads", expanded=False):
            st.json(records)
    else:
        st.info("No stage records have been attached to this run yet.")

    if _value(state, "observability_events", None):
        with st.expander("Observability events", expanded=False):
            st.json(_value(state, "observability_events"))
    if _value(state, "stage_handoff_history", None):
        with st.expander("Stage handoff history", expanded=False):
            st.json(_value(state, "stage_handoff_history"))
    if _value(state, "state_debug_history", None):
        with st.expander("State debug history", expanded=False):
            st.json(_value(state, "state_debug_history"))

    kpi_results = _value(state, "kpi_execution_results", []) or []
    if kpi_results:
        st.markdown("#### KPI SQL executions")
        st.dataframe(pd.DataFrame([{"KPI": r.kpi_name, "Status": _value(r.status, "value", r.status), "Query ID": r.query_id, "Error": r.error_message} for r in kpi_results]), width="stretch", hide_index=True)
    viz_results = _value(state, "visualization_execution_results", []) or []
    if viz_results:
        st.markdown("#### Visualization SQL executions")
        st.dataframe(pd.DataFrame([{"Visualization": r.title, "Status": r.status, "Query ID": r.query_id, "Rows": len(r.rows or []), "Error": r.error} for r in viz_results]), width="stretch", hide_index=True)
    if _value(state, "errors", None):
        st.markdown("#### Workflow errors and warnings")
        for error in _value(state, "errors", []):
            st.error(str(error))
