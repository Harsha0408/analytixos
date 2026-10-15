from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from streamlit_app.run_status import derive_run_status, value_of


def render_release_readiness(state, workflow_view=None):
    st.subheader("Release Readiness")
    st.caption("System checks, execution integrity and publication blockers. KPI card preferences are optional and can be changed from Overview without rerunning analysis.")
    report = getattr(state, "evaluation_report", None)
    run_status = derive_run_status(state, workflow_view)
    # Success is represented by the evaluation score/table below. Avoid a
    # separate green notification that duplicates the header and release metrics.
    if run_status.tone == "error":
        st.error(run_status.message)
    elif run_status.tone == "warning":
        st.warning(run_status.message)

    if report is None:
        st.info("No evaluation report is available yet. The workflow status above remains authoritative; complete or repair the run before publishing.")
        return

    configured_thresholds = {
        "kpi_selection_quality": float(os.getenv("KPI_SELECTION_QUALITY_THRESHOLD", "0.50")),
        "visualization_execution_coverage": float(os.getenv("VISUALIZATION_EXECUTION_COVERAGE_THRESHOLD", "0.50")),
    }
    stale_metrics = [
        metric.metric_name for metric in report.metrics
        if metric.metric_name in configured_thresholds
        and abs(float(metric.threshold) - configured_thresholds[metric.metric_name]) > 1e-9
    ]
    if stale_metrics:
        st.warning(
            "This evaluation report was generated with earlier threshold settings for: "
            + ", ".join(name.replace("_", " ") for name in stale_metrics)
            + ". Re-run the analysis to recalculate the report; historical scores are not rewritten in the UI."
        )

    stage_results = getattr(state, "stage_results", []) or []
    failed_stages = list(run_status.failed_stages)
    workflow_failed = run_status.workflow_failed
    passed = run_status.evaluation_passed
    if workflow_failed and passed:
        st.warning("A later workflow/integrity failure is blocking release. Review the exact stage error below; a passing score cannot override a failed governance gate.")
        workflow_errors = [str(error) for error in (getattr(state, "errors", []) or []) if str(error).strip()]
        failed_stage_records = [
            item for item in (getattr(state, "stage_results", []) or [])
            if isinstance(item, dict) and str(item.get("status", "")).lower() in {"failed", "error", "stage_failed"}
        ]
        if workflow_errors or failed_stage_records:
            with st.expander("Governance and workflow diagnostics", expanded=True):
                for error in workflow_errors[-10:]:
                    st.error(error)
                if failed_stage_records:
                    st.dataframe(pd.DataFrame(failed_stage_records), width="stretch", hide_index=True)
    a, b = st.columns(2)
    a.metric("Overall evaluation", f"{report.overall_score:.0%}")
    a.progress(max(0.0, min(1.0, float(report.overall_score))))
    b.metric("Passed checks", f"{sum(1 for x in report.metrics if str(getattr(x.status, 'value', x.status)).lower() == 'passed')} / {len(report.metrics)}")

    rows = []
    for metric in report.metrics:
        metric_passed = str(getattr(metric.status, "value", metric.status)).lower() == "passed"
        rows.append({
            "Check": metric.metric_name.replace("_", " ").title(),
            "Score": f"{metric.score:.0%}",
            "Required": f"{metric.threshold:.0%}",
            "Status": "PASS" if metric_passed else "BLOCKED",
            "Gap": f"{max(0.0, metric.threshold - metric.score):.0%}",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    failed = [m for m in report.metrics if str(getattr(m.status, "value", m.status)).lower() != "passed"]
    if failed:
        st.markdown("#### Required fixes")
        for metric in failed:
            with st.container(border=True):
                st.markdown(f"**{metric.metric_name.replace('_', ' ').title()}**")
                st.write(f"Current score: **{metric.score:.0%}** · Required: **{metric.threshold:.0%}**")
                if metric.metric_name == "kpi_selection_quality":
                    st.write("Review individual KPI relevance, actionability, redundancy and scoring rationale in **Quality & Validation**. Do not lower score values to make the gate pass.")
                elif metric.metric_name == "visualization_execution_coverage":
                    st.write("Open **Quality & Validation** and **Pipeline Runs** to identify planned charts that failed SQL execution or returned no usable data.")
                elif metric.metric_name == "kpi_execution_success":
                    st.write("Inspect failed KPI SQL executions and their query IDs in Pipeline Runs.")
                elif metric.metric_name == "model_validation":
                    st.write("Review model validation failures and relationship/grain risks in Quality & Validation.")
                else:
                    st.write("Inspect the relevant quality, semantic or workflow evidence in the Engineering workspace.")
