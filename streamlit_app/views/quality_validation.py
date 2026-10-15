from __future__ import annotations

import pandas as pd
import streamlit as st


def _status(value):
    return getattr(value, "value", value)


def render_quality_validation(state):
    st.subheader("Quality & Validation")
    st.caption("Source-grounded controls, relationship checks, KPI validation and visualization execution results.")
    prep = getattr(state, "data_preparation_report", None)
    audits = getattr(prep, "source_audit_summary", {}) or {}
    relations = getattr(prep, "relationship_audit_results", []) or []
    dq = getattr(state, "data_quality_profile", None)
    dq_clean = getattr(state, "cleaned_data_quality_profile", None)
    chosen_dq = dq_clean or dq

    if chosen_dq is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("NULL cells", f"{int(chosen_dq.total_null_cells):,}")
        m2.metric("Total cells", f"{int(chosen_dq.total_cells):,}")
        m3.metric("Exact duplicate rows", f"{int(chosen_dq.duplicate_rows):,}")
        rate = chosen_dq.total_null_cells / chosen_dq.total_cells if chosen_dq.total_cells else 0.0
        m4.metric("NULL rate", f"{rate:.1%}")

    if audits:
        st.markdown("#### Uploaded-source controls")
        rows = []
        for source, audit in audits.items():
            candidates = len((getattr(prep, "near_duplicate_candidates", {}) or {}).get(source, []))
            rows.append({"Source": source, "Rows": audit.get("rows", 0), "Columns": audit.get("columns", 0), "NULL cells": audit.get("source_null_cells", 0), "Exact duplicates": audit.get("exact_duplicate_rows", 0), "Possible near-duplicates": candidates})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        numeric_rows = [{"Source": source, **metric} for source, audit in audits.items() for metric in (audit.get("numeric_summaries", []) or [])]
        if numeric_rows:
            with st.expander("Numeric control totals", expanded=False):
                st.dataframe(pd.DataFrame(numeric_rows), width="stretch", hide_index=True)
        category_rows = []
        for source, audit in audits.items():
            for dist in (audit.get("categorical_distributions", []) or []):
                category_rows.append({"Source": source, "Column": dist.get("column"), "Distinct values": dist.get("distinct_values"), "Distribution": ", ".join(f"{x.get('value')}: {x.get('count')}" for x in dist.get("counts", []))})
        if category_rows:
            with st.expander("Categorical distributions", expanded=False):
                st.dataframe(pd.DataFrame(category_rows), width="stretch", hide_index=True)

    if relations:
        st.markdown("#### Relationships and join-grain checks")
        relation_rows = [{
            "Relationship": f"{r.get('left_table')}.{r.get('left_column')} → {r.get('right_table')}.{r.get('right_column')}",
            "Validation": r.get("validated_candidate"), "Cardinality": r.get("cardinality"),
            "Matched left": r.get("matched_left_rows"), "Matched right": r.get("matched_right_rows"),
            "Join rows": r.get("inner_join_rows"), "Fan-out risk": r.get("fanout_risk"),
        } for r in relations]
        st.dataframe(pd.DataFrame(relation_rows), width="stretch", hide_index=True)
        if any(r.get("fanout_risk") for r in relations):
            st.warning("One or more relationships can multiply rows. Aggregate each source at its own grain before combining measures.")

    prep_near = getattr(prep, "near_duplicate_candidates", {}) or {}
    near_rows = [item for items in prep_near.values() for item in items]
    if near_rows:
        with st.expander("Possible business duplicates — review only", expanded=True):
            st.warning("These are review candidates: the detector found similar records within a configured time window. They are not confirmed duplicates and have not been automatically removed.")
            st.dataframe(pd.DataFrame(near_rows), width="stretch", hide_index=True)
    st.caption(
        "Metric definitions: exact duplicate rows are identical across the compared source columns; "
        "near-duplicate candidates are similar events flagged for review; AI text-classification labels "
        "are inferred categories from narrative text. None of these, by itself, confirms a duplicated "
        "transaction or a confirmed charge duplicate. Confirmed duplicates require an explicit evidence-backed rule or review."
    )

    validation = getattr(state, "validation_report", None)
    if validation is not None:
        with st.expander("Analytical model validation", expanded=True):
            st.json(validation.model_dump(mode="json"))

    kpi_validation = getattr(state, "kpi_validation_report", None)
    if kpi_validation is not None:
        with st.expander("KPI validation report", expanded=True):
            st.json(kpi_validation.model_dump(mode="json"))

    scoring = getattr(state, "kpi_scoring_artifact", None)
    if scoring is not None:
        st.markdown("#### KPI selection quality")
        scores = list(getattr(scoring, "scores", []) or [])
        selected = {str(x).lower() for x in (getattr(scoring, "selected_kpis", []) or [])}
        score_rows = []
        for item in scores:
            score_rows.append({
                "KPI": item.kpi_name,
                "Selected": item.kpi_name.lower() in selected,
                "Overall": float(item.overall_score),
                "Relevance": float(item.business_relevance),
                "Decision impact": float(item.decision_impact),
                "Actionability": float(item.actionability),
                "Interpretability": float(item.interpretability),
            })
        if score_rows:
            frame = pd.DataFrame(score_rows)
            st.caption(
                f"Scoring mode: {getattr(scoring, 'scoring_mode', 'unknown')} · "
                f"Portfolio selection: {getattr(scoring, 'selection_mode', 'unknown')} · "
                f"{sum(1 for item in scores if item.kpi_name.lower() in selected)} selected of {len(scores)} scored KPIs"
            )
            st.dataframe(
                frame[["KPI", "Selected", "Overall"]].assign(
                    Overall=lambda data: data["Overall"].map(lambda value: f"{value:.0%}")
                ),
                width="stretch", hide_index=True,
            )
            score_vectors = {
                tuple(round(float(row[key]), 4) for key in ("Overall", "Relevance", "Decision impact", "Actionability", "Interpretability"))
                for row in score_rows
            }
            if len(score_rows) >= 3 and len(score_vectors) == 1:
                st.warning(
                    "Every KPI currently has the same score vector. AnalytixOS is showing the returned scores as-is, "
                    "but identical scores are not evidence that the KPIs are equally valuable. Inspect the scorer response/fallback before using these rankings to make decisions."
                )
            with st.expander("Score dimensions and rationale", expanded=False):
                details = {str(item.kpi_name): item for item in scores}
                for item in scores:
                    st.markdown(f"**{item.kpi_name}** · overall {float(item.overall_score):.0%}")
                    st.caption(
                        f"Relevance {float(item.business_relevance):.0%} · "
                        f"Decision impact {float(item.decision_impact):.0%} · "
                        f"Actionability {float(item.actionability):.0%} · "
                        f"Interpretability {float(item.interpretability):.0%} · "
                        f"Novelty {float(item.novelty):.0%} · "
                        f"Redundancy {float(item.redundancy):.0%} · "
                        f"Analytical coverage {float(item.analytical_coverage):.0%}"
                    )
                    st.write(str(item.rationale))
                    st.divider()
        if scoring.fallback_reason or scoring.scoring_fallback_reason:
            st.warning("KPI scoring fallback: " + "; ".join(x for x in (scoring.fallback_reason, scoring.scoring_fallback_reason) if x))

    plan = getattr(state, "visualization_plan", None)
    results = getattr(state, "visualization_execution_results", []) or []
    if plan is not None or results:
        st.markdown("#### Visualization execution")
        planned = getattr(plan, "items", []) or []
        result_by_title = {str(r.title): r for r in results}
        chart_rows = []
        for item in planned:
            r = result_by_title.get(str(item.title))
            chart_rows.append({"Visualization": item.title, "Planned type": _status(item.visualization_type), "Effective type": _status(getattr(r, "visualization_type", item.visualization_type)), "Status": _status(getattr(r, "status", "not executed")), "Quality": _status(getattr(r, "quality_status", "not checked")), "Quality reason": getattr(r, "quality_reason", None), "Rows returned": len(getattr(r, "rows", []) or []), "Query ID": getattr(r, "query_id", None), "Error": getattr(r, "error", None)})
        for r in results:
            if str(r.title) not in {str(i.title) for i in planned}:
                chart_rows.append({"Visualization": r.title, "Planned type": "(unplanned)", "Effective type": _status(r.visualization_type), "Status": _status(r.status), "Quality": _status(getattr(r, "quality_status", "not checked")), "Quality reason": getattr(r, "quality_reason", None), "Rows returned": len(r.rows or []), "Query ID": r.query_id, "Error": r.error})
        if chart_rows:
            st.dataframe(pd.DataFrame(chart_rows), width="stretch", hide_index=True)
