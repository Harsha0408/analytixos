from __future__ import annotations

import pandas as pd
import streamlit as st


def _dump(obj):
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj


def render_data_model(state):
    st.subheader("Data & Model")
    st.caption("Inspect discovered sources, inferred structure, relationships and governed semantic objects.")
    raw_profile = getattr(state, "raw_source_profile", None)
    profile = getattr(state, "source_profile", None)
    tables = getattr(raw_profile, "tables", []) or getattr(profile, "tables", []) or []
    total_rows = sum(int(getattr(t, "row_count", 0) or 0) for t in tables)
    a, b, c = st.columns(3)
    a.metric("Source tables", len(tables))
    b.metric("Source rows", f"{total_rows:,}")
    c.metric("Entity candidates", len(getattr(getattr(state, "entity_blueprint", None), "entities", []) or []))

    if tables:
        rows = []
        for table in tables:
            cols = getattr(table, "columns", []) or []
            rows.append({"Source": table.name, "Rows": table.row_count, "Columns": len(cols), "Column names": ", ".join(str(getattr(col, "name", "")) for col in cols)})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    for title, attr in [
        ("Business understanding", "business_ontology"),
        ("Entity blueprint", "entity_blueprint"),
        ("Analytical model plan", "analytical_model_plan"),
        ("Physical model metadata", "physical_model_metadata"),
        ("CURATED mart plan", "mart_plan"),
        ("Semantic model", "semantic_model"),
        ("KPI catalog", "kpi_catalog"),
    ]:
        value = getattr(state, attr, None)
        if value is not None:
            with st.expander(title, expanded=(title == "Semantic model")):
                st.json(_dump(value))
    if not any(getattr(state, attr, None) is not None for attr in ("entity_blueprint", "analytical_model_plan", "mart_plan", "semantic_model", "kpi_catalog")):
        st.info("The model is not ready yet. Check Pipeline Runs for the stage where discovery or modeling stopped.")
