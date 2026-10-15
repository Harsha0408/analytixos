from __future__ import annotations

import pandas as pd
import streamlit as st

from streamlit_app.chart_quality import format_category_label
from streamlit_app.response_format import normalize_markdown_response


def _business_label(value: str) -> str:
    """Present physical source/column names as readable business labels."""
    text = str(value or "Data")
    text = text.replace("\\", "/").rsplit("/", 1)[-1]
    if "." in text and text.rsplit(".", 1)[-1].lower() in {"csv", "xlsx", "xls", "parquet", "json"}:
        text = text.rsplit(".", 1)[0]
    text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.split()).title()


def _render_distribution(frame: pd.DataFrame, category_col: str, value_col: str, key: str, limit: int = 14):
    """Render a distribution with a comparison chart and a donut when suitable."""
    if frame.empty or category_col not in frame or value_col not in frame:
        return
    display = frame.copy()
    display["_label"] = display[category_col].map(format_category_label)
    display["_value"] = pd.to_numeric(display[value_col], errors="coerce")
    display = display.dropna(subset=["_value"])
    display = display.loc[display["_value"] >= 0]
    if display.empty:
        return
    display = display.sort_values("_value", ascending=True)
    total = len(display)
    chart_data = display.tail(limit) if total > limit else display
    if total > limit:
        st.caption(f"Showing the {limit} largest categories; the underlying distribution remains available below.")

    try:
        import plotly.express as px
        pie_is_useful = 2 <= len(display) <= 4 and float(display["_value"].sum()) > 0
        if pie_is_useful:
            col_bar, col_pie = st.columns([1.25, 1])
            bar_target, pie_target = col_bar, col_pie
        else:
            # Use the full width for larger distributions; do not leave an empty
            # second panel filled with backend/planning commentary.
            bar_target, pie_target = st.container(), None
        with bar_target:
            figure = px.bar(chart_data, x="_value", y="_label", orientation="h", color_discrete_sequence=["#4388FF"])
            figure.update_layout(template="plotly_dark", height=max(260, min(480, 34 * len(chart_data) + 85)),
                margin=dict(l=10, r=16, t=14, b=22), showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, system-ui, sans-serif", size=12, color="#C7D6EB"))
            figure.update_xaxes(title=None, showgrid=True, gridcolor="#253650", zeroline=False, automargin=True)
            figure.update_yaxes(title=None, showgrid=False, automargin=True)
            st.plotly_chart(figure, width="stretch", key=f"{key}_bar")
        if pie_is_useful and pie_target is not None:
            with pie_target:
                pie_data = display.sort_values("_value", ascending=False).head(4)
                donut = px.pie(pie_data, names="_label", values="_value", hole=0.60,
                    color_discrete_sequence=["#4388FF", "#43C9F5", "#8B7CFF", "#60A5FA"])
                donut.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter, system-ui, sans-serif", size=11, color="#C7D6EB"),
                    showlegend=False, uniformtext_minsize=10, uniformtext_mode="hide")
                # Percentages only inside slices; category names stay in the
                # readable bar/table so labels never collide with slice indexes.
                donut.update_traces(textposition="inside", textinfo="percent", insidetextorientation="radial",
                    textfont_size=11, hovertemplate="%{label}<br>%{value:,.0f} records<br>%{percent}<extra></extra>")
                st.plotly_chart(donut, width="stretch", key=f"{key}_donut")
    except Exception:
        st.bar_chart(chart_data.set_index("_label")["_value"], horizontal=True)


def render_ai_insights(state, embedded: bool = False):
    """Render evidence-backed findings and text intelligence for the business user."""
    st.subheader("AI insights" if embedded else "AI Insights")
    if not embedded:
        st.caption("Understand the patterns behind your business metrics.")

    portfolio = getattr(state, "insight_portfolio", None)
    insights = getattr(portfolio, "insights", []) or []
    if insights:
        st.markdown("#### What stands out")
        insight_columns = st.columns(2)
        for idx, item in enumerate(insights[:6]):
            with insight_columns[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{normalize_markdown_response(item.title)}**")
                    st.markdown(normalize_markdown_response(item.statement))
                    if item.supporting_kpis:
                        st.caption("Based on: " + " · ".join(item.supporting_kpis[:4]))
    else:
        st.caption("Evidence-backed takeaways will appear when enough validated results are available.")

    report = getattr(state, "text_intelligence_report", None)
    if report is None:
        return

    fields_with_results = [
        result for result in (getattr(report, "fields", []) or [])
        if getattr(result, "classification_distribution", None) or getattr(result, "sentiment_distribution", None)
    ]
    if not fields_with_results:
        if getattr(report, "fields_detected", 0):
            st.caption("Text was detected, but no reliable category or sentiment distribution was available for display.")
        return

    st.markdown("#### Customer voice and text patterns")
    st.caption("AI-assisted categories and sentiment summarize the text found in your data. These are interpretations, not proof that a transaction or event occurred.")
    for idx, result in enumerate(fields_with_results):
        label = f"{_business_label(result.source_table)} · {_business_label(result.source_column)}"
        with st.container(border=True):
            st.markdown(f"**{label}**")
            if result.classification_distribution:
                frame = pd.DataFrame([{"Category": x.category, "Records": x.record_count} for x in result.classification_distribution])
                st.markdown("**Category distribution**")
                _render_distribution(frame, "Category", "Records", f"ai_insight_class_{state.project_name}_{idx}")
                with st.expander("View category counts", expanded=False):
                    st.dataframe(frame, width="stretch", hide_index=True)
            if result.sentiment_distribution:
                sentiment = pd.DataFrame([{"Sentiment": str(k).title(), "Records": v} for k, v in result.sentiment_distribution.items()])
                st.markdown("**Sentiment mix**")
                _render_distribution(sentiment, "Sentiment", "Records", f"ai_insight_sentiment_{state.project_name}_{idx}")
            if result.average_sentiment is not None:
                st.metric("Average sentiment score", f"{result.average_sentiment:.2f}")
            if result.sampled:
                st.caption(f"Based on a representative sample of up to {int(result.sample_limit):,} records.")
            # Internal warning details remain in run logs; avoid exposing backend
            # diagnostics or raw model messages in the customer-facing Overview.

    text_kpis = []
    for execution in (getattr(state, "kpi_execution_results", []) or []):
        if getattr(getattr(execution, "status", None), "value", getattr(execution, "status", "")) != "success":
            continue
        value = getattr(execution, "value", None)
        if isinstance(value, list) and value and all(isinstance(row, dict) and len(row) == 1 for row in value):
            text_kpis.append((execution.kpi_name, value))
    if text_kpis:
        st.markdown("#### Additional AI results")
        for name, value in text_kpis:
            with st.expander(name.replace("_", " ").title(), expanded=False):
                st.dataframe(pd.DataFrame(value), width="stretch", hide_index=True)
