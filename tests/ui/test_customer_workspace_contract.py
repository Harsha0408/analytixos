from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def test_customer_navigation_excludes_engineering_and_separate_ai_insights():
    source = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert 'for page in ["Overview", "Ask your data", "Dashboard Studio"]' in source
    assert "ENGINEERING</div>" not in source
    assert 'for page in ["Data & Model", "Quality & Validation", "Pipeline Runs", "Release Readiness"]' not in source
    assert 'for page in ["Overview", "Ask your data", "Dashboard Studio", "AI Insights"]' not in source

def test_overview_embeds_ai_insights_and_customer_copy_avoids_engineering_workspace():
    overview = (ROOT / "streamlit_app" / "views" / "overview.py").read_text()
    workspace = (ROOT / "streamlit_app" / "workspace_ui.py").read_text()
    assert "render_ai_insights(state, embedded=True)" in overview
    assert "Engineering workspace" not in overview
    assert 'WORKSPACES = ["Overview", "Ask your data", "Dashboard Studio"]' in workspace


def test_overview_renders_the_full_chart_collection_without_a_hidden_more_charts_expander():
    dashboard = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert "for index, result in enumerate(visualization_results)" in dashboard
    assert 'with st.expander(f"Explore {len(additional_visualizations):,} more charts"' not in dashboard

def test_ai_insights_support_bar_and_donut_distribution_charts():
    insights = (ROOT / "streamlit_app" / "views" / "ai_insights.py").read_text()
    assert "px.bar" in insights
    assert "px.pie" in insights
    assert "render_ai_insights(state, embedded=True)" in (ROOT / "streamlit_app" / "views" / "overview.py").read_text()

def test_customer_queries_and_dashboard_studio_do_not_render_raw_sql_diagnostics():
    app = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert 'with st.expander("Generated SQL"' not in app
    assert 'Inspect generated SQL and query diagnostics' not in app
    assert 'with st.expander("SQL execution diagnostics"' not in app
    assert 'View analysis evidence' not in app
    assert 'customer_natural_language_query_failed' in app
    assert 'with st.expander(f"View query results' in app
    assert 'with st.expander("View SQL"' in app
    assert "The governed query returned" not in app


def test_customer_ui_gates_all_workspace_pages_until_publication():
    app = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert "retry_available = not bool(run_presentation.publication_ready)" in app
    assert '"Open metric selection"' not in app
    assert "if not run_presentation.publication_ready:" in app
