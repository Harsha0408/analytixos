from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_customer_navigation_contains_only_business_workspaces():
    source = (ROOT / "streamlit_app" / "workspace_ui.py").read_text()
    assert 'WORKSPACES = ["Overview", "Ask your data", "Dashboard Studio"]' in source
    assert '"AI Insights"' not in source.split("def render_workspace", 1)[0]
    assert '"Data & Model"' not in source
    assert '"Quality & Validation"' not in source
    assert '"Pipeline Runs"' not in source
    assert '"Release Readiness"' not in source
    assert "render_workspace" in source


def test_dashboard_studio_is_routed_separately_from_overview():
    source = (ROOT / "streamlit_app" / "workspace_ui.py").read_text()
    assert 'if workspace == "Overview"' in source
    assert 'elif workspace == "Dashboard Studio"' in source
    overview = (ROOT / "streamlit_app" / "views" / "overview.py").read_text()
    assert "render_dashboard(state" in overview
    assert "render_dashboard_studio" not in overview


def test_dashboard_diagnostics_are_opt_in():
    source = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert "include_diagnostics=False" in source
    assert "if include_diagnostics:" in source


def test_release_readiness_uses_metric_thresholds_from_report_and_warns_on_old_reports():
    source = (ROOT / "streamlit_app" / "views" / "release_readiness.py").read_text()
    assert '"KPI_SELECTION_QUALITY_THRESHOLD", "0.50"' in source
    assert '"VISUALIZATION_EXECUTION_COVERAGE_THRESHOLD", "0.50"' in source
    assert "stale_metrics" in source
    assert "historical scores are not rewritten in the UI" in source
