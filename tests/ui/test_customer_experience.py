from pathlib import Path


def test_customer_overview_hides_build_markers_and_internal_workflow_details():
    source = Path("streamlit_app/views/overview.py").read_text(encoding="utf-8")
    assert "Current app build:" not in source
    assert "RELEASE_VERSION" not in source
    assert "recorded_run_release_version" not in source
    assert "run_status.message" not in source
    assert "Your dashboard will open when the full analysis and publication checks finish." in source
    assert "Executive Overview" in source


def test_dashboard_studio_has_customer_guidance_and_schema_grounded_examples():
    source = Path("streamlit_app/pilot_app.py").read_text(encoding="utf-8")
    assert "Start with the question you want answered" in source
    assert "suggest_schema_questions(state)" in source
    assert "Create preview" in source
    assert "How to get the best result" in source
    assert "Add another metric" in source
    assert "governed SQL path" not in source
    assert "View analysis evidence" not in source
    assert "Running the query and preparing your answer" in source
    assert "SQL, lineage and result details" not in source


def test_unrenderable_chart_results_keep_current_run_aggregate_evidence_available():
    source = Path("streamlit_app/pilot_app.py").read_text(encoding="utf-8")
    assert 'Review results that could not be charted' in source
    assert 'getattr(result, "run_id", None) == current_run_id' in source
    assert 'The returned values are preserved for review.' in source


def test_customer_workspace_is_hidden_until_governance_publication_passes():
    source = Path("streamlit_app/pilot_app.py").read_text(encoding="utf-8")
    assert "if not run_presentation.publication_ready:" in source
    gate = source.index("if not run_presentation.publication_ready:")
    render = source.index("render_workspace(active_workspace, state, runtime, frames, workflow_view, callbacks)")
    assert gate < render
    assert "Your dashboard will open once the workspace is published" in source
