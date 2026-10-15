from types import SimpleNamespace

from app.services.observability.run_trace import RunTrace


def test_run_trace_prints_stage_progress_to_terminal(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "1")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "1")
    state = SimpleNamespace(
        correlation_id="trace-test-123",
        project_name="trace-test",
        workflow_status="running",
        data_scope=SimpleNamespace(dataset_ids=["orders"]),
        bronze_table_map={"orders": "TEST_DB.BRONZE.ORDERS"},
        cleaned_table_map={},
        source_profile=None,
        entity_blueprint=None,
        mart_plan=None,
        raw_dmf_quality_results=[],
        dmf_quality_results=[],
        kpi_candidates=[],
        kpi_validated_candidates=[],
        kpi_llm_shortlist=[],
        kpi_selected_portfolio=[],
        kpi_scoring_artifact=None,
        kpi_execution_results=[],
        insight_portfolio=None,
        visualization_plan=None,
        visualization_execution_results=[],
        semantic_model=None,
        evaluation_report=None,
        product_definition=None,
        errors=[],
        observability_events=[],
        cleaning_lineage=[],
    )

    RunTrace(tmp_path).emit(state, stage="normalization", status="running", event="stage_start")
    captured = capsys.readouterr()
    assert "[workflow run=trace-test-123] normalization stage_start status=running" in captured.out
    assert "bronze=1" in captured.out


def test_run_trace_includes_kpi_selection_fallback_mode(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "0")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "1")
    state = SimpleNamespace(
        correlation_id="kpi-fallback-trace",
        project_name="trace-test",
        workflow_status="running",
        data_scope=SimpleNamespace(dataset_ids=["dataset"]),
        bronze_table_map={}, cleaned_table_map={}, source_profile=None, entity_blueprint=None,
        mart_plan=None, raw_dmf_quality_results=[], dmf_quality_results=[], kpi_candidates=[],
        kpi_validated_candidates=["metric"], kpi_llm_shortlist=[], kpi_selected_portfolio=["metric"],
        kpi_scoring_artifact=SimpleNamespace(
            selection_mode="deterministic_validated_pool", fallback_reason="LLM shortlist empty", scoring_mode="deterministic"
        ),
        kpi_execution_results=[], insight_portfolio=None, visualization_plan=None,
        visualization_execution_results=[], semantic_model=None, evaluation_report=None,
        product_definition=None, errors=[], observability_events=[], cleaning_lineage=[],
    )

    RunTrace(tmp_path).emit(state, stage="kpi", status="success", event="stage_complete")
    captured = capsys.readouterr()
    assert "kpi_mode=deterministic_validated_pool" in captured.out
    assert "kpi_fallback=True" in captured.out
    assert "score_mode=deterministic" in captured.out


def test_run_trace_snapshot_distinguishes_recommendations_from_approved_kpis(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.services.observability.run_trace import RunTrace

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "0")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    state = SimpleNamespace(
        correlation_id="kpi-count-clarity",
        project_name="trace-test",
        workflow_status="running",
        data_scope=SimpleNamespace(dataset_ids=[]),
        bronze_table_map={}, cleaned_table_map={}, source_profile=None, entity_blueprint=None,
        mart_plan=None, raw_dmf_quality_results=[], dmf_quality_results=[], kpi_candidates=[],
        kpi_validated_candidates=["A", "B", "C"], kpi_llm_shortlist=["A", "B"],
        kpi_scoring_artifact=SimpleNamespace(selected_kpis=["A", "B"], selection_mode="test"),
        kpi_selected_portfolio=["A", "B", "C"], approvals=SimpleNamespace(kpi="approved"),
        kpi_execution_results=[], insight_portfolio=None, visualization_plan=None,
        visualization_execution_results=[], semantic_model=None, evaluation_report=None,
        product_definition=None, errors=[], observability_events=[], cleaning_lineage=[],
        data_quality_profile=None, data_preparation_report=None, text_intelligence_report=None,
    )
    snapshot = RunTrace(tmp_path).snapshot(state)
    assert snapshot["kpi_llm_shortlist"] == 2
    assert snapshot["kpi_recommended"] == 2
    assert snapshot["kpi_approved"] == 3
    assert snapshot["kpi_portfolio_current"] == 3


def test_run_trace_inspector_reports_partial_failed_and_upstream_blocked_stages(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    events = [
        {"timestamp": "2026-10-11T10:00:00+00:00", "stage": "visualization", "event": "stage_start", "status": "running", "snapshot": {}},
        {"timestamp": "2026-10-11T10:00:01+00:00", "stage": "visualization", "event": "stage_complete", "status": "partial", "details": {"planned": 15, "attempted": 15, "succeeded": 1, "failed": 14, "failure_details": []}, "snapshot": {}},
        {"timestamp": "2026-10-11T10:00:01.100000+00:00", "stage": "semantic", "event": "stage_start", "status": "running", "snapshot": {}},
        {"timestamp": "2026-10-11T10:00:01.200000+00:00", "stage": "semantic", "event": "stage_complete", "status": "success", "snapshot": {}},
        {"timestamp": "2026-10-11T10:00:01.201000+00:00", "stage": "semantic", "event": "stage_complete", "status": "success", "snapshot": {}},
        {"timestamp": "2026-10-11T10:00:02+00:00", "stage": "evaluation", "event": "stage_start", "status": "running", "snapshot": {}},
        {"timestamp": "2026-10-11T10:00:03+00:00", "stage": "evaluation", "event": "evaluation_gate_failed", "status": "failed", "error": "coverage low", "details": {"failed_metrics": [{"metric_name": "visualization_execution_coverage", "score": 0.066, "threshold": 0.5}]}, "snapshot": {}},
    ]
    trace_path = tmp_path / "trace-demo.jsonl"
    trace_path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    script = Path(__file__).resolve().parents[2] / "scripts" / "show_run_trace.py"
    result = subprocess.run(
        [sys.executable, str(script), "trace-demo", "--trace-dir", str(tmp_path)],
        text=True, capture_output=True, check=False,
    )
    assert result.returncode == 1
    import re
    assert re.search(r"^\s+visualization\s+partial$", result.stdout, flags=re.MULTILINE)
    assert re.search(r"^\s+evaluation\s+failed$", result.stdout, flags=re.MULTILINE)
    assert re.search(r"^\s+product\s+not_run_upstream_blocked$", result.stdout, flags=re.MULTILINE)
    assert re.search(r"^\s+governance\s+not_run_upstream_blocked$", result.stdout, flags=re.MULTILINE)
    assert "missing_expected" not in result.stdout
    assert "CLOSE DUPLICATE TERMINAL EVENTS" in result.stdout
    assert "semantic:stage_complete" in result.stdout


def test_run_trace_snapshot_carries_normalization_phase_timings(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "0")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    state = SimpleNamespace(
        correlation_id="normalization-phase-trace", project_name="trace-test", workflow_status="running",
        data_scope=SimpleNamespace(dataset_ids=["large-data"]), bronze_table_map={}, cleaned_table_map={},
        source_profile=None, entity_blueprint=None, mart_plan=None, raw_dmf_quality_results=[],
        dmf_quality_results=[], kpi_candidates=[], kpi_validated_candidates=[], kpi_llm_shortlist=[],
        kpi_selected_portfolio=[], kpi_scoring_artifact=None, kpi_execution_results=[], insight_portfolio=None,
        visualization_plan=None, visualization_execution_results=[], semantic_model=None, evaluation_report=None,
        product_definition=None, errors=[], observability_events=[], cleaning_lineage=[],
        stage_results=[{"stage": "normalization", "phase_timings_ms": {
            "raw_bronze_quality_scan_ms": 1250.0, "local_preparation_and_key_inference_ms": 900.0,
        }}],
        dataset_outcomes={"large-data": {"preparation_duration_ms": 875.5}},
    )
    snapshot = RunTrace(tmp_path).snapshot(state)
    assert snapshot["normalization_phase_timings_ms"]["raw_bronze_quality_scan_ms"] == 1250.0
    assert snapshot["normalization_dataset_durations_ms"]["large-data"] == 875.5


def test_run_trace_writes_per_run_events_lineage_snapshots_and_artifacts(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "1")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    monkeypatch.setenv("PLATFORM_RUNS_DIR", str(tmp_path / "runs"))
    state = SimpleNamespace(
        correlation_id="lineage-test-001", project_name="test-project", workflow_status="running",
        data_scope=SimpleNamespace(dataset_ids=["source-a", "source-b"]), bronze_table_map={"a": "DB.BRONZE.A"},
        cleaned_table_map={}, source_profile=None, entity_blueprint=None, mart_plan=None,
        raw_dmf_quality_results=[], dmf_quality_results=[], kpi_candidates=[{"name": "metric_a"}],
        kpi_validated_candidates=[], kpi_llm_shortlist=[], kpi_selected_portfolio=[], kpi_scoring_artifact=None,
        kpi_execution_results=[], insight_portfolio=None, visualization_plan=None, visualization_execution_results=[],
        semantic_model=None, evaluation_report=None, product_definition=None, errors=[], observability_events=[],
        cleaning_lineage=[{"source": "source-a", "target": "bronze-a"}], trace_sequence=0,
    )
    trace = RunTrace(tmp_path / "observability")
    artifact = trace.write_artifact(state, "kpi/candidates.json", [{"name": "metric_a", "formula": "COUNT(fact.id)"}])
    trace.emit(state, stage="kpi", status="running", event="kpi_candidates_discovered", details={
        "inputs": [{"artifact": "analytical_evidence", "sha256": "abc"}],
        "outputs": [artifact], "candidate_count": 1,
    })
    trace.emit(state, stage="kpi", status="failed", event="stage_failed", error="synthetic test error", details={
        "inputs": [{"artifact": "kpi/candidates.json"}],
    })

    run_root = tmp_path / "runs" / "lineage-test-001"
    assert (run_root / "run.json").exists()
    assert (run_root / "events.jsonl").exists()
    assert (run_root / "lineage.jsonl").exists()
    assert (run_root / "state_snapshots.jsonl").exists()
    assert (run_root / "errors.jsonl").exists()
    assert (run_root / "artifacts" / "kpi" / "candidates.json").exists()
    records = [json.loads(line) for line in (run_root / "events.jsonl").read_text().splitlines()]
    assert [record["sequence"] for record in records] == [1, 2]
    assert len({record["event_id"] for record in records}) == 2
    manifest = json.loads((run_root / "run.json").read_text())
    assert manifest["event_count"] == 2
    assert manifest["status"] == "failed"
    assert artifact["sha256"] and artifact["size_bytes"] > 0


def test_run_trace_snapshot_keeps_compacted_artifact_counts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "0")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    state = SimpleNamespace(
        correlation_id="compacted-counts", project_name="trace-test", workflow_status="running",
        data_scope=SimpleNamespace(dataset_ids=["a", "b", "c"]), bronze_table_map={"a": "A", "b": "B", "c": "C"},
        cleaned_table_map={}, source_profile=None, raw_source_profile=None, entity_blueprint=None, mart_plan=None,
        raw_dmf_quality_results=[], dmf_quality_results=[], kpi_candidates=[], kpi_validated_candidates=[],
        kpi_llm_shortlist=[], kpi_selected_portfolio=[], kpi_scoring_artifact=None, kpi_execution_results=[],
        insight_portfolio=None, visualization_plan=None, visualization_execution_results=[], semantic_model=None,
        evaluation_report=None, product_definition=None, errors=[], observability_events=[], cleaning_lineage=[],
        state_artifact_refs={
            "dmf_quality_results": {"item_count": 9, "size_bytes": 100, "sha256": "x", "summary": {}},
            "kpi_candidates": {"item_count": 12, "size_bytes": 200, "sha256": "y", "summary": {}},
        },
    )
    snapshot = RunTrace(tmp_path).snapshot(state)
    assert snapshot["dmf_checks"] == 9
    assert snapshot["kpi_candidates"] == 12


def test_run_trace_derives_stage_input_output_lineage_from_state(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from app.services.observability.run_trace import RunTrace

    monkeypatch.setenv("PLATFORM_TRACE_ENABLED", "1")
    monkeypatch.setenv("PLATFORM_TRACE_CONSOLE", "0")
    monkeypatch.setenv("PLATFORM_RUNS_DIR", str(tmp_path / "runs"))
    state = SimpleNamespace(
        correlation_id="auto-stage-lineage", project_name="trace-test", workflow_status="running",
        data_scope=SimpleNamespace(dataset_ids=["upload-a", "upload-b"]),
        bronze_table_map={"upload-a": "DB.BRONZE.A", "upload-b": "DB.BRONZE.B"},
        cleaned_table_map={}, source_profile=None, raw_source_profile=None, entity_blueprint=None, mart_plan=None,
        raw_dmf_quality_results=[], dmf_quality_results=[], kpi_candidates=[], kpi_validated_candidates=[],
        kpi_llm_shortlist=[], kpi_selected_portfolio=[], kpi_scoring_artifact=None, kpi_execution_results=[],
        insight_portfolio=None, visualization_plan=None, visualization_execution_results=[], semantic_model=None,
        evaluation_report=None, product_definition=None, errors=[], observability_events=[], cleaning_lineage=[],
        state_artifact_refs={}, trace_sequence=0,
    )
    RunTrace(tmp_path / "observability").emit(state, stage="ingestion", status="success", event="stage_complete")
    lineage_path = tmp_path / "runs" / "auto-stage-lineage" / "lineage.jsonl"
    lineage = json.loads(lineage_path.read_text(encoding="utf-8").splitlines()[0])["lineage"]
    inputs = {item["artifact"]: item for item in lineage["inputs"]}
    outputs = {item["artifact"]: item for item in lineage["outputs"]}
    assert inputs["data_scope"]["present"] is True
    assert inputs["data_scope"]["item_count"] == 2
    assert outputs["bronze_table_map"]["present"] is True
    assert outputs["bronze_table_map"]["item_count"] == 2
    assert outputs["batch"]["present"] is False
