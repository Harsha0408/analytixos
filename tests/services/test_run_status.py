from types import SimpleNamespace

from streamlit_app.run_status import derive_run_status


def test_failed_visualization_and_evaluation_message_blocks_release():
    state = SimpleNamespace(
        workflow_status="failed",
        current_stage="evaluation",
        stage_results=[
            {"stage": "visualization", "status": "failed"},
            {"stage": "evaluation", "status": "failed"},
        ],
        evaluation_report=SimpleNamespace(evaluation_status="failed", metrics=[]),
        approvals=SimpleNamespace(kpi="approved"),
    )
    presentation = derive_run_status(state)
    assert presentation.status == "failed"
    assert presentation.publication_ready is False
    assert presentation.failed_stages == ("Visualization", "Evaluation")
    assert presentation.message == (
        "Analysis is incomplete because Visualization, Evaluation failed. "
        "Available results remain available for review. This run is not released."
    )


def test_visualization_failure_message_includes_actionable_reason_and_coverage():
    state = SimpleNamespace(
        workflow_status="failed", current_stage="visualization",
        stage_results=[{
            "stage": "visualization", "status": "failed",
            "planned": 15, "attempted": 15, "succeeded": 0,
            "failure_reason": "All chart queries failed schema validation.",
        }],
        evaluation_report=SimpleNamespace(evaluation_status="failed", metrics=[]),
        approvals=SimpleNamespace(kpi="approved"),
    )
    presentation = derive_run_status(state)
    assert "All chart queries failed schema validation" in presentation.message
    assert "15 planned charts" not in presentation.message # explicit reason is preferred
    assert "not released" in presentation.message


def test_passed_evaluation_does_not_release_incomplete_workflow():
    state = SimpleNamespace(
        workflow_status="running", current_stage="product", stage_results=[],
        evaluation_report=SimpleNamespace(evaluation_status="passed", metrics=[]),
        approvals=SimpleNamespace(kpi="approved"),
    )
    presentation = derive_run_status(state)
    assert presentation.publication_ready is False
    assert presentation.status == "incomplete"


def test_successful_run_status_does_not_carry_a_success_notification_message():
    state = SimpleNamespace(
        workflow_status="completed", current_stage="governance",
        stage_results=[{"stage": "visualization", "status": "success"}, {"stage": "evaluation", "status": "passed"}],
        evaluation_report=SimpleNamespace(evaluation_status="passed", metrics=[]),
        approvals=SimpleNamespace(kpi="not_required"),
        observability_events=[{
            "stage": "governance", "status": "success", "event": "stage_complete",
            "details": {"completed": True, "integrity": {"status": "passed"}},
        }],
    )
    presentation = derive_run_status(state, {"status": "completed", "stage": "governance"})
    assert presentation.status == "published"
    assert presentation.publication_ready is True
    assert "published" in presentation.message.lower()


def test_partial_visualization_is_exposed_when_evaluation_has_not_passed():
    state = SimpleNamespace(
        workflow_status="completed", current_stage="evaluation",
        stage_results=[{"stage": "visualization", "status": "partial"}],
        evaluation_report=SimpleNamespace(evaluation_status="failed", metrics=[]),
    )
    presentation = derive_run_status(state, {"status": "completed"})
    assert presentation.evaluation_passed is False
    assert presentation.publication_ready is False
    assert presentation.partial_stages == ("Visualization",)
    assert "Partial results are available from: Visualization" in presentation.message
    assert "not released" in presentation.label.lower()


def test_partial_outputs_block_release_even_when_evaluation_passes():
    state = SimpleNamespace(
        workflow_status="completed", current_stage="evaluation",
        stage_results=[{"stage": "visualization", "status": "partial"}],
        evaluation_report=SimpleNamespace(evaluation_status="passed", metrics=[]),
    )
    presentation = derive_run_status(state, {"status": "completed"})
    assert presentation.status == "completed_partial"
    assert presentation.publication_ready is False
    assert presentation.label == "Partial results · release blocked"
    assert "Visualization" in presentation.message


def test_evaluation_pass_without_governance_record_does_not_publish():
    state = SimpleNamespace(
        workflow_status="completed", current_stage="governance",
        stage_results=[{"stage": "evaluation", "status": "passed"}],
        evaluation_report=SimpleNamespace(evaluation_status="passed", metrics=[]),
        approvals=SimpleNamespace(kpi="not_required"), observability_events=[],
    )
    status = derive_run_status(state, {"status": "completed"})
    assert status.status == "publication_pending"
    assert status.publication_ready is False
    assert "governance publication record is missing" in status.message


def test_governance_pass_allows_evidenced_soft_partial_from_successful_fallback():
    state = SimpleNamespace(
        workflow_status="completed", current_stage="governance",
        stage_results=[{"stage": "kpi", "status": "partial"}],
        evaluation_report=SimpleNamespace(evaluation_status="passed", metrics=[]),
        observability_events=[{
            "stage": "governance", "status": "success", "event": "stage_complete",
            "details": {"completed": True, "integrity": {"status": "passed"},
                         "accepted_evidenced_partial_stages": ["kpi"]},
        }],
    )
    presentation = derive_run_status(state, {"status": "completed", "stage": "governance"})
    assert presentation.status == "published"
    assert presentation.publication_ready is True
    assert presentation.partial_stages == ("Kpi",)
