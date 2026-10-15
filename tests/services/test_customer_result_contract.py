from types import SimpleNamespace

from app.services.contracts.customer_result import build_customer_result_contract


def _run_status(**overrides):
    values = {
        "status": "completed_partial", "workflow_failed": False,
        "publication_ready": False, "pending_approval": False,
        "partial_stages": ("kpi",),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_partial_outputs_use_customer_language_without_stage_or_gate_details():
    state = SimpleNamespace(
        kpi_execution_results=[SimpleNamespace(status="success")],
        visualization_execution_results=[], insight_portfolio=None, semantic_model=None,
    )
    contract = build_customer_result_contract(state, _run_status())
    assert contract.status == "attention"
    assert contract.can_explore is False
    assert contract.can_share is False
    assert "partial outputs" in contract.message
    rendered = repr(contract.to_dict()).casefold()
    assert "kpi" not in rendered
    assert "stage" not in rendered
    assert "release blocked" not in rendered


def test_ready_contract_has_no_internal_diagnostics():
    state = SimpleNamespace(kpi_execution_results=[], visualization_execution_results=[], insight_portfolio=None, semantic_model=None)
    contract = build_customer_result_contract(state, _run_status(status="published", publication_ready=True, partial_stages=()))
    assert contract.status == "ready"
    assert contract.can_share is True
    assert contract.suggested_action == "Explore your results"


def test_legacy_kpi_checkpoint_requires_a_fresh_analysis():
    state = SimpleNamespace(kpi_execution_results=[], visualization_execution_results=[], insight_portfolio=None, semantic_model=None)
    contract = build_customer_result_contract(state, _run_status(status="waiting_for_approval", pending_approval=True, partial_stages=()))
    assert contract.status == "attention"
    assert contract.can_explore is False
    assert contract.suggested_action == "Try analysis again"
    assert "fresh analysis" in contract.message


def test_failed_run_suggests_retry_not_a_refresh_that_does_not_rerun():
    state = SimpleNamespace(kpi_execution_results=[], visualization_execution_results=[], insight_portfolio=None, semantic_model=None)
    contract = build_customer_result_contract(
        state,
        _run_status(status="failed", workflow_failed=True, publication_ready=False, partial_stages=()),
    )
    assert contract.status == "attention"
    assert contract.suggested_action == "Try analysis again"
    assert "Retry the analysis" in contract.message
    assert "refresh the workspace" not in contract.message.casefold()



def test_published_workspace_with_pending_personalization_is_ready_and_shareable():
    state = SimpleNamespace(
        kpi_execution_results=[SimpleNamespace(status="success")],
        visualization_execution_results=[], insight_portfolio=None, semantic_model=None,
    )
    contract = build_customer_result_contract(
        state,
        _run_status(
            status="published_waiting_for_personalization", publication_ready=True,
            pending_approval=True, partial_stages=(),
        ),
    )
    assert contract.status == "ready"
    assert contract.can_explore is True
    assert contract.can_share is True
    assert contract.suggested_action == "Customize your KPIs"
    assert "published" in contract.message.lower()
