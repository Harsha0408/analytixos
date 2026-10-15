from pathlib import Path

import pytest

from app.services.tenant_identity import namespace_physical_name, resolve_tenant_id


def test_tenant_resolver_requires_trusted_identity_in_production(monkeypatch):
    monkeypatch.setenv("ANALYTIXOS_ENV", "production")
    monkeypatch.delenv("ANALYTIXOS_TENANT_ID", raising=False)
    with pytest.raises(RuntimeError, match="trusted tenant identity"):
        resolve_tenant_id()
    assert resolve_tenant_id("customer-123") == "customer-123"


def test_tenant_resolver_rejects_path_injection(monkeypatch):
    monkeypatch.setenv("ANALYTIXOS_ENV", "development")
    with pytest.raises(ValueError, match="without path separators"):
        resolve_tenant_id("../../other-tenant")


def test_same_filename_gets_distinct_physical_table_per_project():
    raw_name = "transactions"
    request_a = namespace_physical_name(raw_name, "tenant-a_project-a")
    request_b = namespace_physical_name(raw_name, "tenant-b_project-b")
    assert request_a != request_b
    assert "TENANT_A_PROJECT_A" in request_a
    assert "TENANT_B_PROJECT_B" in request_b



def test_initial_upload_request_does_not_require_business_key(tmp_path):
    pytest.importorskip("langgraph.checkpoint.sqlite")
    from streamlit_app.services.pilot_runtime import PilotRuntime

    source = tmp_path / "us_average_prices_monthly.csv"
    source.write_text("month,region,average_price\n2024-01,North,12.5\n")
    runtime = PilotRuntime.__new__(PilotRuntime)

    request = runtime.build_request(source, namespace="tenant_project")

    assert request.ingestion_mode.value == "initial_batch"
    assert request.target.business_key == []
    assert request.target.table_name.endswith("US_AVERAGE_PRICES_MONTHLY")
