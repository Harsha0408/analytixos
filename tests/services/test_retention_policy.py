from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

from app.services.retention_policy import (
    cleanup_expired_workspaces,
    record_workspace_activity,
    retention_status,
)


def test_activity_registers_only_project_prefixed_objects(tmp_path):
    registry = tmp_path / "workspaces.json"
    state = SimpleNamespace(
        project_name="demo",
        data_scope=SimpleNamespace(project_id="DEMO", dataset_ids=["a"]),
        bronze_table_map={"a": "DEMO_A_BATCH1", "unsafe": "SHARED_TABLE"},
        cleaned_table_map={"a": "DEMO_A_CLEANED"},
        quarantine_table_map={},
        mart_plan=SimpleNamespace(schema_name="CURATED", objects=[SimpleNamespace(name="ORDERS", physical_name="DEMO_ORDERS", physical_strategy="table", object_type="table")]),
        physical_model_metadata=None,
        correlation_id="run-1", workflow_run=SimpleNamespace(run_id="run-1"),
    )
    record_workspace_activity(state, database="DB", registry_path=registry, now=datetime(2026, 1, 1, tzinfo=timezone.utc))
    payload = json.loads(registry.read_text())
    objects = payload["DEMO"]["objects"]
    assert all(item["name"].startswith("DEMO_") for item in objects)
    assert {item["name"] for item in objects} == {"DEMO_A_BATCH1", "DEMO_A_CLEANED", "DEMO_ORDERS"}


def test_cleanup_dry_run_never_executes_drop_or_removes_registry(tmp_path):
    registry = tmp_path / "workspaces.json"
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    registry.write_text(json.dumps({"DEMO": {
        "project_id": "DEMO", "last_activity_at": (now - timedelta(hours=25)).isoformat(),
        "run_ids": [], "objects": [{"database": "DB", "schema": "BRONZE", "name": "DEMO_ORDERS", "kind": "TABLE"}],
    }}))
    report = cleanup_expired_workspaces(registry_path=registry, now=now, dry_run=True)
    assert len(report["expired_workspaces"]) == 1
    assert report["expired_workspaces"][0]["deleted"] is False
    assert "DEMO" in json.loads(registry.read_text())


def test_cleanup_refuses_unscoped_objects_and_keeps_retry_record(tmp_path):
    registry = tmp_path / "workspaces.json"
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    registry.write_text(json.dumps({"DEMO": {
        "project_id": "DEMO", "last_activity_at": (now - timedelta(hours=26)).isoformat(),
        "run_ids": [], "objects": [{"database": "DB", "schema": "BRONZE", "name": "SHARED_TABLE", "kind": "TABLE"}],
    }}))
    class FakeConnection:
        def cursor(self):
            raise AssertionError("unscoped object must be rejected before opening a cursor")
    report = cleanup_expired_workspaces(connection=FakeConnection(), registry_path=registry, now=now, dry_run=False)
    assert report["errors"]
    assert "DEMO" in json.loads(registry.read_text())


def test_retention_ui_does_not_claim_active_without_scheduled_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYTIXOS_RETENTION_CLEANUP_ENABLED", "1")
    monkeypatch.setenv("ANALYTIXOS_RETENTION_REGISTRY_PATH", str(tmp_path / "workspaces.json"))
    status = retention_status()
    assert status["active"] is False
    assert status["state"] == "setup_required"


def test_recent_worker_run_does_not_claim_24h_deletion_until_schedule_is_verified(tmp_path, monkeypatch):
    now = datetime(2026, 10, 11, 12, 0, tzinfo=timezone.utc)
    registry = tmp_path / "workspaces.json"
    monkeypatch.setenv("ANALYTIXOS_RETENTION_CLEANUP_ENABLED", "1")
    monkeypatch.setenv("ANALYTIXOS_RETENTION_REGISTRY_PATH", str(registry))
    monkeypatch.delenv("ANALYTIXOS_RETENTION_SCHEDULER_VERIFIED", raising=False)
    (tmp_path / "worker_status.json").write_text(json.dumps({
        "last_run_at": (now - timedelta(minutes=30)).isoformat(),
        "applied": True,
        "errors": 0,
    }))

    status = retention_status(registry_path=registry, now=now)
    assert status["active"] is False
    assert status["state"] == "schedule_verification_required"
    assert "not being promised" in status["message"]

    monkeypatch.setenv("ANALYTIXOS_RETENTION_SCHEDULER_VERIFIED", "1")
    status = retention_status(registry_path=registry, now=now)
    assert status["active"] is True
    assert status["state"] == "active"
