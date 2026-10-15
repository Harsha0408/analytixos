from datetime import datetime, timezone

import pytest

from app.artifacts.workflow_run import RunStatus, WorkflowRun
from app.repositories.sqlite_workflow_run_repository import SQLiteWorkflowRunRepository


def _run(run_id, tenant_id):
    now = datetime.now(timezone.utc)
    return WorkflowRun(
        run_id=run_id, tenant_id=tenant_id, project_name="project-a",
        status=RunStatus.RUNNING, current_stage="ingestion", started_at=now, updated_at=now,
    )


def test_sqlite_repository_scopes_get_list_update_and_delete_by_tenant(tmp_path):
    db = tmp_path / "runs.sqlite3"
    tenant_a = SQLiteWorkflowRunRepository(db, tenant_id="tenant-a")
    tenant_b = SQLiteWorkflowRunRepository(db, tenant_id="tenant-b")
    tenant_a.create(_run("run-shared-id", "tenant-a"))
    assert tenant_a.get("run-shared-id") is not None
    assert tenant_b.get("run-shared-id") is None
    assert [item.run_id for item in tenant_a.list()] == ["run-shared-id"]
    assert tenant_b.list() == []
    with pytest.raises(PermissionError):
        tenant_a.create(_run("foreign-run", "tenant-b"))
    with pytest.raises(PermissionError):
        tenant_a.update(_run("run-shared-id", "tenant-b"))
    tenant_b.delete("run-shared-id")
    assert tenant_a.get("run-shared-id") is not None
    tenant_a.delete("run-shared-id")
    assert tenant_a.get("run-shared-id") is None


def test_sqlite_repository_requires_tenant_identity(tmp_path):
    with pytest.raises(ValueError):
        SQLiteWorkflowRunRepository(tmp_path / "runs.sqlite3", tenant_id="")
    with pytest.raises(PermissionError):
        SQLiteWorkflowRunRepository(tmp_path / "runs.sqlite3", tenant_id="tenant-a").create(_run("run-no-tenant", None))
