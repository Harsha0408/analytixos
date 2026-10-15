"""Tenant-scoped SQLite persistence for workflow run metadata.

SQLite WAL mode and explicit transactions improve concurrent local-process
behavior over one JSON file per run. Every instance is scoped to exactly one
tenant; read/update/delete SQL always includes that tenant predicate.
Use a managed shared database adapter (e.g. PostgreSQL) for multi-host SaaS.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any

from app.artifacts.workflow_run import WorkflowRun
from app.repositories.workflow_run_repository import WorkflowRunRepository


class SQLiteWorkflowRunRepository(WorkflowRunRepository):
    def __init__(self, database_path: str | Path, *, tenant_id: str):
        if not tenant_id or not str(tenant_id).strip():
            raise ValueError("A tenant_id is required for scoped workflow persistence")
        self.database_path = Path(database_path).expanduser()
        self.tenant_id = str(tenant_id).strip()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    tenant_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    project_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, run_id)
                )
            """)
            connection.execute("CREATE INDEX IF NOT EXISTS idx_workflow_runs_tenant_updated ON workflow_runs(tenant_id, updated_at DESC)")

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self.database_path), timeout=30.0, isolation_level="IMMEDIATE")
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _assert_tenant(self, workflow_run: WorkflowRun) -> None:
        if not workflow_run.tenant_id:
            raise PermissionError("Workflow run is missing tenant ownership metadata")
        if str(workflow_run.tenant_id) != self.tenant_id:
            raise PermissionError("Workflow run tenant does not match this repository scope")

    @staticmethod
    def _decode(payload: str) -> WorkflowRun:
        return WorkflowRun.model_validate(json.loads(payload))

    def create(self, workflow_run: WorkflowRun) -> WorkflowRun:
        self._assert_tenant(workflow_run)
        payload = workflow_run.model_dump_json()
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO workflow_runs(tenant_id, run_id, project_name, status, updated_at, payload_json) VALUES(?,?,?,?,?,?)",
                    (self.tenant_id, workflow_run.run_id, workflow_run.project_name,
                     str(getattr(workflow_run.status, "value", workflow_run.status)),
                     workflow_run.updated_at.isoformat(), payload),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Workflow run already exists: {workflow_run.run_id}") from exc
        return workflow_run

    def get(self, run_id: str) -> WorkflowRun | None:
        if not run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
            raise ValueError("run_id is invalid")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT payload_json FROM workflow_runs WHERE tenant_id=? AND run_id=?",
                (self.tenant_id, str(run_id)),
            ).fetchone()
        return self._decode(row["payload_json"]) if row else None

    def update(self, workflow_run: WorkflowRun) -> WorkflowRun:
        self._assert_tenant(workflow_run)
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE workflow_runs SET project_name=?, status=?, updated_at=?, payload_json=? WHERE tenant_id=? AND run_id=?",
                (workflow_run.project_name, str(getattr(workflow_run.status, "value", workflow_run.status)),
                 workflow_run.updated_at.isoformat(), workflow_run.model_dump_json(), self.tenant_id, workflow_run.run_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"Cannot update missing workflow run in tenant scope: {workflow_run.run_id}")
        return workflow_run

    def delete(self, run_id: str) -> None:
        if not run_id or "/" in run_id or "\\" in run_id or run_id in {".", ".."}:
            raise ValueError("run_id is invalid")
        with self._connect() as connection:
            connection.execute("DELETE FROM workflow_runs WHERE tenant_id=? AND run_id=?", (self.tenant_id, str(run_id)))

    def list(self) -> list[WorkflowRun]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT payload_json FROM workflow_runs WHERE tenant_id=? ORDER BY updated_at DESC, run_id",
                (self.tenant_id,),
            ).fetchall()
        return [self._decode(row["payload_json"]) for row in rows]
