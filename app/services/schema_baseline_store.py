from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


class SchemaBaselineStore:
    """Versioned, project-scoped schema baseline with append-only drift history.

    Stores shape metadata only (never row values). Writes are atomic so an
    interrupted run cannot leave a truncated baseline. The history is a local
    single-process implementation; distributed deployments should use a
    transactional metadata store/object store with conditional writes.
    """

    VERSION = 2

    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory or os.getenv("SCHEMA_BASELINE_DIR", "outputs/schema_baselines"))

    @staticmethod
    def _payload(profile) -> dict:
        tables = {}
        for table in profile.tables:
            columns = {str(c.name): str(c.data_type) for c in table.columns}
            tables[str(table.name)] = {"columns": columns}
        canonical = json.dumps({"tables": tables}, sort_keys=True, separators=(",", ":"))
        return {"version": SchemaBaselineStore.VERSION, "tables": tables,
                "fingerprint": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}

    @staticmethod
    def _safe_project(project_id: str) -> str:
        value = str(project_id or "").strip()
        if not value or value in {".", ".."} or any(x in value for x in ("/", "\\", "..")):
            raise ValueError("project_id must be a non-empty path-safe identifier")
        return value

    def _path(self, project_id: str) -> Path:
        return self.directory / (self._safe_project(project_id) + ".json")

    def load(self, project_id: str) -> dict | None:
        path = self._path(project_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            # Backward-compatible with v1's {tables: ...} format.
            if "tables" in data:
                return data
        except (OSError, ValueError, TypeError):
            return None
        return None

    def compare(self, previous: dict | None, profile) -> dict:
        current = self._payload(profile)
        if not previous:
            return {"changed": False, "baseline": "none", "tables": {}, "current": current,
                    "current_fingerprint": current["fingerprint"], "severity": "initial"}
        previous_tables = previous.get("tables", {})
        reports = {}
        for name in sorted(set(previous_tables) | set(current["tables"])):
            prev_entry = previous_tables.get(name, {})
            curr_entry = current["tables"].get(name, {})
            prev_cols = prev_entry.get("columns", {})
            curr_cols = curr_entry.get("columns", {})
            added = sorted(set(curr_cols) - set(prev_cols))
            removed = sorted(set(prev_cols) - set(curr_cols))
            changed = sorted(c for c in set(curr_cols) & set(prev_cols) if str(curr_cols[c]).lower() != str(prev_cols[c]).lower())
            reports[name] = {"changed": bool(added or removed or changed), "added_columns": added,
                             "removed_columns": removed, "changed_types": changed,
                             "table_added": name not in previous_tables, "table_removed": name not in current["tables"]}
        changed = any(v["changed"] for v in reports.values())
        breaking = any(v["removed_columns"] or v["changed_types"] or v["table_removed"] for v in reports.values())
        return {"changed": changed, "baseline": "latest_project_baseline", "tables": reports,
                "current": current, "current_fingerprint": current["fingerprint"],
                "previous_fingerprint": previous.get("fingerprint"),
                "severity": "breaking" if breaking else ("compatible" if changed else "none")}

    def save(self, project_id: str, profile, *, drift_report: dict | None = None) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(project_id)
        payload = self._payload(profile)
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        # Atomic replacement for baseline.
        fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=str(self.directory))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.flush(); os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        if drift_report is not None:
            history = self.directory / (self._safe_project(project_id) + ".history.jsonl")
            event = {"timestamp": payload["updated_at"], "project_id": project_id,
                     "fingerprint": payload["fingerprint"], "drift": drift_report}
            with history.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, default=str, separators=(",", ":")) + "\n")
