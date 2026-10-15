"""Local, versioned persistence for user-created dashboard definitions.

The storage root is configurable with DASHBOARD_STORAGE_DIR. This is intended
for the single-host Streamlit deployment; multi-user deployments should wire
this interface to an authorized shared repository.
"""
from __future__ import annotations

import json
import hashlib
import os
import re
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any


def _json_default(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


class DashboardStore:
    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory or os.getenv("DASHBOARD_STORAGE_DIR", "outputs/dashboards")).expanduser()

    @staticmethod
    def _slug(value: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(value).strip()).strip("-_").lower()
        return slug[:80] or "dashboard"

    def save(self, project_name: str, config: dict[str, Any]) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        filename = f"{self._slug(project_name)}_{timestamp}.json"
        payload = {**config, "project_name": project_name, "saved_at": datetime.now(timezone.utc).isoformat()}
        target = self.directory / filename
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
        temporary.replace(target)
        return target

    def list_saved(self, project_name: str | None = None) -> list[dict[str, str]]:
        if not self.directory.exists():
            return []
        files = sorted(self.directory.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        items = []
        for path in files:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if project_name and str(payload.get("project_name", "")) != project_name:
                continue
            items.append({"path": str(path), "name": path.name, "project_name": str(payload.get("project_name", "")), "saved_at": str(payload.get("saved_at", ""))})
        return items

    def load(self, path: str | Path) -> dict[str, Any]:
        target = Path(path).expanduser().resolve()
        root = self.directory.resolve()
        if target != root and root not in target.parents:
            raise ValueError("Dashboard path is outside the configured dashboard storage directory")
        if target.suffix.lower() != ".json" or not target.is_file():
            raise ValueError("Saved dashboard definition was not found")
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Saved dashboard definition is invalid")
        return payload
    def _kpi_preferences_path(self, project_name: str) -> Path:
        """Return a stable, collision-resistant path for a project's pinned KPIs."""
        project_text = str(project_name or "").strip()
        if not project_text:
            raise ValueError("A project name is required for KPI preferences")
        digest = hashlib.sha256(project_text.encode("utf-8")).hexdigest()[:12]
        return self.directory / "_kpi_preferences" / f"{self._slug(project_text)}_{digest}.json"

    def load_kpi_preferences(self, project_name: str) -> list[str] | None:
        """Load pinned KPI names; None means the user has not saved a preference yet."""
        path = self._kpi_preferences_path(project_name)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict) or payload.get("project_name") != str(project_name):
            return None
        values = payload.get("selected_kpis")
        if not isinstance(values, list):
            return None
        return list(dict.fromkeys(str(value) for value in values if str(value).strip()))

    def save_kpi_preferences(self, project_name: str, selected_kpis: list[str]) -> Path:
        """Persist a customer's dashboard card selection without changing analysis state."""
        path = self._kpi_preferences_path(project_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        selected = list(dict.fromkeys(str(value).strip() for value in (selected_kpis or []) if str(value).strip()))
        payload = {
            "version": 1,
            "project_name": str(project_name),
            "selected_kpis": selected,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
        return path

