from decimal import Decimal
import pytest

from app.services.dashboard_store import DashboardStore


def test_dashboard_store_persists_versioned_config_with_numeric_snapshots(tmp_path):
    store = DashboardStore(tmp_path / "dashboards")
    path = store.save("test-project", {
        "version": 1,
        "components": [{"title": "Revenue", "rows": [{"VALUE": Decimal("12.50")}], "sql": "SELECT 1"}],
    })
    assert path.is_file()
    saved = store.list_saved("test-project")
    assert len(saved) == 1
    loaded = store.load(saved[0]["path"])
    assert loaded["components"][0]["rows"][0]["VALUE"] == 12.5
    assert loaded["project_name"] == "test-project"


def test_dashboard_store_refuses_paths_outside_configured_root(tmp_path):
    store = DashboardStore(tmp_path / "dashboards")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        store.load(outside)


def test_kpi_preferences_round_trip_preserves_empty_selection(tmp_path):
    store = DashboardStore(tmp_path / "dashboards")
    assert store.load_kpi_preferences("test-project") is None
    path = store.save_kpi_preferences("test-project", ["Revenue", "Profit", "Revenue"])
    assert path.is_file()
    assert store.load_kpi_preferences("test-project") == ["Revenue", "Profit"]
    store.save_kpi_preferences("test-project", [])
    assert store.load_kpi_preferences("test-project") == []


def test_kpi_preference_paths_are_collision_resistant(tmp_path):
    store = DashboardStore(tmp_path / "dashboards")
    first = store._kpi_preferences_path("tenant/project")
    second = store._kpi_preferences_path("tenant-project")
    assert first != second


def test_kpi_preferences_are_isolated_by_project(tmp_path):
    store = DashboardStore(tmp_path / "dashboards")
    store.save_kpi_preferences("project-a", ["Revenue"])
    store.save_kpi_preferences("project-b", ["Profit"])
    assert store.load_kpi_preferences("project-a") == ["Revenue"]
    assert store.load_kpi_preferences("project-b") == ["Profit"]
