from types import SimpleNamespace

import pytest

from app.services.schema_baseline_store import SchemaBaselineStore


def profile(columns):
    return SimpleNamespace(tables=[SimpleNamespace(name="orders", columns=[SimpleNamespace(name=k, data_type=v) for k, v in columns.items()])])


def test_schema_baseline_persists_fingerprint_and_history(tmp_path):
    store = SchemaBaselineStore(tmp_path)
    first = profile({"order_id": "int", "amount": "float"})
    assert store.compare(None, first)["severity"] == "initial"
    store.save("project-1", first, drift_report={"changed": False})
    baseline = store.load("project-1")
    assert baseline["fingerprint"]
    report = store.compare(baseline, profile({"order_id": "int", "amount": "varchar"}))
    assert report["changed"] is True
    assert report["severity"] == "breaking"
    store.save("project-1", profile({"order_id": "int", "amount": "varchar"}), drift_report=report)
    assert (tmp_path / "project-1.history.jsonl").read_text().count("\n") == 2


def test_schema_baseline_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError):
        SchemaBaselineStore(tmp_path).load("../outside")
