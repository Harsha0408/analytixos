import pandas as pd
import pytest

from app.services.change_detection import detect_changes, row_hash
from app.artifacts.change_detection import ChangeType
from app.services.change_detection import (
    add_row_hash,
    detect_changes,
    row_hash,
)

def test_new_changed_and_unchanged_records():
    previous = pd.DataFrame([
        {"customer_id": 1, "name": "A", "city": "Delhi"},
        {"customer_id": 2, "name": "B", "city": "Mumbai"},
    ])

    current = pd.DataFrame([
        {"customer_id": 1, "name": "A", "city": "Delhi"},
        {"customer_id": 2, "name": "B", "city": "Pune"},
        {"customer_id": 3, "name": "C", "city": "Delhi"},
    ])

    result = detect_changes(
        previous,
        current,
        ["customer_id"],
    )

    assert result.new_count == 1
    assert result.changed_count == 1
    assert result.unchanged_count == 1


def test_identical_dataset_is_idempotent():
    data = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
        {"customer_id": 2, "name": "B"},
    ])

    result = detect_changes(data, data.copy(), ["customer_id"])

    assert result.new_count == 0
    assert result.changed_count == 0
    assert result.unchanged_count == 2


def test_new_record_detected():
    previous = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
    ])

    current = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
        {"customer_id": 2, "name": "B"},
    ])

    result = detect_changes(previous, current, ["customer_id"])

    assert result.records[1].change_type == ChangeType.NEW


def test_changed_record_detected():
    previous = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
    ])

    current = pd.DataFrame([
        {"customer_id": 1, "name": "Changed"},
    ])

    result = detect_changes(previous, current, ["customer_id"])

    assert result.records[0].change_type == ChangeType.CHANGED


def test_column_order_does_not_change_hash():
    first = {"id": 1, "name": "A", "city": "Delhi"}
    second = {"city": "Delhi", "name": "A", "id": 1}

    assert row_hash(first) == row_hash(second)


def test_missing_business_key_rejected():
    previous = pd.DataFrame([{"id": 1}])
    current = pd.DataFrame([{"id": 1}])

    with pytest.raises(ValueError):
        detect_changes(previous, current, ["customer_id"])


def test_duplicate_previous_business_key_rejected():
    previous = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
        {"customer_id": 1, "name": "B"},
    ])

    current = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
    ])

    with pytest.raises(ValueError):
        detect_changes(previous, current, ["customer_id"])


def test_duplicate_current_business_key_rejected():
    previous = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
    ])

    current = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
        {"customer_id": 1, "name": "B"},
    ])

    with pytest.raises(ValueError):
        detect_changes(previous, current, ["customer_id"])


def test_composite_business_key():
    previous = pd.DataFrame([
        {"order_id": 1, "product_id": 10, "qty": 2},
    ])

    current = pd.DataFrame([
        {"order_id": 1, "product_id": 10, "qty": 3},
        {"order_id": 1, "product_id": 11, "qty": 1},
    ])

    result = detect_changes(
        previous,
        current,
        ["order_id", "product_id"],
    )

    assert result.changed_count == 1
    assert result.new_count == 1


def test_empty_current_batch():
    previous = pd.DataFrame([
        {"customer_id": 1, "name": "A"},
    ])

    current = pd.DataFrame(
        columns=["customer_id", "name"]
    )

    result = detect_changes(previous, current, ["customer_id"])

    assert result.new_count == 0
    assert result.changed_count == 0
    assert result.unchanged_count == 0

def test_add_row_hash():

    data = pd.DataFrame([
        {
            "customer_id": 1,
            "name": "A",
            "city": "Delhi",
        },
        {
            "customer_id": 2,
            "name": "B",
            "city": "Mumbai",
        },
    ])

    result = add_row_hash(data)

    assert "ROW_HASH" in result.columns
    assert len(result["ROW_HASH"]) == 2

    assert result["ROW_HASH"].notna().all()


def test_add_row_hash_is_deterministic():

    first = pd.DataFrame([
        {
            "customer_id": 1,
            "name": "A",
        }
    ])

    second = pd.DataFrame([
        {
            "customer_id": 1,
            "name": "A",
        }
    ])

    first_result = add_row_hash(first)
    second_result = add_row_hash(second)

    assert (
        first_result.loc[0, "ROW_HASH"]
        == second_result.loc[0, "ROW_HASH"]
    )


def test_add_row_hash_changes_when_record_changes():

    first = pd.DataFrame([
        {
            "customer_id": 1,
            "name": "A",
        }
    ])

    second = pd.DataFrame([
        {
            "customer_id": 1,
            "name": "Changed",
        }
    ])

    first_result = add_row_hash(first)
    second_result = add_row_hash(second)

    assert (
        first_result.loc[0, "ROW_HASH"]
        != second_result.loc[0, "ROW_HASH"]
    )


def test_add_row_hash_rejects_existing_hash_column():

    data = pd.DataFrame([
        {
            "customer_id": 1,
            "ROW_HASH": "existing",
        }
    ])

    with pytest.raises(ValueError):
        add_row_hash(data)


def test_add_row_hash_rejects_empty_dataframe():

    data = pd.DataFrame(
        columns=["customer_id"]
    )

    with pytest.raises(ValueError):
        add_row_hash(data)