from app.services.analytics.query_constraint_audit import (
    assert_constraints_preserved,
    detect_required_constraints,
    missing_required_constraints,
)


CATALOG = {
    "objects": [{
        "logical_name": "records",
        "physical_name": "P_RECORDS",
        "table": '"DB"."CURATED"."P_RECORDS"',
        "columns": [
            {"name": "dispute_amount", "type": "NUMBER"},
            {"name": "payment_mode", "type": "VARCHAR", "observed_values": ["NEFT Web", "Card Web", "UPI", "Cash"]},
            {"name": "record_id", "type": "VARCHAR", "observed_values": ["R1", "R2"]},
        ],
    }]
}


def test_extracts_numeric_threshold_and_all_requested_observed_categories():
    constraints = detect_required_constraints(
        "Show record IDs where disputed amount is greater than 3,000 and through NEFT card",
        CATALOG,
    )
    numeric = [item for item in constraints if item["kind"] == "numeric"]
    categories = [item for item in constraints if item["kind"] == "category"]
    assert len(numeric) == 1
    assert numeric[0]["column"] == "dispute_amount"
    assert numeric[0]["operator"] == "GT"
    assert numeric[0]["value"] == 3000
    assert len(categories) == 1
    assert categories[0]["column"] == "payment_mode"
    assert set(categories[0]["tokens"]) == {"neft", "card"}


def test_preexecution_audit_detects_omitted_category_and_threshold():
    constraints = detect_required_constraints(
        "Show record IDs where disputed amount is greater than 3000 and through NEFT card",
        CATALOG,
    )
    sql = '''SELECT record_id FROM P_RECORDS
             WHERE dispute_amount > 3000 AND payment_mode = 'NEFT Web' '''
    missing = missing_required_constraints(sql, constraints)
    assert {item["kind"] for item in missing} == {"category"}
    assert_constraints_preserved(
        "SELECT record_id FROM P_RECORDS WHERE dispute_amount > 3000 AND payment_mode IN ('NEFT Web', 'Card Web')",
        constraints,
    )


def test_no_domain_or_dataset_specific_constraint_is_inferred_when_not_observed():
    constraints = detect_required_constraints("Show rows greater than 3000 through ACH", CATALOG)
    assert not [item for item in constraints if item["kind"] == "category"]


def test_negative_or_contradictory_category_predicates_do_not_count_as_preserved():
    constraints = detect_required_constraints(
        "Show record IDs where disputed amount is greater than 3000 and through NEFT card",
        CATALOG,
    )
    conjunction = "SELECT record_id FROM P_RECORDS WHERE dispute_amount > 3000 AND payment_mode = 'NEFT Web' AND payment_mode = 'Card Web'"
    negated = "SELECT record_id FROM P_RECORDS WHERE dispute_amount > 3000 AND payment_mode NOT IN ('NEFT Web', 'Card Web')"
    not_equal = "SELECT record_id FROM P_RECORDS WHERE dispute_amount > 3000 AND payment_mode <> 'Card Web'"
    assert any(item["kind"] == "category" for item in missing_required_constraints(conjunction, constraints))
    assert any(item["kind"] == "category" for item in missing_required_constraints(negated, constraints))
    assert any(item["kind"] == "category" for item in missing_required_constraints(not_equal, constraints))


def test_positive_or_alternatives_preserve_all_requested_categories():
    constraints = detect_required_constraints(
        "Show record IDs where disputed amount is greater than 3000 and through NEFT card",
        CATALOG,
    )
    sql = "SELECT record_id FROM P_RECORDS WHERE dispute_amount > 3000 AND (payment_mode = 'NEFT Web' OR payment_mode = 'Card Web')"
    assert not missing_required_constraints(sql, constraints)
