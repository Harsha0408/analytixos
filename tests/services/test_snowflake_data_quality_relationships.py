from types import SimpleNamespace

from app.artifacts.analytics import RelationshipCandidate
from app.services.analytics.snowflake_data_quality import SnowflakeDataQualityService


class RecordingDataQualityService(SnowflakeDataQualityService):
    def __init__(self):
        super().__init__(connection=object())
        self.executed_sql = []

    def _scalar(self, sql, *, allowed_tables=None, table_columns=None):
        self.executed_sql.append((sql, allowed_tables, table_columns))
        return 0


def test_source_profile_relationship_candidate_is_supported_during_normalization():
    service = RecordingDataQualityService()
    tables = {
        "orders": '"DB"."CLEANED"."ORDERS"',
        "customers": '"DB"."CLEANED"."CUSTOMERS"',
    }
    relationship = RelationshipCandidate(
        left_table="orders",
        left_column="CUSTOMER_ID",
        right_table="customers",
        right_column="CUSTOMER_ID",
        confidence=0.95,
        overlap_rate=1.0,
        cardinality="many_to_one",
        validated=True,
    )

    results = service.assess_tables(tables, relationships=[relationship])

    integrity = [item for item in results if item["metric"] == "REFERENTIAL_INTEGRITY_COUNT"]
    assert len(integrity) == 1
    assert integrity[0]["status"] == "success"
    sql, allowed_tables, table_columns = service.executed_sql[-1]
    assert '"DB"."CLEANED"."ORDERS" c' in sql
    assert '"DB"."CLEANED"."CUSTOMERS" p' in sql
    assert allowed_tables == {tables["orders"], tables["customers"]}
    assert table_columns == {
        tables["orders"]: {"CUSTOMER_ID"},
        tables["customers"]: {"CUSTOMER_ID"},
    }


def test_mart_relationship_source_target_contract_remains_supported():
    service = RecordingDataQualityService()
    tables = {
        "orders": '"DB"."CURATED"."ORDERS"',
        "customers": '"DB"."CURATED"."CUSTOMERS"',
    }
    relationship = SimpleNamespace(
        source_object="orders",
        target_object="customers",
        source_key=["CUSTOMER_ID"],
        target_key=["CUSTOMER_ID"],
        relationship_type="many_to_one",
    )

    results = service.assess_tables(tables, relationships=[relationship])

    assert any(item["metric"] == "REFERENTIAL_INTEGRITY_COUNT" for item in results)


def test_relationship_with_unmapped_tables_is_skipped_safely():
    service = RecordingDataQualityService()
    relationship = RelationshipCandidate(
        left_table="missing_left",
        left_column="ID",
        right_table="missing_right",
        right_column="ID",
        confidence=0.9,
        overlap_rate=0.9,
        cardinality="one_to_one",
        validated=True,
    )

    results = service.assess_tables({"orders": '"DB"."CLEANED"."ORDERS"'}, relationships=[relationship])

    assert not any(item["metric"] == "REFERENTIAL_INTEGRITY_COUNT" for item in results)
    assert not any("LEFT JOIN" in sql for sql, *_ in service.executed_sql)



def test_boolean_null_metrics_use_sql_fallback_instead_of_unsupported_system_dmf(monkeypatch):
    monkeypatch.setenv("DATA_QUALITY_MEASUREMENT_MODE", "legacy")
    service = RecordingDataQualityService()
    profile = SimpleNamespace(tables=[SimpleNamespace(
        name="flags",
        columns=[SimpleNamespace(name="IS_CURRENT", data_type="bool")],
    )])
    results = service.assess_tables({"flags": '"DB"."CLEANED"."FLAGS"'}, source_profile=profile)
    null_metrics = [item for item in results if item["metric"] in {"NULL_PERCENT", "NULL_COUNT"}]
    assert {item["metric"] for item in null_metrics} == {"NULL_PERCENT", "NULL_COUNT"}
    assert all(item["status"] == "success" for item in null_metrics)
    assert all(item["implementation"] == "deterministic_sql_null_metric" for item in null_metrics)
    assert not any("SNOWFLAKE.CORE.NULL_PERCENT" in sql or "SNOWFLAKE.CORE.NULL_COUNT" in sql for sql, *_ in service.executed_sql)
    assert all("COUNT_IF" in sql for sql, *_ in service.executed_sql if "COUNT_IF" in sql)



def test_nullable_non_key_metric_does_not_fail_quality_gate_below_configured_threshold():
    from app.services.analytics.data_quality_gate import DataQualityGate
    from app.state.platform_state import PlatformFactoryState

    result = DataQualityGate().assess(state=PlatformFactoryState(project_name="quality-test"), dmf_results=[
        {"metric": "ROW_COUNT", "value": 74, "status": "success", "object": "SUMMARY", "required_measurement": True},
        {"metric": "NULL_PERCENT", "value": 18.92, "status": "success", "object": "SUMMARY", "column": "PCT_CHANGE", "is_primary_key": False, "required_measurement": True},
        {"metric": "NULL_COUNT", "value": 14, "status": "success", "object": "SUMMARY", "column": "PCT_CHANGE", "is_primary_key": False, "required_measurement": True},
    ])
    assert result["status"] == "passed"
    assert not result["fatal"]


def test_composite_key_duplicate_check_does_not_reference_derived_alias_as_source_column():
    service = RecordingDataQualityService()
    result = service._duplicate_count(
        '"DB"."CLEANED"."EVENTS"', ["ENTITY_KEY", "EVENT_DATE"], is_primary_key=True
    )
    assert result["status"] == "success"
    sql = result["sql"]
    assert "group_count" not in sql.casefold()
    assert "SUM(COUNT(*) - 1) OVER ()" in sql
    assert '"ENTITY_KEY"' in sql and '"EVENT_DATE"' in sql
    assert result["implementation"] == "deterministic_composite_key_check"


def test_quality_gate_scopes_fatal_referential_integrity_to_child_object(monkeypatch):
    from app.services.analytics.data_quality_gate import DataQualityGate
    from app.state.platform_state import PlatformFactoryState

    monkeypatch.setenv("DATA_QUALITY_ORPHANS_ARE_FATAL", "1")
    result = DataQualityGate().assess(
        state=PlatformFactoryState(project_name="scope-test"),
        dmf_results=[
            {"metric": "ROW_COUNT", "value": 10, "status": "success", "object": "CHILD_TABLE", "required_measurement": True},
            {"metric": "REFERENTIAL_INTEGRITY_COUNT", "value": 2, "status": "success",
             "object": "CHILD_TABLE", "referenced_object": "PARENT_TABLE", "required_measurement": True},
        ],
    )
    assert result["status"] == "failed"
    assert "child_table" in [item.casefold() for item in result["failed_objects"]]
    assert result["fatal_by_object"]


def test_composite_duplicate_check_does_not_reference_derived_alias_as_source_column():
    service = RecordingDataQualityService()
    result = service._duplicate_count(
        '"DB"."CLEANED"."EVENTS"', ["ENTITY_KEY", "EVENT_DATE"], is_primary_key=True
    )
    assert result["status"] == "success"
    sql = result["sql"]
    assert "group_count" not in sql.casefold()
    assert "SUM(COUNT(*) - 1) OVER ()" in sql
    assert '"ENTITY_KEY"' in sql and '"EVENT_DATE"' in sql
    assert result["implementation"] == "deterministic_composite_key_check"


def test_boolean_key_uses_sql_fallback_for_duplicate_and_unique_metrics(monkeypatch):
    monkeypatch.setenv("DATA_QUALITY_MEASUREMENT_MODE", "legacy")
    service = RecordingDataQualityService()
    profile = SimpleNamespace(tables=[SimpleNamespace(
        name="flags",
        columns=[SimpleNamespace(name="IS_ACTIVE", data_type="BOOLEAN")],
    )])
    results = service.assess_tables(
        {"flags": '"DB"."CLEANED"."FLAGS"'},
        source_profile=profile,
        primary_keys={"flags": ["IS_ACTIVE"]},
    )
    duplicate = next(item for item in results if item["metric"] == "DUPLICATE_COUNT")
    unique = next(item for item in results if item["metric"] == "UNIQUE_COUNT")
    assert duplicate["status"] == "success"
    assert duplicate["implementation"] == "deterministic_sql_duplicate_check"
    assert unique["status"] == "success"
    assert unique["implementation"] == "deterministic_sql_unique_count"
    assert not any("SNOWFLAKE.CORE.DUPLICATE_COUNT" in sql for sql, *_ in service.executed_sql)
    assert not any("SNOWFLAKE.CORE.UNIQUE_COUNT" in sql for sql, *_ in service.executed_sql)
    assert any("GROUP BY \"IS_ACTIVE\"" in sql for sql, *_ in service.executed_sql)
    assert any("COUNT(DISTINCT \"IS_ACTIVE\")" in sql for sql, *_ in service.executed_sql)


class BatchedRecordingDataQualityService(SnowflakeDataQualityService):
    def __init__(self):
        super().__init__(connection=object())
        self.batch_calls = []
        self.scalar_calls = []

    def _execute_quality_batch(self, table_fqn, columns, *, batch_index=0):
        self.batch_calls.append((table_fqn, list(columns), batch_index))
        values = {"Q_ROW_COUNT": 100}
        for index, column in enumerate(columns):
            values[f"Q_NULL_COUNT_{index}"] = 5 if column == "VALUE" else 0
            values[f"Q_NULL_PERCENT_{index}"] = 5.0 if column == "VALUE" else 0.0
        return values, f"query-{batch_index}", f"SELECT batched quality FROM {table_fqn}"

    def _scalar(self, sql, *, allowed_tables=None, table_columns=None):
        self.scalar_calls.append((sql, allowed_tables, table_columns))
        if "COUNT(DISTINCT" in sql.upper():
            return 100
        if "GROUP BY" in sql.upper():
            return 0
        return 0


def test_default_quality_scan_batches_columns_and_marks_primary_key_nullability(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("DATA_QUALITY_MEASUREMENT_MODE", raising=False)
    monkeypatch.setenv("DATA_QUALITY_BATCH_COLUMNS", "2")
    service = BatchedRecordingDataQualityService()
    profile = SimpleNamespace(tables=[SimpleNamespace(
        name="events", row_count=100, columns=[
            SimpleNamespace(name="EVENT_ID", data_type="NUMBER", nullable=False),
            SimpleNamespace(name="VALUE", data_type="BOOLEAN", nullable=True),
            SimpleNamespace(name="EVENT_DATE", data_type="DATE", nullable=False),
        ],
    )])

    results = service.assess_tables(
        {"events": '"DB"."CLEANED"."EVENTS"'}, source_profile=profile,
        primary_keys={"events": ["EVENT_ID"]},
    )

    assert len(service.batch_calls) == 2
    assert next(r for r in results if r["metric"] == "ROW_COUNT")["value"] == 100
    primary_null = next(r for r in results if r["metric"] == "NULL_PERCENT" and r["column"] == "EVENT_ID")
    assert primary_null["is_primary_key"] is True
    assert primary_null["implementation"] == "batched_sql_quality_scan"
    assert next(r for r in results if r["metric"] == "NULL_PERCENT" and r["column"] == "VALUE")["value"] == 5.0
    assert next(r for r in results if r["metric"] == "DUPLICATE_COUNT")["implementation"] == "deterministic_sql_duplicate_check"
    assert any(r["status"] == "skipped" and r["metric"] == "EXTENDED_DMF_CHECKS_STATUS" for r in results)


class OneColumnFailureDataQualityService(BatchedRecordingDataQualityService):
    def _execute_quality_batch(self, table_fqn, columns, *, batch_index=0):
        self.batch_calls.append((table_fqn, list(columns), batch_index))
        if "BROKEN_FIELD" in columns:
            raise RuntimeError("SQL compilation error: unsupported expression for BROKEN_FIELD")
        values = {"Q_ROW_COUNT": 12}
        for index, column in enumerate(columns):
            values[f"Q_NULL_COUNT_{index}"] = 0
            values[f"Q_NULL_PERCENT_{index}"] = 0.0
        return values, f"query-{batch_index}", f"SELECT batched quality FROM {table_fqn}"


def test_batched_quality_recursively_isolates_one_bad_column(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.delenv("DATA_QUALITY_MEASUREMENT_MODE", raising=False)
    monkeypatch.setenv("DATA_QUALITY_BATCH_COLUMNS", "4")
    service = OneColumnFailureDataQualityService()
    profile = SimpleNamespace(tables=[SimpleNamespace(
        name="mixed", row_count=12, columns=[
            SimpleNamespace(name="A", data_type="NUMBER", nullable=True),
            SimpleNamespace(name="B", data_type="VARCHAR", nullable=True),
            SimpleNamespace(name="BROKEN_FIELD", data_type="BOOLEAN", nullable=True),
            SimpleNamespace(name="D", data_type="DATE", nullable=True),
        ],
    )])

    results = service.assess_tables({"mixed": '"DB"."CLEANED"."MIXED"'}, source_profile=profile)

    assert any(item["metric"] == "BATCHED_NULL_SCAN_SPLIT" and item["implementation"] == "recursive_column_batch_isolation" for item in results)
    bad_metrics = [item for item in results if item.get("column") == "BROKEN_FIELD" and item.get("metric") in {"NULL_COUNT", "NULL_PERCENT"}]
    assert len(bad_metrics) == 2
    assert all(item["status"] == "success" and item["implementation"] == "deterministic_sql_null_metric" for item in bad_metrics)
    # Only the isolated bad column takes the scalar fallback, not the whole batch.
    assert len(service.scalar_calls) == 2
    assert any(item.get("column") == "A" and item["metric"] == "NULL_COUNT" and item["status"] == "success" for item in results)
    assert any(item.get("column") == "D" and item["metric"] == "NULL_PERCENT" and item["status"] == "success" for item in results)
