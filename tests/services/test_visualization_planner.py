from app.artifacts.mart_plan import MartColumn, MartObject, MartObjectType, MartPlan
from app.services.analytics.visualization_planner import VisualizationPlanner
from app.artifacts.source_profile import SourceProfile, TableProfile, ColumnProfile
from app.state.platform_state import PlatformFactoryState


def test_visualization_planner_does_not_infer_time_series_without_temporal_evidence():
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="events",
            physical_name="P_EVENTS",
            object_type=MartObjectType.TABLE,
            source_table="events",
            columns=[
                MartColumn(name="EVENT_DATE", source_column="EVENT_DATE", data_type="DATE", nullable=False),
                MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER", nullable=True),
            ],
            primary_keys=["EVENT_DATE"],
            confidence=0.9,
        )],
        relationships=[],
    )
    state = PlatformFactoryState(project_name="viz", mart_plan=plan)
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert not any(item.visualization_type.value == "line" for item in result.items)
    assert any(item.visualization_type.value == "histogram" for item in result.items)


def test_visualization_planner_suppresses_sparse_daily_time_series():
    profile = TableProfile(
        name="events",
        row_count=20,
        columns=[
            ColumnProfile(name="EVENT_DATE", data_type="datetime64[ns]", nullable=False, null_count=0,
                          distinct_count=20, min_value="2025-08-01 10:00:00", max_value="2025-08-03 18:00:00"),
            ColumnProfile(name="AMOUNT", data_type="int64", nullable=False, null_count=0, distinct_count=20),
        ],
    )
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="events", physical_name="P_EVENTS", object_type=MartObjectType.TABLE,
            source_table="events",
            columns=[
                MartColumn(name="EVENT_DATE", source_column="EVENT_DATE", data_type="datetime64[ns]", nullable=False),
                MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="int64", nullable=False),
            ], primary_keys=["EVENT_DATE"], confidence=0.9, model_role="fact",
        )], relationships=[],
    )
    state = PlatformFactoryState(project_name="viz", mart_plan=plan, source_profile=SourceProfile(source_type="csv", tables=[profile]))
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert not any(item.visualization_type.value == "line" for item in result.items)
    assert any(item.visualization_type.value == "histogram" for item in result.items)


def test_visualization_planner_is_driven_by_approved_kpis_and_preserves_metric_semantics():
    from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus
    from app.artifacts.kpi_capability import KPICapability

    profile = TableProfile(
        name="records",
        row_count=100,
        columns=[
            ColumnProfile(name="CREATED_AT", data_type="TIMESTAMP_NTZ", nullable=False, null_count=0,
                          distinct_count=10, min_value="2025-08-01 00:00:00", max_value="2025-08-10 00:00:00"),
            ColumnProfile(name="CATEGORY", data_type="VARCHAR", nullable=True, null_count=0,
                          distinct_count=3, sample_values=["A", "B", "C"]),
            ColumnProfile(name="VALUE", data_type="NUMBER", nullable=True, null_count=0,
                          distinct_count=80),
            ColumnProfile(name="RECORD_ID", data_type="VARCHAR", nullable=False, null_count=0,
                          distinct_count=100),
        ],
    )
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="records", physical_name="P_RECORDS", object_type=MartObjectType.TABLE,
            source_table="records",
            columns=[
                MartColumn(name="CREATED_AT", source_column="CREATED_AT", data_type="TIMESTAMP_NTZ", nullable=False),
                MartColumn(name="CATEGORY", source_column="CATEGORY", data_type="VARCHAR", nullable=True),
                MartColumn(name="VALUE", source_column="VALUE", data_type="NUMBER", nullable=True),
                MartColumn(name="RECORD_ID", source_column="RECORD_ID", data_type="VARCHAR", nullable=False),
            ],
            primary_keys=["RECORD_ID"], confidence=0.9, model_role="fact",
        )], relationships=[]
    )
    kpis = KPICatalog(kpis=[
        KPIDefinition(
            name="Total Value", description="Total observed value", formula="SUM(records.VALUE)",
            required_fields=["records.VALUE"], capability=KPICapability.SUM,
            status=KPIStatus.APPROVED, confidence=1.0, computable=True,
        ),
        KPIDefinition(
            name="Unique Records", description="Distinct record count", formula="COUNT(DISTINCT records.RECORD_ID)",
            required_fields=["records.RECORD_ID"], capability=KPICapability.COUNT_DISTINCT,
            status=KPIStatus.APPROVED, confidence=1.0, computable=True,
        ),
        KPIDefinition(
            name="Rejected Candidate", description="Not approved", formula="SUM(records.VALUE)",
            required_fields=["records.VALUE"], capability=KPICapability.SUM,
            status=KPIStatus.REJECTED, confidence=1.0, computable=True,
        ),
    ])
    state = PlatformFactoryState(
        project_name="viz",
        mart_plan=plan,
        source_profile=SourceProfile(source_type="csv", tables=[profile]),
        kpi_catalog=kpis,
    )
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert result.items
    assert all(item.kpi_name is None or item.kpi_name in {"Total Value", "Unique Records"} for item in result.items)
    assert any(item.kpi_name == "Unique Records" and item.aggregation == "count_distinct" for item in result.items)
    assert any(item.kpi_name == "Total Value" and item.aggregation == "sum" for item in result.items)
    assert not any(item.visualization_type.value == "pie" for item in result.items), "part-to-whole charts should require explicit share intent"
    assert len(result.items) >= 3, "the plan should provide multiple grounded views when suitable fields exist"
    assert all(item.x_column != "RECORD_ID" for item in result.items)


def test_visualization_planner_falls_back_to_observed_fields_when_approved_kpi_cannot_map():
    """An unusable KPI mapping must not leave an otherwise chartable dataset empty."""
    from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus
    from app.artifacts.kpi_capability import KPICapability

    profile = TableProfile(
        name="events", row_count=12,
        columns=[
            ColumnProfile(name="EVENT_DATE", data_type="TIMESTAMP_NTZ", nullable=False, null_count=0,
                          distinct_count=4, min_value="2025-08-01", max_value="2025-08-04"),
            ColumnProfile(name="CHANNEL", data_type="VARCHAR", nullable=False, null_count=0,
                          distinct_count=3, sample_values=["web", "mobile", "pos"]),
            ColumnProfile(name="AMOUNT", data_type="NUMBER", nullable=False, null_count=0,
                          distinct_count=8),
        ],
    )
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="events", physical_name="P_EVENTS", object_type=MartObjectType.TABLE,
            source_table="events",
            columns=[
                MartColumn(name="EVENT_DATE", source_column="EVENT_DATE", data_type="TIMESTAMP_NTZ", nullable=False),
                MartColumn(name="CHANNEL", source_column="CHANNEL", data_type="VARCHAR", nullable=False),
                MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER", nullable=False),
            ], primary_keys=["EVENT_DATE"], confidence=0.9, model_role="fact",
        )], relationships=[],
    )
    catalog = KPICatalog(kpis=[KPIDefinition(
        name="Unmappable KPI", description="A valid-looking KPI with an unmatched source",
        formula="SUM(missing.AMOUNT)", required_fields=["missing.AMOUNT"],
        capability=KPICapability.SUM, status=KPIStatus.APPROVED, confidence=1.0, computable=True,
    )])
    state = PlatformFactoryState(
        project_name="viz-fallback", mart_plan=plan,
        source_profile=SourceProfile(source_type="csv", tables=[profile]), kpi_catalog=catalog,
    )

    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert result.items
    assert any(item.visualization_type.value == "line" for item in result.items)
    assert any(item.visualization_type.value == "bar" for item in result.items)
    assert not any(item.visualization_type.value == "pie" for item in result.items), "schema-only candidates should remain comparison charts without explicit share intent"
    assert any(item.visualization_type.value == "histogram" for item in result.items)
    assert all(item.kpi_name is None for item in result.items)


def test_visualization_planner_matches_csv_profile_to_normalized_mart_source_name():
    """A .csv suffix or table-name normalization must not suppress Overview charts."""
    profile = TableProfile(
        name="transactions.csv", row_count=26,
        columns=[
            ColumnProfile(name="TXN_ID", data_type="VARCHAR", nullable=False, null_count=0,
                          distinct_count=26),
            ColumnProfile(name="CHANNEL", data_type="VARCHAR", nullable=False, null_count=0,
                          distinct_count=4, sample_values=["Mobile", "Web", "POS", "QR"]),
            ColumnProfile(name="AMOUNT", data_type="NUMBER", nullable=False, null_count=0,
                          distinct_count=20),
        ],
    )
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="Transaction", physical_name="P_TRANSACTIONS", object_type=MartObjectType.TABLE,
            source_table="transactions", columns=[
                MartColumn(name="TXN_ID", source_column="TXN_ID", data_type="VARCHAR", nullable=False),
                MartColumn(name="CHANNEL", source_column="CHANNEL", data_type="VARCHAR", nullable=False),
                MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER", nullable=False),
            ], primary_keys=["TXN_ID"], confidence=0.9, model_role="fact",
        )], relationships=[],
    )
    state = PlatformFactoryState(
        project_name="transaction-profile-alias",
        mart_plan=plan,
        source_profile=SourceProfile(source_type="csv", tables=[profile]),
    )

    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert result.items
    assert any(item.visualization_type.value == "bar" for item in result.items)


def test_planner_uses_raw_source_profile_and_generates_multiple_grounded_views_for_renamed_mart_object():
    profile = TableProfile(
        name="events_upload.csv", row_count=100,
        columns=[
            ColumnProfile(name="CATEGORY", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=3, sample_values=["A", "B", "C"]),
            ColumnProfile(name="REGION", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=4, sample_values=["N", "S", "E", "W"]),
            ColumnProfile(name="AMOUNT", data_type="NUMBER(12,2)", nullable=False, null_count=0, distinct_count=80),
            ColumnProfile(name="FEE", data_type="NUMBER(12,2)", nullable=False, null_count=0, distinct_count=50),
        ],
    )
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="EventRecord", physical_name="PILOT_FACT_EVENT_RECORD", object_type=MartObjectType.TABLE,
            source_table="events_upload.csv", columns=[
                MartColumn(name="CATEGORY", source_column="CATEGORY", data_type="VARCHAR", nullable=False),
                MartColumn(name="REGION", source_column="REGION", data_type="VARCHAR", nullable=False),
                MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER(12,2)", nullable=False),
                MartColumn(name="FEE", source_column="FEE", data_type="NUMBER(12,2)", nullable=False),
            ], primary_keys=["CATEGORY"], confidence=0.9, model_role="fact",
        )], relationships=[],
    )
    state = PlatformFactoryState(
        project_name="autonomous-views", mart_plan=plan,
        raw_source_profile=SourceProfile(source_type="csv", tables=[profile]),
    )
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert len(result.items) >= 5
    assert {item.visualization_type.value for item in result.items} >= {"bar", "histogram"}
    assert not any(item.visualization_type.value == "pie" for item in result.items), "a generic source profile does not express part-to-whole intent"
    assert all(item.table == "PILOT_FACT_EVENT_RECORD" for item in result.items)


def test_visualization_plan_includes_schema_driven_diagnostics():
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="events", physical_name="P_EVENTS", object_type=MartObjectType.TABLE,
            source_table="events", columns=[
                MartColumn(name="CATEGORY", source_column="CATEGORY", data_type="VARCHAR", nullable=True),
                MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER(12,2)", nullable=True),
            ], primary_keys=["CATEGORY"], confidence=0.9, model_role="fact",
        )], relationships=[],
    )
    state = PlatformFactoryState(project_name="diag", mart_plan=plan)
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert result.diagnostics
    summary = result.diagnostics[0]
    assert summary["eligible_model_objects"] == 1
    assert summary["planned_unique_charts"] == len(result.items)
    assert "object_evidence" in summary


def test_explicit_share_kpi_may_use_a_part_to_whole_chart_but_average_must_not():
    from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus
    from app.artifacts.kpi_capability import KPICapability

    profile = TableProfile(
        name="records", row_count=50,
        columns=[
            ColumnProfile(name="CATEGORY", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=3, sample_values=["A", "B", "C"]),
            ColumnProfile(name="AMOUNT", data_type="NUMBER", nullable=False, null_count=0, distinct_count=40),
        ],
    )
    obj = MartObject(
        name="records", physical_name="P_RECORDS", object_type=MartObjectType.TABLE,
        source_table="records", columns=[
            MartColumn(name="CATEGORY", source_column="CATEGORY", data_type="VARCHAR", nullable=False),
            MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER", nullable=False),
        ], primary_keys=["CATEGORY"], confidence=0.9, model_role="fact",
    )
    catalog = KPICatalog(kpis=[
        KPIDefinition(
            name="Share of Total Amount", description="Share of amount by category",
            formula="SUM(records.AMOUNT)", required_fields=["records.AMOUNT"],
            capability=KPICapability.SUM, status=KPIStatus.APPROVED, confidence=1.0, computable=True,
        ),
        KPIDefinition(
            name="Average Amount", description="Average amount by category",
            formula="AVG(records.AMOUNT)", required_fields=["records.AMOUNT"],
            capability=KPICapability.AVG, status=KPIStatus.APPROVED, confidence=1.0, computable=True,
        ),
    ])
    state = PlatformFactoryState(
        project_name="chart-semantics", mart_plan=MartPlan(schema_name="CURATED", objects=[obj], relationships=[]),
        source_profile=SourceProfile(source_type="csv", tables=[profile]), kpi_catalog=catalog,
    )
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    explicit_share = [item for item in result.items if item.kpi_name == "Share of Total Amount"]
    average = [item for item in result.items if item.kpi_name == "Average Amount"]
    assert any(item.visualization_type.value == "pie" for item in explicit_share)
    assert all(item.visualization_type.value != "pie" for item in average)


def _slm_portfolio_test_state():
    from app.artifacts.kpi_catalog import KPIDefinition, KPICatalog, KPIStatus
    from app.artifacts.kpi_capability import KPICapability

    profile = TableProfile(
        name="events.csv", row_count=100,
        columns=[
            ColumnProfile(name="CHANNEL", data_type="VARCHAR", nullable=False, null_count=0,
                          distinct_count=3, sample_values=["web", "mobile", "store"]),
            ColumnProfile(name="AMOUNT", data_type="NUMBER", nullable=True, null_count=2,
                          distinct_count=75, min_value="1", max_value="1000"),
            ColumnProfile(name="RECORD_ID", data_type="VARCHAR", nullable=False, null_count=0,
                          distinct_count=100),
        ],
    )
    obj = MartObject(
        name="events", physical_name="P_EVENTS", object_type=MartObjectType.TABLE,
        source_table="events.csv", logical_aliases=["events"],
        columns=[
            MartColumn(name="CHANNEL", source_column="CHANNEL", data_type="VARCHAR", nullable=False),
            MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER", nullable=True),
            MartColumn(name="RECORD_ID", source_column="RECORD_ID", data_type="VARCHAR", nullable=False),
        ], primary_keys=["RECORD_ID"], confidence=0.9, model_role="fact",
    )
    catalog = KPICatalog(kpis=[
        KPIDefinition(
            name="Total Value", description="Total observed amount", formula="SUM(events.AMOUNT)",
            required_fields=["events.AMOUNT"], capability=KPICapability.SUM,
            status=KPIStatus.APPROVED, confidence=0.95, computable=True, unit="unknown",
        ),
        KPIDefinition(
            name="Text Classification Result", description="Classification of an available text field",
            formula="TEXT_AI(events.DESCRIPTION)", required_fields=["events.DESCRIPTION"],
            capability=KPICapability.TEXT_AI, status=KPIStatus.APPROVED,
            confidence=0.8, computable=False,
        ),
    ])
    state = PlatformFactoryState(
        project_name="portfolio-test",
        mart_plan=MartPlan(schema_name="CURATED", objects=[obj], relationships=[]),
        source_profile=SourceProfile(source_type="csv", tables=[profile]),
        kpi_catalog=catalog,
    )
    return state


def test_portfolio_slm_receives_all_approved_kpis_and_returns_validated_plan(monkeypatch):
    import json
    from types import SimpleNamespace

    state = _slm_portfolio_test_state()
    # Exercise four-part qualification too; the planner must resolve the physical
    # column while matching its table leaf to the semantic object alias.
    state.kpi_catalog.kpis[0].required_fields = ["DB.CURATED.EVENTS.AMOUNT"]
    candidate = {
        "title": "Total Value by Channel", "kpi_name": "Total Value", "table": "events.csv",
        "chart_type": "bar", "x_column": "CHANNEL", "y_column": "AMOUNT",
        "aggregation": "sum", "grain": "", "reason": "Compare additive value across observed channels.",
        "priority": 1,
    }

    class Gateway:
        def __init__(self):
            self.calls = []

        def execute(self, sql, **kwargs):
            self.calls.append((sql, kwargs))
            return SimpleNamespace(rows=[[json.dumps({
                "charts": [candidate], "portfolio_summary": "One complementary category comparison."
            })]])

    gateway = Gateway()
    planner = VisualizationPlanner(connection=object(), gateway=gateway, model="test-model")
    monkeypatch.setenv("VISUALIZATION_PORTFOLIO_SLM_ENABLED", "1")
    result = planner.plan(state, "DB", "CURATED")

    assert len(gateway.calls) == 1
    prompt = gateway.calls[0][1]["params"][1]
    assert "Total Value" in prompt
    assert "Text Classification Result" in prompt, "all approved definitions must be considered, even when not chartable"
    assert result.items
    assert result.items[0].title == "Total Value by Channel"
    assert result.items[0].visualization_type.value == "bar"
    assert len(result.items) > 1, "a short Cortex portfolio should be supplemented from observed schema/profile data"
    assert any(item.visualization_type.value == "histogram" for item in result.items)
    assert result.diagnostics[0]["status"] == "used"
    assert result.diagnostics[0]["approved_kpis_considered"] == 2


def test_portfolio_slm_rejects_unknown_columns_then_uses_deterministic_fallback(monkeypatch):
    import json
    from types import SimpleNamespace

    state = _slm_portfolio_test_state()

    class Gateway:
        def execute(self, sql, **kwargs):
            return SimpleNamespace(rows=[[json.dumps({
                "charts": [{
                    "title": "Unsupported value breakdown", "kpi_name": "Total Value", "table": "events",
                    "chart_type": "bar", "x_column": "NOT_A_COLUMN", "y_column": "AMOUNT",
                    "aggregation": "sum", "grain": "", "reason": "unsupported field", "priority": 1,
                }],
                "portfolio_summary": "Candidate included an unknown field.",
            })]])

    monkeypatch.setenv("VISUALIZATION_PORTFOLIO_SLM_ENABLED", "1")
    result = VisualizationPlanner(connection=object(), gateway=Gateway()).plan(state, "DB", "CURATED")
    assert result.items, "deterministic fallback should still use source-grounded chart candidates"
    assert result.diagnostics[-1]["status"] == "fallback"
    assert any("unknown chart field" in msg for msg in result.diagnostics[-1]["rejected_recommendations"])


def test_visualization_planner_suppresses_high_null_auto_dimensions():
    profile = TableProfile(
        name="transactions", row_count=100,
        columns=[
            ColumnProfile(name="SPARSE_CAT", data_type="VARCHAR", nullable=True, null_count=96, distinct_count=2),
            ColumnProfile(name="HEALTHY_CAT", data_type="VARCHAR", nullable=True, null_count=0, distinct_count=3),
            ColumnProfile(name="AMOUNT", data_type="NUMBER", nullable=True, null_count=0, distinct_count=80),
            ColumnProfile(name="REFERENCE_CODE", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=100),
        ],
    )
    plan = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="transactions", physical_name="P_TRANSACTIONS", object_type=MartObjectType.TABLE,
            source_table="transactions",
            columns=[
                MartColumn(name="SPARSE_CAT", source_column="SPARSE_CAT", data_type="VARCHAR", nullable=True),
                MartColumn(name="HEALTHY_CAT", source_column="HEALTHY_CAT", data_type="VARCHAR", nullable=True),
                MartColumn(name="AMOUNT", source_column="AMOUNT", data_type="NUMBER", nullable=True),
                MartColumn(name="REFERENCE_CODE", source_column="REFERENCE_CODE", data_type="VARCHAR", nullable=False),
            ], primary_keys=["REFERENCE_CODE"], confidence=0.9, model_role="fact",
        )], relationships=[],
    )
    state = PlatformFactoryState(project_name="viz", mart_plan=plan,
                                 source_profile=SourceProfile(source_type="csv", tables=[profile]))
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert result.items
    assert all(item.x_column != "SPARSE_CAT" for item in result.items)
    assert any(item.x_column == "HEALTHY_CAT" for item in result.items)


def test_schema_fallback_uses_measure_semantics_and_builds_a_varied_chart_set():
    """Generic planner should avoid summing measurements such as age/rating."""
    profile = TableProfile(
        name="uploaded_data.csv", row_count=500,
        columns=[
            ColumnProfile(name="TRANSACTION_ID", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=500),
            ColumnProfile(name="DATE", data_type="DATE", nullable=False, null_count=0, distinct_count=450,
                          min_value="2023-01-01", max_value="2024-03-24"),
            ColumnProfile(name="MANUFACTURING_DATE", data_type="DATE", nullable=True, null_count=0, distinct_count=440,
                          min_value="2023-01-01", max_value="2024-03-24"),
            ColumnProfile(name="EXPIRY_DATE", data_type="DATE", nullable=True, null_count=0, distinct_count=440,
                          min_value="2023-01-01", max_value="2024-03-24"),
            ColumnProfile(name="STORE_ID", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=3,
                          sample_values=["A", "B", "C"]),
            ColumnProfile(name="PRODUCT", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=35),
            ColumnProfile(name="CATEGORY", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=7),
            ColumnProfile(name="TOTAL_BILL", data_type="NUMBER", nullable=False, null_count=0, distinct_count=450),
            ColumnProfile(name="PROFIT", data_type="NUMBER", nullable=False, null_count=0, distinct_count=400),
            ColumnProfile(name="CUSTOMER_AGE", data_type="NUMBER", nullable=True, null_count=5, distinct_count=60),
            ColumnProfile(name="CUSTOMER_RATING", data_type="NUMBER", nullable=True, null_count=5, distinct_count=5),
            ColumnProfile(name="DISCOUNT_PERCENTAGE", data_type="NUMBER", nullable=True, null_count=0, distinct_count=20),
        ],
    )
    columns = [
        MartColumn(name=name, source_column=name, data_type=dtype, nullable=nullable)
        for name, dtype, nullable in [
            ("TRANSACTION_ID", "VARCHAR", False), ("DATE", "DATE", False),
            ("MANUFACTURING_DATE", "DATE", True), ("EXPIRY_DATE", "DATE", True),
            ("STORE_ID", "VARCHAR", False), ("PRODUCT", "VARCHAR", False),
            ("CATEGORY", "VARCHAR", False), ("TOTAL_BILL", "NUMBER", False),
            ("PROFIT", "NUMBER", False), ("CUSTOMER_AGE", "NUMBER", True),
            ("CUSTOMER_RATING", "NUMBER", True), ("DISCOUNT_PERCENTAGE", "NUMBER", True),
        ]
    ]
    mart = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="UploadedData", physical_name="P_UPLOADED_DATA", object_type=MartObjectType.TABLE,
            source_table="uploaded_data.csv", columns=columns, primary_keys=["TRANSACTION_ID"],
            confidence=0.95, model_role="fact",
        )], relationships=[],
    )
    state = PlatformFactoryState(
        project_name="generic-chart-fallback", mart_plan=mart,
        source_profile=SourceProfile(source_type="csv", tables=[profile]),
    )
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert result.items
    assert any(item.visualization_type.value == "line" and item.x_column == "DATE" for item in result.items)
    assert not any(item.visualization_type.value == "line" and item.x_column in {"MANUFACTURING_DATE", "EXPIRY_DATE"} for item in result.items)
    assert any(item.visualization_type.value == "histogram" and item.x_column == "CUSTOMER_AGE" for item in result.items)
    assert any(item.visualization_type.value == "bar" and item.x_column == "PRODUCT" for item in result.items)
    grouped = next((item for item in result.items if item.visualization_type.value == "grouped_bar"), None)
    assert grouped is not None, "dense numeric schemas should consider a compatible multi-measure comparison"
    assert set(grouped.y_columns) == {"TOTAL_BILL", "PROFIT"}
    assert "UploadedData" not in grouped.title
    assert not any(item.y_column == "CUSTOMER_AGE" and item.aggregation == "sum" for item in result.items)
    assert len({item.visualization_type.value for item in result.items}) >= 3


def test_measure_family_pairing_is_generic_not_dataset_specific():
    from types import SimpleNamespace
    pair = VisualizationPlanner._compatible_measure_pair([
        SimpleNamespace(name="GROSS_AMOUNT"),
        SimpleNamespace(name="NET_AMOUNT"),
        SimpleNamespace(name="CUSTOMER_AGE"),
        SimpleNamespace(name="CONVERSION_RATE"),
    ])
    assert pair is not None
    assert {pair[0].name, pair[1].name} == {"GROSS_AMOUNT", "NET_AMOUNT"}
    assert pair[2:] == ("sum", "monetary")


def test_schema_fallback_measure_semantics_and_low_cardinality_key_dimensions():
    planner = VisualizationPlanner()
    assert planner._fallback_aggregation("Customer_Age") == "avg"
    assert planner._fallback_aggregation("Customer_Rating") == "avg"
    assert planner._fallback_aggregation("Discount_Percentage") == "avg"
    assert planner._fallback_aggregation("Unit_Price") == "avg"
    assert planner._fallback_aggregation("Total_Bill") == "sum"
    assert planner._fallback_aggregation("Waste_Cost") == "sum"
    assert planner._fallback_aggregation("Units_Sold") == "sum"
    assert planner._is_identifier("STORE_ID", distinct_count=3, row_count=500) is False
    assert planner._is_identifier("TRANSACTION_ID", distinct_count=500, row_count=500) is True


def test_visualization_planner_prefers_semantic_metric_order_and_date_for_overview():
    profile = TableProfile(
        name="sales_upload.csv", row_count=500,
        columns=[
            ColumnProfile(name="TRANSACTION_ID", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=500),
            ColumnProfile(name="DATE", data_type="DATE", nullable=False, null_count=0, distinct_count=450,
                          min_value="2023-01-01", max_value="2024-03-24"),
            ColumnProfile(name="MANUFACTURING_DATE", data_type="DATE", nullable=False, null_count=0, distinct_count=430,
                          min_value="2023-01-01", max_value="2024-03-24"),
            ColumnProfile(name="STORE_ID", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=3),
            ColumnProfile(name="PRODUCT", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=35),
            ColumnProfile(name="TOTAL_BILL", data_type="NUMBER", nullable=False, null_count=0, distinct_count=400),
            ColumnProfile(name="PROFIT", data_type="NUMBER", nullable=False, null_count=0, distinct_count=350),
            ColumnProfile(name="CUSTOMER_AGE", data_type="NUMBER", nullable=False, null_count=0, distinct_count=60),
        ],
    )
    names_types = [
        ("TRANSACTION_ID", "VARCHAR"), ("DATE", "DATE"),
        ("MANUFACTURING_DATE", "DATE"), ("STORE_ID", "VARCHAR"),
        ("PRODUCT", "VARCHAR"), ("TOTAL_BILL", "NUMBER"),
        ("PROFIT", "NUMBER"), ("CUSTOMER_AGE", "NUMBER"),
    ]
    mart = MartPlan(
        schema_name="CURATED",
        objects=[MartObject(
            name="Sales", physical_name="P_SALES", object_type=MartObjectType.TABLE,
            source_table="sales_upload.csv",
            columns=[MartColumn(name=name, source_column=name, data_type=dtype, nullable=False) for name, dtype in names_types],
            primary_keys=["TRANSACTION_ID"], confidence=0.95, model_role="fact",
        )], relationships=[],
    )
    state = PlatformFactoryState(
        project_name="generic-chart-priority", mart_plan=mart,
        source_profile=SourceProfile(source_type="csv", tables=[profile]),
    )
    result = VisualizationPlanner().plan(state, "DB", "CURATED")
    assert result.items
    assert result.items[0].y_column == "TOTAL_BILL"
    assert any(item.visualization_type.value == "line" and item.x_column == "DATE" and item.y_column == "TOTAL_BILL" for item in result.items)
    assert any(item.visualization_type.value == "bar" and item.x_column == "PRODUCT" for item in result.items)
