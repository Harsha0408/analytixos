from app.artifacts.kpi_catalog import KPIStatus, KPIDefinition, KPICatalog
from app.artifacts.kpi_capability import KPICapability
from app.artifacts.semantic_model import (
    SemanticDimension, SemanticEntity, SemanticMetric, SemanticModel, SemanticRelationship,
)
from app.services.semantic_model_grounder import SemanticModelGrounder
from app.artifacts.mart_plan import MartColumn, MartObject, MartObjectType, MartPlan, MartRelationship
from app.services.semantic_validator import SemanticValidator


def _kpi_catalog():
    return KPICatalog(kpis=[
        KPIDefinition(
            name="Total Records",
            description="Count of records in the observed entity.",
            formula="COUNT(RecordEntity.record_id)",
            required_fields=["RecordEntity.record_id"],
            entity="RecordEntity",
            capability=KPICapability.COUNT,
            status=KPIStatus.APPROVED,
            confidence=0.99,
            computable=True,
        ),
        KPIDefinition(
            name="Average Amount",
            description="Mean amount per record.",
            formula="AVG(RecordEntity.amount)",
            required_fields=["RecordEntity.amount"],
            entity="RecordEntity",
            capability=KPICapability.AVG,
            status=KPIStatus.APPROVED,
            confidence=0.98,
            computable=True,
        ),
    ])



def _sales_transaction_catalog():
    return KPICatalog(kpis=[
        KPIDefinition(
            name="Distinct Transactions",
            description="Distinct transaction identifiers.",
            formula="COUNT(DISTINCT Sales Transaction.transaction_id)",
            required_fields=["Sales Transaction.transaction_id"],
            entity="Sales Transaction",
            capability=KPICapability.COUNT,
            status=KPIStatus.APPROVED,
            confidence=0.99,
            computable=True,
        )
    ])

def _semantic_model():
    return SemanticModel(
        name="model", description="test model",
        entities=[SemanticEntity(name="RecordEntity", table="RECORD_ENTITY", dimensions=[
            SemanticDimension(name="Record ID", column="record_id")
        ])],
        metrics=[SemanticMetric(name="Total Records", description="LLM paraphrase", expression="COUNT(*)")],
        relationships=[],
    )


def test_semantic_metrics_are_rebuilt_from_approved_kpi_contract():
    model = _semantic_model()
    report = SemanticModelGrounder.apply(model, _kpi_catalog())
    assert report["proposed_metrics"] == 1
    assert report["grounded_metrics"] == 2
    assert [(m.name, m.expression) for m in model.metrics] == [
        ("Total Records", "COUNT(RecordEntity.record_id)"),
        ("Average Amount", "AVG(RecordEntity.amount)"),
    ]


def test_semantic_grounder_does_not_include_unapproved_or_noncomputable_kpis():
    catalog = _kpi_catalog()
    catalog.kpis[1].status = KPIStatus.REJECTED
    catalog.kpis[1].computable = False
    model = _semantic_model()
    SemanticModelGrounder.apply(model, catalog)
    assert len(model.metrics) == 1
    assert model.metrics[0].name == "Total Records"


def test_semantic_grounder_fails_closed_without_approved_kpis():
    catalog = _kpi_catalog()
    for kpi in catalog.kpis:
        kpi.status = KPIStatus.REJECTED
    try:
        SemanticModelGrounder.apply(_semantic_model(), catalog)
    except ValueError as exc:
        assert "at least one approved" in str(exc)
    else:
        raise AssertionError("Grounder must not invent metrics without approved KPIs")


def test_grounded_semantic_metrics_pass_field_reference_validation():
    catalog = _kpi_catalog()
    model = _semantic_model()
    # Expand the physical contract to cover all approved KPI fields.
    plan = MartPlan(schema_name="CURATED", objects=[
        MartObject(
            name="RecordEntity", physical_name="RECORD_ENTITY", source_table="records",
            object_type=MartObjectType.TABLE,
            columns=[
                MartColumn(name="record_id", source_column="record_id", data_type="VARCHAR", nullable=False),
                MartColumn(name="amount", source_column="amount", data_type="NUMBER", nullable=True),
            ],
            primary_keys=["record_id"], confidence=0.99, logical_aliases=["RecordEntity"],
        )
    ], relationships=[])
    SemanticModelGrounder.apply(model, catalog)
    report = SemanticValidator().validate(model, plan)
    assert report["status"] == "passed", report["issues"]


def _multiword_single_object_plan():
    return MartPlan(schema_name="CURATED", objects=[
        MartObject(
            name="Sales Transaction", physical_name="FACT_SALES_TRANSACTION",
            logical_aliases=["Customer", "Product", "Promotion", "Inventory Snapshot", "Product Recommendation"],
            object_type=MartObjectType.TABLE, source_table="sales_source",
            columns=[
                MartColumn(name="transaction_id", source_column="transaction_id", data_type="VARCHAR", nullable=False),
                MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=True),
                MartColumn(name="product", source_column="product", data_type="VARCHAR", nullable=True),
                MartColumn(name="recommended_product", source_column="recommended_product", data_type="VARCHAR", nullable=True),
            ],
            primary_keys=["transaction_id"], confidence=0.99,
        )
    ], relationships=[])


def _multiword_single_object_model():
    table = "FACT_SALES_TRANSACTION"
    return SemanticModel(
        name="generic-single-source-model", description="multiple conceptual entities backed by one physical source",
        entities=[
            SemanticEntity(name="Sales Transaction", table=table, dimensions=[SemanticDimension(name="Transaction ID", column="transaction_id")]),
            SemanticEntity(name="Customer", table=table, dimensions=[SemanticDimension(name="Customer ID", column="customer_id")]),
            SemanticEntity(name="Product", table=table, dimensions=[SemanticDimension(name="Product", column="product")]),
            SemanticEntity(name="Promotion", table=table, dimensions=[SemanticDimension(name="Promotion Transaction ID", column="transaction_id")]),
            SemanticEntity(name="Inventory Snapshot", table=table, dimensions=[SemanticDimension(name="Inventory Transaction ID", column="transaction_id"), SemanticDimension(name="Inventory Product", column="product")]),
            SemanticEntity(name="Product Recommendation", table=table, dimensions=[SemanticDimension(name="Recommendation Transaction ID", column="transaction_id"), SemanticDimension(name="Recommended Product", column="recommended_product")]),
        ],
        metrics=[SemanticMetric(name="Distinct Transactions", description="distinct transaction count", expression="COUNT(DISTINCT Sales Transaction.transaction_id)")],
        relationships=[
            SemanticRelationship(left_entity="Sales Transaction", right_entity="Customer", join_expression="Sales Transaction.customer_id = Customer.customer_id"),
            SemanticRelationship(left_entity="Sales Transaction", right_entity="Product", join_expression="Sales Transaction.product = Product.product"),
            SemanticRelationship(left_entity="Sales Transaction", right_entity="Promotion", join_expression="Sales Transaction.transaction_id = Promotion.transaction_id"),
            SemanticRelationship(left_entity="Sales Transaction", right_entity="Inventory Snapshot", join_expression="Sales Transaction.transaction_id = Inventory Snapshot.transaction_id"),
            SemanticRelationship(left_entity="Sales Transaction", right_entity="Product Recommendation", join_expression="Sales Transaction.transaction_id = Product Recommendation.transaction_id"),
            SemanticRelationship(left_entity="Inventory Snapshot", right_entity="Product", join_expression="Inventory Snapshot.product = Product.product"),
            SemanticRelationship(left_entity="Product Recommendation", right_entity="Product", join_expression="Product Recommendation.recommended_product = Product.product"),
        ],
    )


def test_grounder_discards_unbacked_conceptual_relationships_for_single_physical_source():
    model = _multiword_single_object_model()
    report = SemanticModelGrounder.apply(model, _sales_transaction_catalog(), mart_plan=_multiword_single_object_plan())
    relationship_report = report["relationship_grounding"]
    assert relationship_report["proposed_relationships"] == 7
    assert relationship_report["grounded_relationships"] == 0
    assert len(relationship_report["discarded_relationships"]) == 7
    assert model.relationships == []
    # Grounding relationships must not remove schema-backed KPI fields.
    assert any("Sales Transaction.transaction_id" in metric.expression for metric in model.metrics)
    validation = SemanticValidator().validate(model, _multiword_single_object_plan())
    assert validation["status"] == "passed", validation["issues"]


def test_grounder_rebuilds_join_from_declared_physical_keys_and_quotes_multiword_names():
    plan = MartPlan(schema_name="CURATED", objects=[
        MartObject(
            name="Sales Transaction", physical_name="FACT_SALES_TRANSACTION", logical_aliases=[],
            object_type=MartObjectType.TABLE, source_table="sales_source",
            columns=[MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=False), MartColumn(name="transaction_id", source_column="transaction_id", data_type="VARCHAR", nullable=False)],
            primary_keys=["transaction_id"], confidence=0.99,
        ),
        MartObject(
            name="Customer Dimension", physical_name="DIM_CUSTOMER", logical_aliases=[],
            object_type=MartObjectType.TABLE, source_table="customer_source",
            columns=[MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=False)],
            primary_keys=["customer_id"], confidence=0.99,
        ),
    ], relationships=[MartRelationship(source_object="Sales Transaction", target_object="Customer Dimension", relationship_type="many_to_one", source_key=["customer_id"], target_key=["customer_id"], confidence=0.99)])
    model = SemanticModel(
        name="sales-model", description="model with a physical relationship",
        entities=[
            SemanticEntity(name="Sales Transaction", table="FACT_SALES_TRANSACTION", dimensions=[SemanticDimension(name="Customer ID", column="customer_id")]),
            SemanticEntity(name="Customer Dimension", table="DIM_CUSTOMER", dimensions=[SemanticDimension(name="Customer ID", column="customer_id")]),
        ],
        metrics=[SemanticMetric(name="Total Transactions", description="distinct transactions", expression="COUNT(DISTINCT Sales Transaction.transaction_id)")],
        relationships=[SemanticRelationship(left_entity="Sales Transaction", right_entity="Customer Dimension", join_expression="Sales Transaction.customer_id = Customer Dimension.customer_id")],
    )
    report = SemanticModelGrounder.apply(model, _sales_transaction_catalog(), mart_plan=plan)
    assert report["relationship_grounding"]["grounded_relationships"] == 1
    assert len(model.relationships) == 1
    assert model.relationships[0].join_expression == '"Sales Transaction"."customer_id" = "Customer Dimension"."customer_id"'
    validation = SemanticValidator().validate(model, plan)
    assert validation["status"] == "passed", validation["issues"]


def test_grounder_and_validator_support_composite_physical_relationship_keys():
    plan = MartPlan(schema_name="CURATED", objects=[
        MartObject(
            name="Order Header", physical_name="ORDER_HEADER", logical_aliases=[],
            object_type=MartObjectType.TABLE, source_table="headers",
            columns=[
                MartColumn(name="order_id", source_column="order_id", data_type="VARCHAR", nullable=False),
                MartColumn(name="tenant_id", source_column="tenant_id", data_type="VARCHAR", nullable=False),
            ], primary_keys=["order_id"], confidence=0.99,
        ),
        MartObject(
            name="Order Line", physical_name="ORDER_LINE", logical_aliases=[],
            object_type=MartObjectType.TABLE, source_table="lines",
            columns=[
                MartColumn(name="order_id", source_column="order_id", data_type="VARCHAR", nullable=False),
                MartColumn(name="tenant_id", source_column="tenant_id", data_type="VARCHAR", nullable=False),
                MartColumn(name="line_id", source_column="line_id", data_type="VARCHAR", nullable=False),
            ], primary_keys=["line_id"], confidence=0.99,
        ),
    ], relationships=[MartRelationship(
        source_object="Order Header", target_object="Order Line",
        relationship_type="one_to_many", source_key=["tenant_id", "order_id"],
        target_key=["tenant_id", "order_id"], confidence=0.99,
    )])
    catalog = KPICatalog(kpis=[KPIDefinition(
        name="Distinct Orders", description="Distinct order identifiers.",
        formula="COUNT(DISTINCT Order Header.order_id)",
        required_fields=["Order Header.order_id"], entity="Order Header",
        capability=KPICapability.COUNT, status=KPIStatus.APPROVED,
        confidence=0.99, computable=True,
    )])
    model = SemanticModel(
        name="orders-model", description="composite-key test",
        entities=[
            SemanticEntity(name="Order Header", table="ORDER_HEADER", dimensions=[SemanticDimension(name="Order ID", column="order_id")]),
            SemanticEntity(name="Order Line", table="ORDER_LINE", dimensions=[SemanticDimension(name="Line ID", column="line_id")]),
        ],
        metrics=[SemanticMetric(name="Distinct Orders", description="old draft", expression="COUNT(*)")],
        relationships=[SemanticRelationship(
            left_entity="Order Header", right_entity="Order Line",
            join_expression="Order Header.order_id = Order Line.order_id",
        )],
    )
    SemanticModelGrounder.apply(model, catalog, mart_plan=plan)
    assert " AND " in model.relationships[0].join_expression
    assert '"Order Header"."tenant_id"' in model.relationships[0].join_expression
    assert '"Order Line"."order_id"' in model.relationships[0].join_expression
    validation = SemanticValidator().validate(model, plan)
    assert validation["status"] == "passed", validation["issues"]
