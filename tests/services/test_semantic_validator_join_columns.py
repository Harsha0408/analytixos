from app.artifacts.mart_plan import MartColumn, MartObject, MartObjectType, MartPlan, MartRelationship
from app.artifacts.semantic_model import (SemanticDimension, SemanticEntity, SemanticMetric, SemanticModel, SemanticRelationship)
from app.services.semantic_validator import SemanticValidator

def _model(join_expression):
    return SemanticModel(
        name="test", description="test",
        entities=[
            SemanticEntity(name="customers", table="customers_phys", dimensions=[SemanticDimension(name="customer id", column="customer_id")]),
            SemanticEntity(name="orders", table="orders_phys", dimensions=[SemanticDimension(name="order id", column="order_id")]),
        ],
        metrics=[SemanticMetric(name="sales", description="sales", expression="SUM(orders.net_sales)")],
        relationships=[SemanticRelationship(left_entity="customers", right_entity="orders", join_expression=join_expression)],
    )

def _plan():
    return MartPlan(schema_name="CURATED", objects=[
        MartObject(name="customers", physical_name="customers_phys", logical_aliases=["customers"], object_type=MartObjectType.TABLE, source_table="s1", columns=[MartColumn(name="customer_id", source_column="id", data_type="VARCHAR", nullable=False)], primary_keys=["customer_id"], confidence=1.0),
        MartObject(name="orders", physical_name="orders_phys", logical_aliases=["orders"], object_type=MartObjectType.TABLE, source_table="s2", columns=[MartColumn(name="order_id", source_column="id", data_type="VARCHAR", nullable=False), MartColumn(name="net_sales", source_column="sales", data_type="NUMBER", nullable=True), MartColumn(name="customer_id", source_column="customer", data_type="VARCHAR", nullable=False)], primary_keys=["order_id"], confidence=1.0),
    ], relationships=[MartRelationship(source_object="customers", target_object="orders", relationship_type="one_to_many", source_key=["customer_id"], target_key=["customer_id"], confidence=1.0)])

def test_semantic_validator_rejects_nonexistent_join_columns():
    result = SemanticValidator().validate(_model("customers.nonexistent = orders.customer_id"), _plan())
    assert result["status"] == "failed"
    assert any("missing join column" in issue for issue in result["issues"])

def test_semantic_validator_accepts_valid_qualified_join_columns():
    result = SemanticValidator().validate(_model("customers.customer_id = orders.customer_id"), _plan())
    assert result["status"] == "passed", result["issues"]


def _qualified_plan():
    return MartPlan(schema_name="CURATED", objects=[
        MartObject(
            name="FactTransaction",
            physical_name="CURATED.PILOT_DYNAMIC_FACT_TRANSACTION",
            logical_aliases=["TransactionEntity"],
            object_type=MartObjectType.TABLE,
            source_table="transactions",
            columns=[
                MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=True),
                MartColumn(name="txn_id", source_column="txn_id", data_type="VARCHAR", nullable=False),
                MartColumn(name="amount", source_column="amount", data_type="NUMBER", nullable=True),
            ],
            primary_keys=["txn_id"], confidence=1.0,
        ),
        MartObject(
            name="FactDispute",
            physical_name="CURATED.PILOT_DYNAMIC_FACT_DISPUTE",
            logical_aliases=["DisputeEntity"],
            object_type=MartObjectType.TABLE,
            source_table="disputes",
            columns=[
                MartColumn(name="customer_id", source_column="customer_id", data_type="VARCHAR", nullable=True),
                MartColumn(name="txn_id", source_column="txn_id", data_type="VARCHAR", nullable=True),
                MartColumn(name="dispute_id", source_column="dispute_id", data_type="VARCHAR", nullable=False),
            ],
            primary_keys=["dispute_id"], confidence=1.0,
        ),
    ], relationships=[])


def _qualified_model(join_expression):
    return SemanticModel(
        name="qualified-test", description="fully qualified physical references",
        entities=[
            SemanticEntity(name="TransactionEntity", table="CURATED.PILOT_DYNAMIC_FACT_TRANSACTION", dimensions=[
                SemanticDimension(name="Transaction ID", column="txn_id")
            ]),
            SemanticEntity(name="DisputeEntity", table="CURATED.PILOT_DYNAMIC_FACT_DISPUTE", dimensions=[
                SemanticDimension(name="Dispute ID", column="dispute_id")
            ]),
        ],
        metrics=[SemanticMetric(name="Transaction Count", description="count transactions", expression="COUNT(TransactionEntity.txn_id)")],
        relationships=[SemanticRelationship(left_entity="TransactionEntity", right_entity="DisputeEntity", join_expression=join_expression)],
    )


def test_semantic_validator_accepts_schema_qualified_physical_join_names():
    model = _qualified_model(
        "CURATED.PILOT_DYNAMIC_FACT_TRANSACTION.customer_id = CURATED.PILOT_DYNAMIC_FACT_DISPUTE.customer_id"
    )
    result = SemanticValidator().validate(model, _qualified_plan())
    assert result["status"] == "passed", result["issues"]


def test_semantic_validator_accepts_reversed_fully_qualified_join_sides():
    model = _qualified_model(
        '"CURATED"."PILOT_DYNAMIC_FACT_DISPUTE"."txn_id" = "CURATED"."PILOT_DYNAMIC_FACT_TRANSACTION"."txn_id"'
    )
    result = SemanticValidator().validate(model, _qualified_plan())
    assert result["status"] == "passed", result["issues"]


def test_semantic_validator_rejects_fully_qualified_wrong_join_object():
    model = _qualified_model(
        "CURATED.PILOT_DYNAMIC_FACT_TRANSACTION.customer_id = CURATED.UNKNOWN_FACT.customer_id"
    )
    result = SemanticValidator().validate(model, _qualified_plan())
    assert result["status"] == "failed"
    assert any("cannot be resolved" in issue for issue in result["issues"])


def test_semantic_entity_names_resolve_through_their_declared_physical_table():
    plan = _qualified_plan()
    for obj in plan.objects:
        obj.logical_aliases = []
    result = SemanticValidator().validate(
        _qualified_model(
            "CURATED.PILOT_DYNAMIC_FACT_TRANSACTION.customer_id = CURATED.PILOT_DYNAMIC_FACT_DISPUTE.customer_id"
        ),
        plan,
    )
    assert result["status"] == "passed", result["issues"]
