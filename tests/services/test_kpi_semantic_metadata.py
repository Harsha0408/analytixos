from app.artifacts.kpi_catalog import KPIDefinition, KPIStatus
from app.artifacts.kpi_capability import KPICapability


def _kpi(**overrides):
    values = dict(
        name="Total Sales", description="Total sales value", formula="SUM(orders.sales)",
        required_fields=["ORDERS.SALES"], capability=KPICapability.SUM,
        status=KPIStatus.CANDIDATE, confidence=0.9, computable=True,
        metric_type="amount", unit="USD", measure_concept="Sales value",
        grain="order", intent_filters=["completed orders"],
        join_relationships=[{"left_entity": "orders", "left_key": "customer_id", "right_entity": "customers", "right_key": "customer_id", "cardinality": "many_to_one"}],
    )
    values.update(overrides)
    return KPIDefinition(**values)


def test_semantic_fingerprint_is_name_independent_but_includes_grain_filters_and_joins():
    base = _kpi()
    renamed = _kpi(name="Sales total")
    assert base.semantic_fingerprint == renamed.semantic_fingerprint
    assert base.semantic_fingerprint != _kpi(grain="customer").semantic_fingerprint
    assert base.semantic_fingerprint != _kpi(intent_filters=["all orders"]).semantic_fingerprint
    assert base.semantic_fingerprint != _kpi(join_relationships=[]).semantic_fingerprint
    assert base.semantic_identity["unit"] == "usd"
