import pytest

from app.artifacts.kpi_execution_binding import KPIExecutionBinding, KPIFieldBinding
from app.services.kpi.kpi_executor import KPIExecutor
from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
    KPIExecutionPlan,
    KPIExecutionStep,
)
from app.artifacts.kpi_join_plan import (
    KPIJoinType,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
    MartRelationship,
)
from app.services.kpi.kpi_join_planner import (
    KPIJoinPlanner,
)


def mart_plan():

    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="customer",
                object_type=MartObjectType.TABLE,
                source_table="CUSTOMERS",
                columns=[
                    MartColumn(
                        name="customer_id",
                        source_column="CUSTOMER_ID",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                ],
                primary_keys=["customer_id"],
                confidence=0.99,
            ),
            MartObject(
                name="order",
                object_type=MartObjectType.TABLE,
                source_table="ORDERS",
                columns=[
                    MartColumn(
                        name="order_id",
                        source_column="ORDER_ID",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="customer_id",
                        source_column="CUSTOMER_ID",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="revenue",
                        source_column="REVENUE",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["order_id"],
                confidence=0.99,
            ),
        ],
        relationships=[
            MartRelationship(
                source_object="customer",
                target_object="order",
                relationship_type="one_to_many",
                source_key=["customer_id"],
                target_key=["customer_id"],
                confidence=0.98,

            )
        ],
    )


def execution_plan():

    return KPIExecutionPlan(
        kpi_name="revenue_per_customer",
        capability=KPIExecutionOperation.RATIO,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.SUM,
                fields=["order.revenue"],
            ),
            KPIExecutionStep(
                operation=KPIExecutionOperation.COUNT_DISTINCT,
                fields=["customer.customer_id"],
            ),
        ],
        formula=(
            "SUM(order.revenue) / "
            "COUNT(DISTINCT customer.customer_id)"
        ),
        computable=True,
    )


def test_builds_join_path():

    result = KPIJoinPlanner().plan(
        execution_plan(),
        mart_plan(),
        "AUTO_ANALYTICS_DB",
        "CURATED",
    )

    assert result.kpi_name == (
        "revenue_per_customer"
    )

    assert result.source.base_table == "order"

    # Cross-table ratios aggregate numerator and denominator independently to
    # avoid join fan-out. Their execution source intentionally has no row join.
    assert result.source.joins == []


def test_single_table_requires_no_join():

    plan = KPIExecutionPlan(
        kpi_name="revenue",
        capability=KPIExecutionOperation.SUM,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.SUM,
                fields=["order.revenue"],
            )
        ],
        formula="SUM(order.revenue)",
        computable=True,
    )

    result = KPIJoinPlanner().plan(
        plan,
        mart_plan(),
        "AUTO_ANALYTICS_DB",
        "CURATED",
    )

    assert result.source.base_table == "order"
    assert result.source.joins == []


def test_unconnected_object_rejected():

    plan = KPIExecutionPlan(
        kpi_name="bad_kpi",
        capability=KPIExecutionOperation.DERIVED,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.SUM,
                fields=["order.revenue"],
            ),
            KPIExecutionStep(
                operation=KPIExecutionOperation.COUNT,
                fields=["customer.customer_id"],
            ),
        ],
        formula="SUM(order.revenue) / COUNT(customer.customer_id)",
        computable=True,
    )

    broken = mart_plan()
    broken.relationships = []

    with pytest.raises(ValueError) as exc:

        KPIJoinPlanner().plan(
            plan,
            broken,
            "AUTO_ANALYTICS_DB",
            "CURATED",
        )

    assert "Unable to construct join path" in (
        str(exc.value)
    )


def test_logical_to_physical_mapping_is_preserved_for_join_sql_plan():
    plan = mart_plan()
    plan.objects[0].physical_name = "DIM_CUSTOMERS_V3"
    plan.objects[1].physical_name = "FACT_ORDERS_V7"

    result = KPIJoinPlanner().plan(
        execution_plan(), plan, "AUTO_ANALYTICS_DB", "CURATED"
    )

    assert result.source.base_table == "FACT_ORDERS_V7"
    # Ratio operands are independently aggregated from their physical source
    # tables, so join planning must not materialize a fan-out-prone row join.
    assert result.source.joins == []


def test_generated_sql_uses_physical_names_after_logical_join_planning():
    plan = mart_plan()
    plan.objects[0].physical_name = "DIM_CUSTOMERS_V3"
    plan.objects[1].physical_name = "FACT_ORDERS_V7"
    logical_plan = execution_plan()
    join_plan = KPIJoinPlanner().plan(
        logical_plan, plan, "AUTO_ANALYTICS_DB", "CURATED"
    )
    binding = KPIExecutionBinding(
        kpi_name=logical_plan.kpi_name,
        fields=[
            KPIFieldBinding(
                logical_field="order.revenue",
                database="AUTO_ANALYTICS_DB",
                schema_name="CURATED",
                table="FACT_ORDERS_V7",
                column="revenue",
            ),
            KPIFieldBinding(
                logical_field="customer.customer_id",
                database="AUTO_ANALYTICS_DB",
                schema_name="CURATED",
                table="DIM_CUSTOMERS_V3",
                column="customer_id",
            ),
        ],
    )

    sql = KPIExecutor(connection=None).compile_sql(
        logical_plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        join_plan=join_plan,
        binding=binding,
    )

    assert 'FROM "AUTO_ANALYTICS_DB"."CURATED"."FACT_ORDERS_V7"' in sql
    assert "WITH numerator_aggregate" in sql
    assert '"DIM_CUSTOMERS_V3"' in sql
    assert "INNER JOIN" not in sql
    assert '"FACT_ORDERS_V7"."revenue"' in sql
    assert '"DIM_CUSTOMERS_V3"."customer_id"' in sql
    assert '"CURATED"."order"' not in sql


def test_cross_table_ratio_is_planned_as_independent_aggregates_not_a_join():
    from app.artifacts.kpi_execution_binding import KPIExecutionBinding, KPIFieldBinding
    from app.artifacts.kpi_execution_plan import KPIExecutionOperation
    from app.services.kpi.kpi_executor import KPIExecutor

    plan = KPIExecutionPlan(
        kpi_name="cross_table_ratio",
        capability=KPIExecutionOperation.RATIO,
        steps=[
            KPIExecutionStep(operation=KPIExecutionOperation.COUNT_DISTINCT, fields=["order.order_id"]),
            KPIExecutionStep(operation=KPIExecutionOperation.COUNT_DISTINCT, fields=["customer.customer_id"]),
        ],
        formula="COUNT(DISTINCT order.order_id) / COUNT(DISTINCT customer.customer_id)",
        computable=True,
    )
    binding = KPIExecutionBinding(kpi_name="cross_table_ratio", fields=[
        KPIFieldBinding(logical_field="order.order_id", database="AUTO_ANALYTICS_DB", schema_name="CURATED", table="ORDERS", column="ORDER_ID"),
        KPIFieldBinding(logical_field="customer.customer_id", database="AUTO_ANALYTICS_DB", schema_name="CURATED", table="CUSTOMERS", column="CUSTOMER_ID"),
    ])
    join_plan = KPIJoinPlanner().plan(plan, mart_plan(), "AUTO_ANALYTICS_DB", "CURATED")
    assert join_plan.source.joins == []
    sql = KPIExecutor(connection=None).compile_sql(plan, "AUTO_ANALYTICS_DB", "CURATED", join_plan=join_plan, binding=binding)
    assert "WITH numerator_aggregate" in sql
    assert '"ORDERS"' in sql and '"CUSTOMERS"' in sql
    assert "INNER JOIN" not in sql and " LEFT JOIN " not in sql


def test_join_planner_rejects_competing_relationships_for_same_entity_pair():
    from app.artifacts.kpi_execution_plan import KPIExecutionOperation
    from app.artifacts.mart_plan import MartRelationship

    ambiguous = mart_plan()
    ambiguous.relationships.append(MartRelationship(
        source_object="customer", target_object="order", relationship_type="one_to_many",
        source_key=["customer_id"], target_key=["customer_id"], confidence=0.90,
    ))
    plan = KPIExecutionPlan(
        kpi_name="ambiguous_join_metric", capability=KPIExecutionOperation.SUM,
        steps=[KPIExecutionStep(operation=KPIExecutionOperation.SUM, fields=["order.revenue"]),
               KPIExecutionStep(operation=KPIExecutionOperation.COUNT, fields=["customer.customer_id"])],
        formula="SUM(order.revenue) + COUNT(customer.customer_id)", computable=True,
    )
    with pytest.raises(ValueError, match="Ambiguous join path"):
        KPIJoinPlanner().plan(plan, ambiguous, "AUTO_ANALYTICS_DB", "CURATED")
