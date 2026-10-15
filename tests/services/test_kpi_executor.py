from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
    KPIExecutionPlan,
    KPIExecutionStep,
    KPIWindowFunction,
)
from app.services.kpi.kpi_executor import KPIExecutor
from app.artifacts.kpi_execution_result import (
    KPIExecutionResult,
    KPIExecutionStatus,
)
from app.artifacts.kpi_execution_binding import (
    KPIExecutionBinding,
    KPIFieldBinding,
)


def make_plan(
    capability,
    fields,
    formula,
    expression=None,
    condition=None,
):
    return KPIExecutionPlan(
        kpi_name="test_kpi",
        capability=capability,
        steps=[
            KPIExecutionStep(
                operation=capability,
                fields=fields,
                expression=expression,
                condition=condition,
            )
        ],
        formula=formula,
        computable=True,
    )


def make_binding(
    kpi_name="test_kpi",
    fields=None,
):
    fields = fields or [
        "review.review_id"
    ]

    bindings = []

    for field in fields:
        table, column = field.split(".", 1)

        bindings.append(
            KPIFieldBinding(
                logical_field=field,
                database="AUTO_ANALYTICS_DB",
                schema_name="CURATED",
                table=table,
                column=column,
            )
        )

    return KPIExecutionBinding(
        kpi_name=kpi_name,
        fields=bindings,
    )


class FakeCursor:

    def __init__(self):
        self.executed = []
        self.closed = False

    def execute(
        self,
        query,
        params=None,
    ):
        self.executed.append(
            (query, params)
        )

    def fetchone(self):
        return (42,)

    def fetchall(self):
        # Grouped result queries use multiple rows; scalar KPI queries return
        # one scalar row through the connector.
        last_query = self.executed[-1][0].upper() if self.executed else ""
        if "COUNT(" in last_query and "GROUP BY" not in last_query:
            return [(42,)]
        return [
            ("web", 0.60),
            ("mobile", 0.40),
        ]

    @property
    def description(self):
        return [("CHANNEL",), ("disputes_by_channel_rate",)]

    def close(self):
        self.closed = True


class FakeConnection:

    def __init__(self):
        self.cursor_instance = FakeCursor()

    def cursor(self):
        return self.cursor_instance


def test_count_sql():

    plan = make_plan(
        KPIExecutionOperation.COUNT,
        ["review.review_id"],
        "COUNT(review.review_id)",
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    sql = executor.compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            fields=["review.review_id"]
        ),
    )

    assert "COUNT(" in sql
    assert '"review"."review_id"' in sql
    assert "AUTO_ANALYTICS_DB" in sql
    assert "CURATED" in sql


def test_sum_sql():

    plan = make_plan(
        KPIExecutionOperation.SUM,
        ["order.revenue"],
        "SUM(order.revenue)",
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    sql = executor.compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            fields=["order.revenue"]
        ),
    )

    assert "SUM(" in sql
    assert '"order"."revenue"' in sql


def test_avg_sql():

    plan = make_plan(
        KPIExecutionOperation.AVG,
        ["review.rating"],
        "AVG(review.rating)",
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    sql = executor.compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            fields=["review.rating"]
        ),
    )

    assert "AVG(" in sql
    assert '"review"."rating"' in sql


def test_count_distinct_sql():

    plan = make_plan(
        KPIExecutionOperation.COUNT_DISTINCT,
        ["restaurant.name"],
        "COUNT(DISTINCT restaurant.name)",
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    sql = executor.compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            fields=["restaurant.name"]
        ),
    )

    assert "COUNT(DISTINCT" in sql
    assert '"restaurant"."name"' in sql


def test_conditional_count_sql():

    plan = KPIExecutionPlan(
        kpi_name="high_rating_reviews",
        capability=(
            KPIExecutionOperation.CONDITIONAL_COUNT
        ),
        steps=[
            KPIExecutionStep(
                operation=(
                    KPIExecutionOperation.CONDITIONAL_COUNT
                ),
                fields=["review.rating"],
                condition="review.rating >= 4",
            )
        ],
        formula="COUNT_IF(review.rating >= 4)",
        computable=True,
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    sql = executor.compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            kpi_name="high_rating_reviews",
            fields=["review.rating"],
        ),
    )

    assert "COUNT_IF(" in sql
    assert '"review"."rating" >= 4' in sql
    assert "review.rating >= 4" not in sql


def test_conditional_count_step_inside_ratio_is_supported():
    plan = KPIExecutionPlan(
        kpi_name="success_rate",
        capability=KPIExecutionOperation.RATIO,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.CONDITIONAL_COUNT,
                fields=["transaction.status"],
                condition="transaction.status = 'SUCCESS'",
            ),
            KPIExecutionStep(
                operation=KPIExecutionOperation.COUNT,
                fields=["transaction.transaction_id"],
            ),
        ],
        formula="COUNT_IF(transaction.status = 'SUCCESS') / COUNT(transaction.transaction_id)",
        computable=True,
    )
    binding = make_binding(kpi_name="success_rate", fields=["transaction.status", "transaction.transaction_id"])
    sql = KPIExecutor(FakeConnection()).compile_sql(
        plan, "AUTO_ANALYTICS_DB", "CURATED", binding=binding,
    )
    assert "COUNT_IF(\"transaction\".\"status\" = 'SUCCESS')" in sql
    assert "NULLIF" in sql


def test_window_function_compiles_with_bound_partition_and_order_fields():
    plan = KPIExecutionPlan(
        kpi_name="transaction_rank",
        capability=KPIExecutionOperation.WINDOW,
        steps=[KPIExecutionStep(
            operation=KPIExecutionOperation.WINDOW,
            fields=["transaction.amount", "transaction.customer_id"],
            window_function=KPIWindowFunction.ROW_NUMBER,
            partition_by=["transaction.customer_id"],
            order_by=["transaction.amount"],
            order_directions=["desc"],
        )],
        formula="ROW_NUMBER() OVER (PARTITION BY transaction.customer_id ORDER BY transaction.amount DESC)",
        computable=True,
    )
    sql = KPIExecutor(FakeConnection()).compile_sql(
        plan, "AUTO_ANALYTICS_DB", "CURATED",
        binding=make_binding(kpi_name="transaction_rank", fields=["transaction.amount", "transaction.customer_id"]),
    )
    assert "ROW_NUMBER() OVER (PARTITION BY \"transaction\".\"customer_id\" ORDER BY \"transaction\".\"amount\" DESC)" in sql
    assert 'AS "transaction_rank"' in sql


def test_nested_aggregation_compiles_to_cte():
    plan = KPIExecutionPlan(
        kpi_name="average_daily_revenue",
        capability=KPIExecutionOperation.NESTED_AGGREGATION,
        steps=[KPIExecutionStep(
            operation=KPIExecutionOperation.NESTED_AGGREGATION,
            fields=["orders.order_date", "orders.revenue"],
            group_by=["orders.order_date"],
            aggregation=KPIExecutionOperation.SUM,
            expression="avg",
        )],
        formula="AVG(SUM(orders.revenue))",
        computable=True,
    )
    sql = KPIExecutor(FakeConnection()).compile_sql(
        plan, "AUTO_ANALYTICS_DB", "CURATED",
        binding=make_binding(kpi_name="average_daily_revenue", fields=["orders.order_date", "orders.revenue"]),
    )
    assert sql.startswith('WITH "__kpi_grouped_stage" AS (')
    assert 'SUM("orders"."revenue")' in sql
    assert 'AVG("__MEASURE")' in sql


def test_execute_returns_result():

    connection = FakeConnection()

    plan = make_plan(
        KPIExecutionOperation.COUNT,
        ["review.review_id"],
        "COUNT(review.review_id)",
    )

    result = KPIExecutor(
        connection
    ).execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            fields=["review.review_id"]
        ),
    )

    assert result.kpi_name == "test_kpi"
    assert result.value == 42
    assert "COUNT(" in result.sql
    assert connection.cursor_instance.closed is True


def test_non_computable_plan_rejected():

    plan = make_plan(
        KPIExecutionOperation.COUNT,
        ["review.review_id"],
        "COUNT(review.review_id)",
    )

    plan.computable = False

    executor = KPIExecutor(
        FakeConnection()
    )

    result = executor.execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            fields=["review.review_id"]
        ),
    )
    assert result.status == KPIExecutionStatus.FAILED
    assert result.failure_stage == "binding"
    assert "non-computable" in (result.error_message or "")


def test_join_aware_ratio_sql():

    plan = KPIExecutionPlan(
        kpi_name="revenue_per_customer",
        capability=KPIExecutionOperation.RATIO,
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
        formula=(
            "SUM(order.revenue) / "
            "COUNT(customer.customer_id)"
        ),
        computable=True,
    )

    from app.artifacts.kpi_join_plan import (
        KPIJoinExecutionPlan,
        KPIJoinStep,
        KPIJoinType,
        KPIQuerySource,
    )

    join_plan = KPIJoinExecutionPlan(
        kpi_name="revenue_per_customer",
        source=KPIQuerySource(
            database="AUTO_ANALYTICS_DB",
            schema_name="CURATED",
            base_table="order",
            joins=[
                KPIJoinStep(
                    join_type=KPIJoinType.INNER,
                    left_table="order",
                    left_column="customer_id",
                    right_table="customer",
                    right_column="customer_id",
                )
            ],
        ),
        fields=[
            "order.revenue",
            "customer.customer_id",
        ],
    )

    binding = make_binding(
        kpi_name="revenue_per_customer",
        fields=[
            "order.revenue",
            "customer.customer_id",
        ],
    )

    sql = KPIExecutor(
        FakeConnection()
    ).compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        join_plan=join_plan,
        binding=binding,
    )

    assert "WITH numerator_aggregate" in sql
    assert "CROSS JOIN denominator_aggregate" in sql
    assert "INNER JOIN" not in sql
    assert 'FROM "AUTO_ANALYTICS_DB"."CURATED"."order"' in sql
    assert 'FROM "AUTO_ANALYTICS_DB"."CURATED"."customer"' in sql
    assert '"order"."revenue"' in sql
    assert '"customer"."customer_id"' in sql
    assert "SUM(" in sql
    assert "COUNT(" in sql


def test_execute_returns_execution_artifact():

    connection = FakeConnection()

    plan = make_plan(
        KPIExecutionOperation.COUNT,
        ["review.review_id"],
        "COUNT(review.review_id)",
    )

    result = KPIExecutor(
        connection
    ).execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            fields=["review.review_id"]
        ),
    )

    assert isinstance(
        result,
        KPIExecutionResult,
    )

    assert result.kpi_name == "test_kpi"
    assert result.status == KPIExecutionStatus.SUCCESS
    assert result.value == 42
    assert "COUNT(" in result.sql
    assert result.query_id is None
    assert result.error_message is None
    assert connection.cursor_instance.closed is True

def test_sql_uses_physical_bound_identifiers():

    plan = make_plan(
        KPIExecutionOperation.SUM,
        ["order.revenue"],
        "SUM(order.revenue)",
    )

    binding = KPIExecutionBinding(
        kpi_name="test_kpi",
        fields=[
            KPIFieldBinding(
                logical_field="order.revenue",
                database="AUTO_ANALYTICS_DB",
                schema_name="CURATED",
                table="ORDERS_PHYSICAL",
                column="TOTAL_REVENUE",
            )
        ],
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    sql = executor.compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=binding,
    )

    assert '"ORDERS_PHYSICAL"."TOTAL_REVENUE"' in sql

    # Logical field must never be emitted into SQL.
    assert "order.revenue" not in sql


def test_unbound_logical_field_is_rejected():

    plan = make_plan(
        KPIExecutionOperation.SUM,
        ["order.revenue"],
        "SUM(order.revenue)",
    )

    binding = KPIExecutionBinding(
        kpi_name="test_kpi",
        fields=[
            KPIFieldBinding(
                logical_field="order.amount",
                database="AUTO_ANALYTICS_DB",
                schema_name="CURATED",
                table="ORDERS",
                column="AMOUNT",
            )
        ],
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    try:
        executor.compile_sql(
            plan,
            "AUTO_ANALYTICS_DB",
            "CURATED",
            binding=binding,
        )

        assert False, (
            "Expected unbound logical field to be rejected"
        )

    except ValueError as exc:
        assert "missing fields" in str(exc)
        assert "order.revenue" in str(exc)


def test_binding_kpi_name_must_match_plan():

    plan = make_plan(
        KPIExecutionOperation.COUNT,
        ["review.review_id"],
        "COUNT(review.review_id)",
    )

    binding = make_binding(
        kpi_name="different_kpi",
        fields=["review.review_id"],
    )

    executor = KPIExecutor(
        FakeConnection()
    )

    result = executor.execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=binding,
    )
    assert result.status == KPIExecutionStatus.FAILED
    assert result.failure_stage == "binding"
    assert "does not match" in (result.error_message or "")


def test_grouped_aggregation_sql_never_emits_template_placeholder():
    plan = KPIExecutionPlan(
        kpi_name="disputes_by_channel_rate",
        capability=KPIExecutionOperation.GROUPED_AGGREGATION,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.GROUPED_AGGREGATION,
                fields=[
                    "Dispute.CHANNEL",
                    "Dispute.DISPUTE_ID",
                ],
                group_by=["Dispute.CHANNEL"],
            )
        ],
        formula=(
            "COUNT_IF(CHANNEL = <channel_value>) / "
            "COUNT(DISPUTE_ID)"
        ),
        computable=True,
    )

    executor = KPIExecutor(FakeConnection())

    sql = executor.compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            kpi_name="disputes_by_channel_rate",
            fields=[
                "Dispute.CHANNEL",
                "Dispute.DISPUTE_ID",
            ],
        ),
    )

    assert "GROUP BY" in sql
    assert '"Dispute"."CHANNEL"' in sql
    assert "COUNT(" in sql
    assert "<channel_value>" not in sql


def test_grouped_aggregation_returns_rows():
    connection = FakeConnection()

    plan = KPIExecutionPlan(
        kpi_name="disputes_by_channel_rate",
        capability=KPIExecutionOperation.GROUPED_AGGREGATION,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.GROUPED_AGGREGATION,
                fields=[
                    "Dispute.CHANNEL",
                    "Dispute.DISPUTE_ID",
                ],
                group_by=["Dispute.CHANNEL"],
            )
        ],
        formula=(
            "COUNT_IF(CHANNEL = <channel_value>) / "
            "COUNT(DISPUTE_ID)"
        ),
        computable=True,
    )

    result = KPIExecutor(connection).execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            kpi_name="disputes_by_channel_rate",
            fields=[
                "Dispute.CHANNEL",
                "Dispute.DISPUTE_ID",
            ],
        ),
    )

    assert result.status == KPIExecutionStatus.SUCCESS
    assert result.value == [
        {"CHANNEL": "web", "disputes_by_channel_rate": 0.60},
        {"CHANNEL": "mobile", "disputes_by_channel_rate": 0.40},
    ]


def test_grouped_sum_sql_is_domain_agnostic():
    plan = KPIExecutionPlan(
        kpi_name="revenue_by_region",
        capability=KPIExecutionOperation.GROUPED_AGGREGATION,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.GROUPED_AGGREGATION,
                fields=["order.region", "order.revenue"],
                group_by=["order.region"],
                aggregation=KPIExecutionOperation.SUM,
            )
        ],
        formula="SUM(order.revenue) by order.region",
        computable=True,
    )

    sql = KPIExecutor(FakeConnection()).compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            kpi_name="revenue_by_region",
            fields=["order.region", "order.revenue"],
        ),
    )

    assert "SUM(\"order\".\"revenue\")" in sql
    assert '"order"."region"' in sql
    assert "GROUP BY" in sql


def test_grouped_aggregation_preserves_date_grain():
    plan = KPIExecutionPlan(
        kpi_name="dispute_submission_trend",
        capability=KPIExecutionOperation.GROUPED_AGGREGATION,
        steps=[
            KPIExecutionStep(
                operation=KPIExecutionOperation.GROUPED_AGGREGATION,
                fields=[
                    "Dispute.CREATED_AT",
                    "Dispute.DISPUTE_ID",
                ],
                group_by=["Dispute.CREATED_AT"],
            )
        ],
        formula="COUNT(Dispute.DISPUTE_ID) grouped by DATE(Dispute.CREATED_AT)",
        computable=True,
    )

    sql = KPIExecutor(FakeConnection()).compile_sql(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(
            kpi_name="dispute_submission_trend",
            fields=[
                "Dispute.CREATED_AT",
                "Dispute.DISPUTE_ID",
            ],
        ),
    )

    assert 'DATE("Dispute"."CREATED_AT")' in sql
    assert 'GROUP BY DATE("Dispute"."CREATED_AT")' in sql


def test_conditional_sum_compiles_to_guarded_iff_aggregation():
    plan = KPIExecutionPlan(
        kpi_name="failed_amount",
        capability=KPIExecutionOperation.CONDITIONAL_SUM,
        steps=[KPIExecutionStep(
            operation=KPIExecutionOperation.CONDITIONAL_SUM,
            fields=["transaction.amount", "transaction.status"],
            condition="transaction.status = 'FAILED'",
        )],
        formula="SUM_IF(transaction.amount, transaction.status = 'FAILED')",
        computable=True,
    )
    binding = make_binding(
        kpi_name="failed_amount",
        fields=["transaction.amount", "transaction.status"],
    )
    sql = KPIExecutor(FakeConnection()).compile_sql(
        plan, "AUTO_ANALYTICS_DB", "CURATED", binding=binding,
    )
    assert """SUM(IFF("transaction"."status" = 'FAILED', "transaction"."amount", 0))""" in sql


def test_execution_input_failure_returns_failed_artifact_without_crashing_workflow():
    plan = make_plan(KPIExecutionOperation.COUNT, ["review.review_id"], "COUNT(review.review_id)")
    result = KPIExecutor(FakeConnection()).execute(
        plan, "AUTO_ANALYTICS_DB", "CURATED",
        binding=make_binding(kpi_name="not_test_kpi", fields=["review.review_id"]),
    )
    assert result.status == KPIExecutionStatus.FAILED
    assert result.failure_stage == "binding"
    assert "does not match" in (result.error_message or "")


def test_execution_result_preserves_plan_and_binding_fingerprints():
    plan = make_plan(KPIExecutionOperation.COUNT, ["review.review_id"], "COUNT(review.review_id)")
    plan.metric_type = "count"
    executor = KPIExecutor(FakeConnection())
    result = executor.execute(
        plan, "AUTO_ANALYTICS_DB", "CURATED",
        binding=make_binding(fields=["review.review_id"]),
    )
    assert result.status == KPIExecutionStatus.SUCCESS
    assert result.plan_fingerprint == plan.fingerprint
    assert result.plan_version == 1
    assert result.binding_fingerprint
    assert result.capability == "count"
    assert result.formula == "COUNT(review.review_id)"
    assert result.result_schema
    assert result.duration_ms is not None and result.duration_ms >= 0


import pytest

@pytest.mark.parametrize(
    ("function", "offset", "expected"),
    [
        (KPIWindowFunction.LEAD, 2, 'LEAD("transaction"."amount", 2)'),
        (KPIWindowFunction.LAG, 1, 'LAG("transaction"."amount", 1)'),
        (KPIWindowFunction.DENSE_RANK, 1, "DENSE_RANK()"),
    ],
)
def test_v41_window_functions_compile_with_structured_ordering(function, offset, expected):
    fields = ["transaction.amount", "transaction.customer_id", "transaction.transaction_date"]
    plan = KPIExecutionPlan(
        kpi_name=f"window_{function.value}",
        capability=KPIExecutionOperation.WINDOW,
        steps=[KPIExecutionStep(
            operation=KPIExecutionOperation.WINDOW,
            fields=fields,
            window_function=function,
            partition_by=["transaction.customer_id"],
            order_by=["transaction.transaction_date"],
            order_directions=["asc"],
            window_offset=offset,
        )],
        formula=f"{function.value.upper()} over ordered transaction rows",
        computable=True,
    )
    binding = make_binding(kpi_name=plan.kpi_name, fields=fields)
    sql = KPIExecutor(FakeConnection()).compile_sql(
        plan, "AUTO_ANALYTICS_DB", "CURATED", binding=binding,
    )
    assert expected in sql
    assert 'PARTITION BY "transaction"."customer_id" ORDER BY "transaction"."transaction_date" ASC' in sql


def test_scalar_kpi_with_empty_result_rows_is_not_marked_successful():
    class EmptyRowsCursor(FakeCursor):
        def fetchall(self):
            return []

        def fetchone(self):
            return None

    connection = FakeConnection()
    connection.cursor_instance = EmptyRowsCursor()
    plan = make_plan(
        KPIExecutionOperation.COUNT,
        ["review.review_id"],
        "COUNT(review.review_id)",
    )

    result = KPIExecutor(connection).execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(fields=["review.review_id"]),
    )

    assert result.status == KPIExecutionStatus.FAILED
    assert result.failure_stage == "execution"
    assert "returned no rows" in (result.error_message or "")
    assert result.value is None


def test_empty_grouped_result_remains_a_valid_successful_result():
    class EmptyRowsCursor(FakeCursor):
        def fetchall(self):
            return []

        def fetchone(self):
            return None

    connection = FakeConnection()
    connection.cursor_instance = EmptyRowsCursor()
    plan = KPIExecutionPlan(
        kpi_name="reviews_by_channel",
        capability=KPIExecutionOperation.GROUPED_AGGREGATION,
        steps=[KPIExecutionStep(
            operation=KPIExecutionOperation.GROUPED_AGGREGATION,
            fields=["review.channel", "review.review_id"],
            group_by=["review.channel"],
        )],
        formula="COUNT(review.review_id) by review.channel",
        computable=True,
    )

    result = KPIExecutor(connection).execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(kpi_name="reviews_by_channel", fields=["review.channel", "review.review_id"]),
    )

    assert result.status == KPIExecutionStatus.SUCCESS, result.error_message
    assert result.value == []


def test_scalar_kpi_result_fetch_failure_returns_failed_artifact():
    class FetchFailureCursor(FakeCursor):
        def fetchall(self):
            raise RuntimeError("simulated fetch failure")

    connection = FakeConnection()
    connection.cursor_instance = FetchFailureCursor()
    plan = make_plan(
        KPIExecutionOperation.COUNT,
        ["review.review_id"],
        "COUNT(review.review_id)",
    )

    result = KPIExecutor(connection).execute(
        plan,
        "AUTO_ANALYTICS_DB",
        "CURATED",
        binding=make_binding(fields=["review.review_id"]),
    )

    assert result.status == KPIExecutionStatus.FAILED
    assert result.failure_stage == "execution"
    assert "result retrieval failed" in (result.error_message or "")
    assert result.value is None
