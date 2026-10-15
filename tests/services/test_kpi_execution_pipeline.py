from app.artifacts.kpi_capability import KPICapability
from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPIStatus,
)
from app.artifacts.kpi_execution_result import (
    KPIExecutionResult,
    KPIExecutionStatus,
)
from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
)
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
    MartRelationship,
)
from app.services.kpi.kpi_compiler import KPICompiler
from app.services.kpi.kpi_join_planner import KPIJoinPlanner
from app.services.kpi.kpi_executor import KPIExecutor
from app.services.kpi.kpi_execution_binder import (
    KPIExecutionBinder,
)


# ==========================================================
# FAKE SNOWFLAKE CONNECTION
# ==========================================================


class FakeCursor:

    def __init__(self):
        self.executed_sql = None
        self.closed = False
        self.sfqid = "TEST_QUERY_001"

    def execute(self, sql):
        self.executed_sql = sql

    def fetchone(self):
        return (42,)

    def close(self):
        self.closed = True


class FakeConnection:

    def __init__(self):
        self.cursor_instance = FakeCursor()

    def cursor(self):
        return self.cursor_instance


# ==========================================================
# MART PLANS
# ==========================================================


def make_single_table_mart_plan():

    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="review",
                object_type=MartObjectType.TABLE,
                source_table="reviews",
                columns=[
                    MartColumn(
                        name="review_id",
                        source_column="review_id",
                        data_type="NUMBER",
                        nullable=False,
                    ),
                    MartColumn(
                        name="rating",
                        source_column="rating",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["review_id"],
                confidence=0.95,
            )
        ],
        relationships=[],
    )


def make_joined_mart_plan():

    return MartPlan(
        schema_name="CURATED",
        objects=[
            MartObject(
                name="order",
                object_type=MartObjectType.TABLE,
                source_table="orders",
                columns=[
                    MartColumn(
                        name="order_id",
                        source_column="order_id",
                        data_type="TEXT",
                        nullable=False,
                    ),
                    MartColumn(
                        name="customer_id",
                        source_column="customer_id",
                        data_type="TEXT",
                        nullable=False,
                    ),
                    MartColumn(
                        name="revenue",
                        source_column="revenue",
                        data_type="NUMBER",
                        nullable=True,
                    ),
                ],
                primary_keys=["order_id"],
                confidence=0.95,
            ),
            MartObject(
                name="customer",
                object_type=MartObjectType.TABLE,
                source_table="customers",
                columns=[
                    MartColumn(
                        name="customer_id",
                        source_column="customer_id",
                        data_type="TEXT",
                        nullable=False,
                    ),
                ],
                primary_keys=["customer_id"],
                confidence=0.95,
            ),
        ],
        relationships=[
            MartRelationship(
                source_object="order",
                target_object="customer",
                relationship_type="many_to_one",
                source_key=["customer_id"],
                target_key=["customer_id"],
                confidence=0.95,
            )
        ],
    )


# ==========================================================
# SINGLE-TABLE KPI EXECUTION PIPELINE
# ==========================================================


def test_single_table_kpi_runs_through_full_execution_pipeline():

    kpi = KPIDefinition(
        name="average_review_rating",
        description="Average rating across reviews.",
        formula="AVG(review.rating)",
        required_fields=["review.rating"],
        capability=KPICapability.AVG,
        status=KPIStatus.CANDIDATE,
        confidence=0.95,
        computable=True,
    )

    # ------------------------------------------------------
    # Cortex KPI definition
    #        ↓
    # deterministic compiler
    # ------------------------------------------------------

    execution_plan = KPICompiler().compile(kpi)

    assert (
        execution_plan.capability
        == KPIExecutionOperation.AVG
    )

    assert execution_plan.steps[0].fields == [
        "review.rating"
    ]

    # ------------------------------------------------------
    # MartPlan
    #        ↓
    # physical execution binding
    # ------------------------------------------------------

    mart_plan = make_single_table_mart_plan()

    binding = KPIExecutionBinder().bind(
        plan=execution_plan,
        mart_plan=mart_plan,
        database="AUTO_ANALYTICS_DB",
        schema="CURATED",
    )

    assert binding.kpi_name == (
        "average_review_rating"
    )

    assert len(binding.fields) == 1

    field_binding = binding.fields[0]

    assert field_binding.logical_field == (
        "review.rating"
    )

    assert field_binding.database == (
        "AUTO_ANALYTICS_DB"
    )

    assert field_binding.schema_name == (
        "CURATED"
    )

    assert field_binding.table == "review"

    assert field_binding.column == "rating"

    # ------------------------------------------------------
    # deterministic execution
    # ------------------------------------------------------

    connection = FakeConnection()

    result = KPIExecutor(
        connection
    ).execute(
        execution_plan,
        database="AUTO_ANALYTICS_DB",
        schema="CURATED",
        binding=binding,
    )

    # ------------------------------------------------------
    # verify actual execution artifact
    # ------------------------------------------------------

    assert isinstance(
        result,
        KPIExecutionResult,
    )

    assert (
        result.kpi_name
        == "average_review_rating"
    )

    assert (
        result.status
        == KPIExecutionStatus.SUCCESS
    ), result.error_message

    assert result.value == 42

    assert (
        result.query_id
        == "TEST_QUERY_001"
    )

    assert (
        "AVG(" in result.sql
    )

    assert (
        '"review"."rating"' in result.sql
    )

    assert (
        connection.cursor_instance.closed
        is True
    )


# ==========================================================
# MULTI-TABLE KPI EXECUTION PIPELINE
# ==========================================================


def test_multi_table_ratio_uses_independent_aggregates_and_executor():

    kpi = KPIDefinition(
        name="revenue_per_customer",
        description=(
            "Total order revenue divided by "
            "number of customers."
        ),
        formula=(
            "SUM(order.revenue) / "
            "COUNT(customer.customer_id)"
        ),
        required_fields=[
            "order.revenue",
            "customer.customer_id",
        ],
        capability=KPICapability.RATIO,
        status=KPIStatus.CANDIDATE,
        confidence=0.95,
        computable=True,
    )

    # ------------------------------------------------------
    # KPI definition
    #        ↓
    # deterministic compiler
    # ------------------------------------------------------

    execution_plan = KPICompiler().compile(kpi)

    assert (
        execution_plan.capability
        == KPIExecutionOperation.RATIO
    )

    assert len(
        execution_plan.steps
    ) == 2

    # ------------------------------------------------------
    # MartPlan
    #        ↓
    # physical execution binding
    # ------------------------------------------------------

    mart_plan = make_joined_mart_plan()

    binding = KPIExecutionBinder().bind(
        plan=execution_plan,
        mart_plan=mart_plan,
        database="AUTO_ANALYTICS_DB",
        schema="CURATED",
    )

    assert binding.kpi_name == (
        "revenue_per_customer"
    )

    assert len(binding.fields) == 2

    assert {
        field.logical_field
        for field in binding.fields
    } == {
        "order.revenue",
        "customer.customer_id",
    }

    # ------------------------------------------------------
    # deterministic join planning
    # ------------------------------------------------------

    join_plan = KPIJoinPlanner().plan(
        execution_plan=execution_plan,
        mart_plan=mart_plan,
        database="AUTO_ANALYTICS_DB",
        schema="CURATED",
    )

    assert (
        join_plan.source.base_table
        == "order"
    )

    # Cross-object ratios whose operands each belong to a single object are
    # compiled as independent aggregate subqueries. Joining raw fact and
    # dimension rows can change the denominator or create fan-out.
    assert join_plan.source.joins == []


    # ------------------------------------------------------
    # deterministic Snowflake execution
    # ------------------------------------------------------

    connection = FakeConnection()

    result = KPIExecutor(
        connection
    ).execute(
        execution_plan,
        database="AUTO_ANALYTICS_DB",
        schema="CURATED",
        join_plan=join_plan,
        binding=binding,
    )

    assert (
        result.status
        == KPIExecutionStatus.SUCCESS
    ), result.error_message

    assert result.value == 42

    assert "WITH numerator_aggregate AS" in result.sql
    assert "denominator_aggregate AS" in result.sql
    assert "INNER JOIN" not in result.sql
    assert '\"order\".\"revenue\"' in result.sql
    assert '\"customer\".\"customer_id\"' in result.sql

    assert (
        "SUM(" in result.sql
    )

    assert (
        "COUNT(" in result.sql
    )

    assert (
        connection.cursor_instance.closed
        is True
    )