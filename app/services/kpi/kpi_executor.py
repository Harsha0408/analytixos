from __future__ import annotations
import logging
import hashlib
import json
from time import perf_counter

logger = logging.getLogger(__name__)

import re

from app.artifacts.kpi_execution_binding import (
    KPIExecutionBinding,
)
from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
    KPIExecutionPlan,
)
from app.artifacts.kpi_execution_result import (
    KPIExecutionResult,
    KPIExecutionStatus,
)
from app.services.kpi.operator_registry import assert_plan_operator_supported, assert_step_operator_supported
from app.services.observability.metrics import get_metrics_registry
from app.artifacts.kpi_join_plan import (
    KPIJoinExecutionPlan,
)


class KPIExecutor:
    """
    Executes validated KPIExecutionPlans against Snowflake.

    Execution boundary:

        CortexKPIReasoner
                ↓
        KPIValidator
                ↓
        KPICompiler
                ↓
        KPIExecutionBinder
                ↓
        KPIJoinPlanner
                ↓
        KPIExecutor
                ↓
        Snowflake

    The executor is deliberately deterministic.

    It does NOT:
        - infer business meaning
        - invent fields
        - invent joins
        - generate arbitrary agent SQL
        - modify KPI definitions
        - decide whether a KPI should exist

    Physical field resolution is supplied exclusively through
    KPIExecutionBinding.
    """

    def __init__(self, connection, gateway=None):
        self.connection = connection
        self.gateway = gateway

    # ==========================================================
    # EXECUTION
    # ==========================================================

    def execute(
        self,
        plan: KPIExecutionPlan,
        database: str,
        schema: str,
        join_plan: KPIJoinExecutionPlan | None = None,
        binding: KPIExecutionBinding | None = None,
    ) -> KPIExecutionResult:

        sql = ""
        failure_stage = "binding"
        started = perf_counter()

        def result_metadata(result_schema=None, status="success"):
            binding_payload = binding.model_dump(mode="json") if binding is not None else None
            binding_fingerprint = None
            if binding_payload is not None:
                binding_fingerprint = hashlib.sha256(
                    json.dumps(binding_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
                ).hexdigest()
            duration_ms = max(0.0, (perf_counter() - started) * 1000.0)
            try:
                get_metrics_registry().observe_component("kpi_execution", status, duration_ms)
            except Exception:
                pass
            return {
                "plan_version": getattr(plan, "plan_version", 1),
                "operator_registry_version": getattr(plan, "operator_registry_version", "1.0.0"),
                "plan_fingerprint": getattr(plan, "fingerprint", None),
                "definition_fingerprint": getattr(plan, "definition_fingerprint", None) or None,
                "binding_fingerprint": binding_fingerprint,
                "capability": str(getattr(plan.capability, "value", plan.capability)),
                "formula": plan.formula,
                "metric_type": getattr(plan, "metric_type", None),
                "unit": getattr(plan, "unit", None),
                "business_definition": getattr(plan, "measure_concept", None),
                "grain": getattr(plan, "grain", None),
                "intent_filters": list(getattr(plan, "intent_filters", []) or []),
                "join_relationships": list(getattr(plan, "join_relationships", []) or []),
                "semantic_fingerprint": getattr(plan, "semantic_fingerprint", None),
                "result_schema": list(result_schema or []),
                "duration_ms": duration_ms,
            }

        try:
            self._validate_execution_inputs(
                plan=plan,
                binding=binding,
            )
            failure_stage = "compilation"
            sql = self.compile_sql(
                plan=plan,
                database=database,
                schema=schema,
                join_plan=join_plan,
                binding=binding,
            )

            failure_stage = "execution"
            if self.gateway is not None:
                allowed_tables = set()
                if binding is not None:
                    allowed_tables = {
                        f"{f.database}.{f.schema_name}.{f.table}" for f in binding.fields
                    }
                table_columns: dict[str, set[str]] = {}
                def add_catalog_column(database_name, schema_name, physical_table, column_name, logical_table=None):
                    fqn = f"{database_name}.{schema_name}.{physical_table}"
                    table_columns.setdefault(fqn, set()).add(str(column_name))
                    # SQL projection references may use the logical entity/physical
                    # table alias. These alias keys are only for column resolution;
                    # table authorization still uses exact fully-qualified names.
                    table_columns.setdefault(str(physical_table), set()).add(str(column_name))
                    if logical_table:
                        table_columns.setdefault(str(logical_table), set()).add(str(column_name))
                for field in (binding.fields if binding is not None else []):
                    logical_table = field.logical_field.split(".", 1)[0] if "." in field.logical_field else None
                    add_catalog_column(field.database, field.schema_name, field.table, field.column, logical_table)
                if join_plan is not None:
                    source = join_plan.source
                    # Join plans identify logical table names; join columns are
                    # physically validated against the binding/catalog aliases.
                    add_catalog_column(source.database, source.schema_name, source.base_table, "*", source.base_table)
                    for join in source.joins:
                        add_catalog_column(source.database, source.schema_name, join.left_table, join.left_column, join.left_table)
                        add_catalog_column(source.database, source.schema_name, join.right_table, join.right_column, join.right_table)
                if "numerator_aggregate" in sql.lower() and "denominator_aggregate" in sql.lower():
                    # These are virtual CTE projections, not physical source
                    # tables. Register them separately so strict SQL validation
                    # can resolve the projected scalar field VALUE.
                    table_columns["numerator_aggregate"] = {"VALUE"}
                    table_columns["denominator_aggregate"] = {"VALUE"}
                result = self.gateway.execute(
                    sql,
                    allowed_tables=allowed_tables or None,
                    table_columns=table_columns,
                    database=database,
                    schema=schema,
                    allowed_statement_types={"SELECT"},
                )
                if plan.capability in {KPIExecutionOperation.GROUPED_AGGREGATION, KPIExecutionOperation.WINDOW}:
                    value = [dict(zip(result.columns, row)) for row in result.rows]
                else:
                    if not result.rows:
                        raise RuntimeError(
                            "Scalar KPI query returned no rows; refusing to mark the KPI successful"
                        )
                    value = result.rows[0][0]
                return KPIExecutionResult(
                    kpi_name=plan.kpi_name, value=value, sql=sql,
                    status=KPIExecutionStatus.SUCCESS, query_id=result.query_id,
                    **result_metadata(result.columns),
                )

            from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
            gateway = SnowflakeExecutionGateway(self.connection)
            allowed_tables = {f"{f.database}.{f.schema_name}.{f.table}" for f in binding.fields} if binding is not None else None
            table_columns: dict[str, set[str]] = {}
            def add_catalog_column(database_name, schema_name, physical_table, column_name, logical_table=None):
                fqn = f"{database_name}.{schema_name}.{physical_table}"
                table_columns.setdefault(fqn, set()).add(str(column_name))
                table_columns.setdefault(str(physical_table), set()).add(str(column_name))
                if logical_table:
                    table_columns.setdefault(str(logical_table), set()).add(str(column_name))
            for field in binding.fields:
                logical_table = field.logical_field.split(".", 1)[0] if "." in field.logical_field else None
                add_catalog_column(field.database, field.schema_name, field.table, field.column, logical_table)
            if join_plan is not None:
                source = join_plan.source
                add_catalog_column(source.database, source.schema_name, source.base_table, "*", source.base_table)
                for join in source.joins:
                    add_catalog_column(source.database, source.schema_name, join.left_table, join.left_column, join.left_table)
                    add_catalog_column(source.database, source.schema_name, join.right_table, join.right_column, join.right_table)
            if "numerator_aggregate" in sql.lower() and "denominator_aggregate" in sql.lower():
                table_columns["numerator_aggregate"] = {"VALUE"}
                table_columns["denominator_aggregate"] = {"VALUE"}
            result = gateway.execute(sql, allowed_tables=allowed_tables, table_columns=table_columns, database=database, schema=schema, allowed_statement_types={"SELECT"})
            if plan.capability in {KPIExecutionOperation.GROUPED_AGGREGATION, KPIExecutionOperation.WINDOW}:
                value = [dict(zip(result.columns, row)) for row in result.rows]
            else:
                if not result.rows:
                    raise RuntimeError(
                        "Scalar KPI query returned no rows; refusing to mark the KPI successful"
                    )
                value = result.rows[0][0]
            return KPIExecutionResult(
                kpi_name=plan.kpi_name, value=value, sql=sql,
                status=KPIExecutionStatus.SUCCESS, query_id=result.query_id,
                **result_metadata(result.columns),
            )
        except Exception as exc:
            # A single unsupported/invalid KPI must produce a failed artifact
            # rather than tearing down the complete analytical run. The exact
            # failing phase is retained so the UI can explain the problem.
            return KPIExecutionResult(
                kpi_name=plan.kpi_name,
                value=None,
                sql=sql,
                status=KPIExecutionStatus.FAILED,
                error_message=f"KPI {failure_stage} failed: {type(exc).__name__}: {exc}",
                failure_stage=failure_stage,
                **result_metadata([], status="failed"),
            )

    # ==========================================================
    # VALIDATION
    # ==========================================================

    @staticmethod
    def _validate_execution_inputs(
        plan: KPIExecutionPlan,
        binding: KPIExecutionBinding | None,
    ) -> None:

        if not plan.computable:
            raise ValueError(
                f"KPI is marked non-computable: "
                f"{plan.kpi_name}"
            )

        if not plan.steps:
            raise ValueError(
                f"KPI execution plan has no steps: "
                f"{plan.kpi_name}"
            )

        if binding is None:
            raise ValueError(
                f"KPI execution requires a physical binding: "
                f"{plan.kpi_name}"
            )

        if binding.kpi_name != plan.kpi_name:
            raise ValueError(
                "KPI execution binding does not match "
                f"execution plan: {plan.kpi_name}"
            )

        bound_fields = {
            field.logical_field
            for field in binding.fields
        }

        required_fields = set()

        for step in plan.steps:
            required_fields.update(step.fields)
            required_fields.update(step.group_by or [])
            required_fields.update(step.partition_by or [])
            required_fields.update(step.order_by or [])

        missing = required_fields - bound_fields

        if missing:
            raise ValueError(
                "KPI execution binding is missing fields: "
                f"{sorted(missing)}"
            )

    # ==========================================================
    # SQL COMPILATION
    # ==========================================================

    def compile_sql(
        self,
        plan: KPIExecutionPlan,
        database: str,
        schema: str,
        join_plan: KPIJoinExecutionPlan | None = None,
        binding: KPIExecutionBinding | None = None,
    ) -> str:

        self._validate_execution_inputs(
            plan=plan,
            binding=binding,
        )
        logger.debug(
            "kpi_execution_binding_resolved",
            extra={
                "kpi_name": plan.kpi_name,
                "binding_count": len(binding.fields) if binding is not None else 0,
                "physical_tables": sorted({field.table for field in binding.fields}) if binding is not None else [],
            },
        )

        if join_plan is None:
            source = self._build_single_table_source(
                plan=plan,
                database=database,
                schema=schema,
                binding=binding,
            )

        else:
            source = self._build_join_source(
                join_plan=join_plan,
                database=database,
                schema=schema,
            )

        operation = plan.capability
        assert_plan_operator_supported(operation)

        if operation == KPIExecutionOperation.WINDOW:
            return self._compile_window(plan=plan, source=source, binding=binding)

        if operation == KPIExecutionOperation.NESTED_AGGREGATION:
            return self._compile_nested_aggregation(plan=plan, source=source, binding=binding)

        if operation == KPIExecutionOperation.COUNT:
            return self._aggregate_sql(
                function="COUNT",
                field=plan.steps[0].fields[0],
                source=source,
                binding=binding,
                alias=plan.kpi_name,
            )

        if operation == KPIExecutionOperation.COUNT_DISTINCT:
            return self._aggregate_sql(
                function="COUNT(DISTINCT",
                field=plan.steps[0].fields[0],
                source=source,
                binding=binding,
                closing=")",
                alias=plan.kpi_name,
            )

        if operation == KPIExecutionOperation.SUM:
            return self._aggregate_sql(
                function="SUM",
                field=plan.steps[0].fields[0],
                source=source,
                binding=binding,
                alias=plan.kpi_name,
            )

        if operation == KPIExecutionOperation.AVG:
            return self._aggregate_sql(
                function="AVG",
                field=plan.steps[0].fields[0],
                source=source,
                binding=binding,
                alias=plan.kpi_name,
            )

        if operation == KPIExecutionOperation.MIN:
            return self._aggregate_sql(
                function="MIN",
                field=plan.steps[0].fields[0],
                source=source,
                binding=binding,
                alias=plan.kpi_name,
            )

        if operation == KPIExecutionOperation.MAX:
            return self._aggregate_sql(
                function="MAX",
                field=plan.steps[0].fields[0],
                source=source,
                binding=binding,
                alias=plan.kpi_name,
            )

        if operation == KPIExecutionOperation.GROUPED_AGGREGATION:
            return self._compile_grouped_aggregation(
                plan=plan,
                source=source,
                binding=binding,
            )

        if operation == KPIExecutionOperation.CONDITIONAL_COUNT:
            return self._compile_conditional_count(
                plan=plan,
                source=source,
                binding=binding,
            )

        if operation == KPIExecutionOperation.CONDITIONAL_SUM:
            return self._compile_conditional_sum(
                plan=plan,
                source=source,
                binding=binding,
            )

        if operation == KPIExecutionOperation.RATIO:
            return self._compile_ratio(
                plan=plan,
                source=source,
                binding=binding,
            )

        if operation == KPIExecutionOperation.CONDITIONAL_RATIO:
            return self._compile_conditional_ratio(
                plan=plan,
                source=source,
                binding=binding,
            )

        if operation == KPIExecutionOperation.TEXT_AI:
            return self._compile_text_ai(
                plan=plan,
                source=source,
                binding=binding,
            )

        if operation == KPIExecutionOperation.DERIVED:
            return self._compile_derived(
                plan=plan,
                source=source,
                binding=binding,
            )

        raise ValueError(
            f"Unsupported KPI execution operation: "
            f"{operation}"
        )

    # ==========================================================
    # SOURCE RESOLUTION
    # ==========================================================

    def _build_single_table_source(
        self,
        plan: KPIExecutionPlan,
        database: str,
        schema: str,
        binding: KPIExecutionBinding,
    ) -> str:

        first_field = plan.steps[0].fields[0]

        bound = self._get_binding(
            first_field,
            binding,
        )

        return (
            f'{self._quote_identifier(database)}.'
            f'{self._quote_identifier(schema)}.'
            f'{self._quote_identifier(bound.table)}'
        )

    def _build_join_source(
        self,
        join_plan: KPIJoinExecutionPlan,
        database: str,
        schema: str,
    ) -> str:

        source = (
            f'{self._quote_identifier(database)}.'
            f'{self._quote_identifier(schema)}.'
            f'{self._quote_identifier(join_plan.source.base_table)}'
        )

        for join in join_plan.source.joins:

            right_table = (
                f'{self._quote_identifier(database)}.'
                f'{self._quote_identifier(schema)}.'
                f'{self._quote_identifier(join.right_table)}'
            )

            left_table = self._quote_identifier(
                join.left_table
            )

            left_column = self._quote_identifier(
                join.left_column
            )

            right_table_identifier = (
                self._quote_identifier(
                    join.right_table
                )
            )

            right_column = self._quote_identifier(
                join.right_column
            )

            source += (
                f' {join.join_type.value.upper()} JOIN {right_table} '
                f'ON {left_table}.{left_column} = '
                f'{right_table_identifier}.{right_column}'
            )

        return source

    # ==========================================================
    # GROUPED / DISTRIBUTION AGGREGATION
    # ==========================================================

    def _compile_grouped_aggregation(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:
        if len(plan.steps) != 1:
            raise ValueError(
                "Grouped aggregation requires exactly one step"
            )

        step = plan.steps[0]

        if len(step.fields) != 2:
            raise ValueError(
                "Grouped aggregation requires dimension and measure fields"
            )

        if len(step.group_by) != 1:
            raise ValueError(
                "Grouped aggregation requires exactly one group_by field"
            )

        dimension = step.group_by[0]
        measure = step.fields[1]

        if dimension not in step.fields:
            raise ValueError(
                "Grouped aggregation group_by field must be present in fields"
            )

        dimension_sql = self._bound_field(
            dimension,
            binding,
        )

        # Preserve date-grain semantics declared by the KPI formula.
        # A formula such as "grouped by DATE(object.created_at)" must
        # not degrade into GROUP BY the full timestamp.
        if re.search(
            rf"\bDATE\s*\(\s*{re.escape(dimension)}\s*\)",
            plan.formula or "",
            flags=re.IGNORECASE,
        ):
            dimension_sql = f"DATE({dimension_sql})"

        measure_sql = self._bound_field(
            measure,
            binding,
        )

        aggregation = (
            step.aggregation
            or KPIExecutionOperation.COUNT
        )

        aggregate_sql = self._grouped_aggregate_expression(
            aggregation=aggregation,
            measure_sql=measure_sql,
        )

        if step.expression == "share":
            value_expression = (
                f"{aggregate_sql} / NULLIF("
                f"SUM({aggregate_sql}) OVER (), 0)"
            )
        else:
            value_expression = aggregate_sql

        return (
            "SELECT "
            f"{dimension_sql} AS {self._quote_identifier(dimension)}, "
            f"{value_expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source} "
            f"GROUP BY {dimension_sql}"
        )

    @staticmethod
    def _grouped_aggregate_expression(
        aggregation: KPIExecutionOperation,
        measure_sql: str,
    ) -> str:
        if aggregation == KPIExecutionOperation.COUNT:
            return f"COUNT({measure_sql})"
        if aggregation == KPIExecutionOperation.COUNT_DISTINCT:
            return f"COUNT(DISTINCT {measure_sql})"
        if aggregation == KPIExecutionOperation.SUM:
            return f"SUM({measure_sql})"
        if aggregation == KPIExecutionOperation.AVG:
            return f"AVG({measure_sql})"
        if aggregation == KPIExecutionOperation.MIN:
            return f"MIN({measure_sql})"
        if aggregation == KPIExecutionOperation.MAX:
            return f"MAX({measure_sql})"

        raise ValueError(
            "Unsupported grouped aggregation operation: "
            f"{aggregation}"
        )

    # ==========================================================
    # CONDITIONAL COUNT
    # ==========================================================

    def _compile_conditional_count(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:

        step = plan.steps[0]

        if not step.condition:
            raise ValueError(
                "Conditional COUNT requires a condition"
            )

        condition = self._qualify_expression(
            expression=step.condition,
            binding=binding,
        )

        return (
            "SELECT COUNT_IF("
            f"{condition}"
            f") AS {self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    def _compile_conditional_sum(
        self, plan: KPIExecutionPlan, source: str, binding: KPIExecutionBinding,
    ) -> str:
        if len(plan.steps) != 1:
            raise ValueError("Conditional sum requires exactly one execution step.")
        step = plan.steps[0]
        if not step.condition or not step.fields:
            raise ValueError("Conditional sum requires a measure field and condition.")
        measure = self._bound_field(step.fields[0], binding)
        condition = self._qualify_expression(step.condition, binding)
        return (
            f"SELECT SUM(IFF({condition}, {measure}, 0)) AS {self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # NESTED AGGREGATION / CTE
    # ==========================================================

    def _compile_nested_aggregation(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:
        """Compile a typed two-stage aggregate as a controlled CTE.

        Example: average of daily totals becomes SUM(measure) grouped by the
        date dimension in a CTE, followed by AVG over the grouped measure.
        No model-generated SQL is embedded into the query.
        """
        if len(plan.steps) != 1:
            raise ValueError("Nested aggregation currently requires one typed grouped stage.")
        step = plan.steps[0]
        if len(step.group_by) != 1 or len(step.fields) != 2:
            raise ValueError("Nested aggregation requires one group field and one measure field.")
        if not step.aggregation:
            raise ValueError("Nested aggregation requires a supported inner aggregation.")
        dimension = step.group_by[0]
        measure = next((field for field in step.fields if field.lower() != dimension.lower()), None)
        if measure is None:
            raise ValueError("Nested aggregation measure is missing.")
        inner_expression = self._grouped_aggregate_expression(
            aggregation=step.aggregation,
            measure_sql=self._bound_field(measure, binding),
        )
        outer = str(step.expression or "").strip().lower()
        if outer not in {"sum", "avg", "count", "count_distinct", "min", "max"}:
            raise ValueError(f"Unsupported outer nested aggregation operation: {outer!r}")
        dimension_sql = self._bound_field(dimension, binding)
        if outer == "count_distinct":
            outer_expression = 'COUNT(DISTINCT "__MEASURE")'
        else:
            outer_function = {"sum": "SUM", "avg": "AVG", "count": "COUNT", "min": "MIN", "max": "MAX"}[outer]
            outer_expression = f'{outer_function}("__MEASURE")'
        return (
            'WITH "__kpi_grouped_stage" AS ('
            f'SELECT {dimension_sql} AS "__DIMENSION", {inner_expression} AS "__MEASURE" '
            f'FROM {source} GROUP BY {dimension_sql}'
            ') '
            f'SELECT {outer_expression} AS {self._quote_identifier(plan.kpi_name)} '
            'FROM "__kpi_grouped_stage"'
        )

    # ==========================================================
    # WINDOW FUNCTIONS
    # ==========================================================

    def _compile_window(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:
        if len(plan.steps) != 1:
            raise ValueError("Window KPI currently requires one typed window step.")
        step = plan.steps[0]
        expression = self._window_expression(step, binding)
        projection_fields = list(dict.fromkeys(
            (step.fields or []) + (step.partition_by or []) + (step.order_by or [])
        ))
        projections = [
            f'{self._bound_field(field, binding)} AS {self._quote_identifier(field)}'
            for field in projection_fields
        ]
        projections.append(f'{expression} AS {self._quote_identifier(plan.kpi_name)}')
        return f'SELECT {", ".join(projections)} FROM {source}'

    @staticmethod
    def _window_expression(step, binding: KPIExecutionBinding) -> str:
        function = step.window_function
        if function is None:
            raise ValueError("Window execution step requires window_function metadata.")
        function_name = str(getattr(function, "value", function)).lower()
        simple_functions = {"row_number": "ROW_NUMBER", "rank": "RANK", "dense_rank": "DENSE_RANK"}
        aggregate_functions = {"sum": "SUM", "count": "COUNT", "count_distinct": "COUNT_DISTINCT", "avg": "AVG", "min": "MIN", "max": "MAX"}
        if function_name in simple_functions:
            if not step.order_by:
                raise ValueError(f"Window function {function_name} requires order_by fields.")
            inner = simple_functions[function_name] + "()"
        elif function_name in {"lead", "lag"}:
            if not step.fields:
                raise ValueError(f"Window function {function_name} requires a value field.")
            if not step.order_by:
                raise ValueError(f"Window function {function_name} requires order_by fields for deterministic sequencing.")
            offset = int(getattr(step, "window_offset", 1) or 1)
            if offset < 1 or offset > 10000:
                raise ValueError("Window LEAD/LAG offset must be between 1 and 10000.")
            field = KPIExecutor._bound_field(step.fields[0], binding)
            function_sql = "LEAD" if function_name == "lead" else "LAG"
            inner = f"{function_sql}({field}, {offset})"
        elif function_name in aggregate_functions:
            if not step.fields:
                raise ValueError(f"Window function {function_name} requires a measure field.")
            field = KPIExecutor._bound_field(step.fields[0], binding)
            if function_name == "count_distinct":
                inner = f"COUNT(DISTINCT {field})"
                if step.order_by:
                    raise ValueError("COUNT(DISTINCT ...) window currently supports PARTITION BY only.")
            else:
                inner = f"{aggregate_functions[function_name]}({field})"
        else:
            raise ValueError(f"Unsupported window function: {function_name!r}")
        clauses = []
        if step.partition_by:
            clauses.append("PARTITION BY " + ", ".join(KPIExecutor._bound_field(field, binding) for field in step.partition_by))
        if step.order_by:
            directions = list(step.order_directions or [])
            order_terms = []
            for index, field in enumerate(step.order_by):
                direction = directions[index].lower() if index < len(directions) else "asc"
                if direction not in {"asc", "desc"}:
                    raise ValueError("Window order directions must be ASC or DESC.")
                order_terms.append(f"{KPIExecutor._bound_field(field, binding)} {direction.upper()}")
            clauses.append("ORDER BY " + ", ".join(order_terms))
        if not clauses:
            raise ValueError("Window operation requires PARTITION BY or ORDER BY for deterministic results.")
        return inner + " OVER (" + " ".join(clauses) + ")"

    # ==========================================================
    # RATIO
    # ==========================================================

    def _compile_ratio(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:

        if len(plan.steps) != 2:
            raise ValueError(
                "Ratio execution plan requires "
                "exactly two steps"
            )

        numerator = plan.steps[0]
        denominator = plan.steps[1]

        independent_sql = self._compile_independent_ratio(plan, binding, conditional=False)
        if independent_sql is not None:
            return independent_sql

        numerator_sql = self._step_expression(
            numerator,
            binding,
        )

        denominator_sql = self._step_expression(
            denominator,
            binding,
        )

        return (
            "SELECT "
            f"({numerator_sql}) / NULLIF("
            f"({denominator_sql}), 0) "
            f"AS {self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # CONDITIONAL RATIO
    # ==========================================================

    def _compile_conditional_ratio(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:

        if len(plan.steps) != 2:
            raise ValueError(
                "Conditional ratio execution plan "
                "requires exactly two steps"
            )

        numerator = plan.steps[0]
        denominator = plan.steps[1]

        independent_sql = self._compile_independent_ratio(plan, binding, conditional=True)
        if independent_sql is not None:
            return independent_sql

        if not numerator.condition:
            raise ValueError(
                "Conditional ratio numerator "
                "requires a condition"
            )

        condition = self._qualify_expression(
            expression=numerator.condition,
            binding=binding,
        )

        numerator_sql = (
            "COUNT_IF("
            f"{condition}"
            ")"
        )

        denominator_sql = self._step_expression(
            denominator,
            binding,
        )

        return (
            "SELECT "
            f"({numerator_sql}) / NULLIF("
            f"({denominator_sql}), 0) "
            f"AS {self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    def _compile_independent_ratio(self, plan, binding, conditional: bool) -> str | None:
        """Compile a cross-table ratio from independent scalar aggregates.

        When each step reads a single physical table and those tables differ,
        aggregating each independently avoids row multiplication and accidental
        denominator filtering from a join. Multi-table step expressions are not
        rewritten; they continue through the validated join-plan path.
        """
        if len(plan.steps) != 2:
            return None
        numerator, denominator = plan.steps
        if conditional and not numerator.condition:
            return None

        def step_table(step):
            resolved = []
            for field in step.fields:
                bound = self._get_binding(field, binding)
                resolved.append((field, bound))
            physical = {(b.database.lower(), b.schema_name.lower(), b.table.lower()) for _, b in resolved}
            if len(physical) != 1:
                return None
            return resolved[0][1]

        numerator_binding = step_table(numerator)
        denominator_binding = step_table(denominator)
        if numerator_binding is None or denominator_binding is None:
            return None
        if (numerator_binding.database.lower(), numerator_binding.schema_name.lower(), numerator_binding.table.lower()) == (
            denominator_binding.database.lower(), denominator_binding.schema_name.lower(), denominator_binding.table.lower()
        ):
            return None

        if conditional:
            # Conditions may only reference fields from the numerator's own
            # physical table in the independent-aggregate path.
            condition_fields = set(self._extract_expression_fields(numerator.condition or ""))
            for field in condition_fields:
                bound = self._get_binding(field, binding)
                if (bound.database.lower(), bound.schema_name.lower(), bound.table.lower()) != (
                    numerator_binding.database.lower(), numerator_binding.schema_name.lower(), numerator_binding.table.lower()
                ):
                    return None
            numerator_expression = f"COUNT_IF({self._qualify_expression(numerator.condition, binding)})"
        else:
            numerator_expression = self._step_expression(numerator, binding)
        denominator_expression = self._step_expression(denominator, binding)

        def fqn(bound):
            return ".".join(self._quote_identifier(part) for part in (bound.database, bound.schema_name, bound.table))

        return (
            "WITH numerator_aggregate AS (SELECT " + numerator_expression + " AS VALUE FROM " + fqn(numerator_binding) + "), "
            "denominator_aggregate AS (SELECT " + denominator_expression + " AS VALUE FROM " + fqn(denominator_binding) + ") "
            "SELECT numerator_aggregate.VALUE / NULLIF(denominator_aggregate.VALUE, 0) AS "
            + self._quote_identifier(plan.kpi_name)
            + " FROM numerator_aggregate CROSS JOIN denominator_aggregate"
        )

    @staticmethod
    def _extract_expression_fields(expression: str) -> list[str]:
        """Extract logical table.column candidates from structured conditions."""
        return list(dict.fromkeys(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b", expression or "")))

    # ==========================================================
    # TEXT AI
    # ==========================================================

    def _compile_text_ai(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:

        step = plan.steps[0]

        if not step.expression:
            raise ValueError(
                "TEXT_AI execution requires "
                "an expression"
            )

        expression = self._qualify_expression(
            expression=step.expression,
            binding=binding,
        )

        logger.debug("kpi_text_ai_expression_compiled", extra={"kpi_name": plan.kpi_name, "expression_length": len(expression)})

        return (
            "SELECT "
            f"{expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # DERIVED KPI
    # ==========================================================

    def _compile_derived(
        self,
        plan: KPIExecutionPlan,
        source: str,
        binding: KPIExecutionBinding,
    ) -> str:

        expression = plan.formula

        for field in self._extract_fields(
            plan.steps
        ):
            expression = expression.replace(
                field,
                self._bound_field(
                    field,
                    binding,
                ),
            )

        return (
            "SELECT "
            f"{expression} AS "
            f"{self._quote_identifier(plan.kpi_name)} "
            f"FROM {source}"
        )

    # ==========================================================
    # AGGREGATION
    # ==========================================================

    @staticmethod
    def _aggregate_sql(
        function: str,
        field: str,
        source: str,
        binding: KPIExecutionBinding,
        closing: str = ")",
        alias: str | None = None,
    ) -> str:

        qualified = KPIExecutor._bound_field(
            field,
            binding,
        )

        if function == "COUNT(DISTINCT":
            expression = (
                f"COUNT(DISTINCT {qualified})"
            )

        else:
            expression = (
                f"{function}({qualified})"
            )

        result_alias = (
            alias
            if alias is not None
            else field
        )

        return (
            "SELECT "
            f"{expression} AS "
            f"{KPIExecutor._quote_identifier(result_alias)} "
            f"FROM {source}"
        )

    # ==========================================================
    # EXECUTION STEP
    # ==========================================================

    @staticmethod
    def _step_expression(
        step,
        binding: KPIExecutionBinding,
    ) -> str:

        operation = step.operation
        assert_step_operator_supported(operation)

        if not step.fields:
            raise ValueError(
                "Execution step has no fields"
            )

        field = step.fields[0]

        qualified = KPIExecutor._bound_field(
            field,
            binding,
        )

        if operation == KPIExecutionOperation.SUM:
            return f"SUM({qualified})"

        if operation == KPIExecutionOperation.COUNT:
            return f"COUNT({qualified})"

        if operation == KPIExecutionOperation.COUNT_DISTINCT:
            return (
                f"COUNT(DISTINCT {qualified})"
            )

        if operation == KPIExecutionOperation.AVG:
            return f"AVG({qualified})"

        if operation == KPIExecutionOperation.MIN:
            return f"MIN({qualified})"

        if operation == KPIExecutionOperation.MAX:
            return f"MAX({qualified})"

        if operation == KPIExecutionOperation.CONDITIONAL_COUNT:
            if not step.condition:
                raise ValueError("Conditional count step requires a condition.")
            condition = KPIExecutor._qualify_expression(step.condition, binding)
            return f"COUNT_IF({condition})"

        if operation == KPIExecutionOperation.CONDITIONAL_SUM:
            if not step.condition:
                raise ValueError("Conditional sum step requires a condition.")
            condition = KPIExecutor._qualify_expression(step.condition, binding)
            return f"SUM(IFF({condition}, {qualified}, 0))"

        if operation == KPIExecutionOperation.WINDOW:
            return KPIExecutor._window_expression(step, binding)

        raise ValueError(
            f"Unsupported execution step operation: "
            f"{operation}"
        )

    # ==========================================================
    # BINDING
    # ==========================================================

    @staticmethod
    def _get_binding(
        logical_field: str,
        binding: KPIExecutionBinding,
    ):

        for field in binding.fields:

            if (
                field.logical_field
                == logical_field
            ):
                return field

        raise ValueError(
            "Logical field is not physically bound: "
            f"{logical_field}"
        )

    @staticmethod
    def _bound_field(
        logical_field: str,
        binding: KPIExecutionBinding,
    ) -> str:

        field = KPIExecutor._get_binding(
            logical_field,
            binding,
        )

        logger.debug(
            "kpi_field_bound",
            extra={
                "logical_field": logical_field,
                "physical_table": field.table,
                "physical_column": field.column,
            },
        )

        return (
            f'{KPIExecutor._quote_identifier(field.table)}.'
            f'{KPIExecutor._quote_identifier(field.column)}'
        )

    # ==========================================================
    # FIELD / EXPRESSION HELPERS
    # ==========================================================

    @staticmethod
    def _qualify_expression(
        expression: str,
        binding: KPIExecutionBinding,
    ) -> str:

        """
        Resolve only physically bound logical object.column
        references inside an expression.

        Example: a Cortex text function over a bound logical field is
        qualified with the physical object and column names.

        SNOWFLAKE.CORTEX is preserved because it is not a
        physically bound KPI field.
        """

        pattern = re.compile(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\."
            r"([A-Za-z_][A-Za-z0-9_]*)\b"
        )

        def replace(match):

            logical_field = (
                f"{match.group(1)}."
                f"{match.group(2)}"
            )

            try:
                return KPIExecutor._bound_field(
                    logical_field,
                    binding,
                )
            
            except ValueError:
                #Not a KPI physical field.
                #Preserve expressions such as : 
                #
                # SNOWFLAKE.CORTEX
                #
                return match.group(0)

        return pattern.sub(
            replace,
            expression,
        )

    @staticmethod
    def _extract_fields(
        steps,
    ) -> set[str]:

        fields = set()

        for step in steps:
            fields.update(step.fields)

        return fields

    # ==========================================================
    # IDENTIFIERS
    # ==========================================================

    @staticmethod
    def _quote_identifier(
        identifier: str,
    ) -> str:

        escaped = identifier.replace(
            '"',
            '""',
        )

        return f'"{escaped}"'
