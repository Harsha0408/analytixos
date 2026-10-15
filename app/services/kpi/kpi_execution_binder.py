from __future__ import annotations

from app.artifacts.kpi_execution_binding import (
    KPIExecutionBinding,
    KPIFieldBinding,
)


class KPIExecutionBinder:
    """
    Resolve logical mart fields into their deterministic physical
    Snowflake locations.

    KPI definitions remain logical, for example:

        Product.PRODUCT_ID

    The binding must resolve that logical field to the physical CURATED
    table actually materialized for the project, for example:

        PILOT_890D040761E1_PRODUCT.PRODUCT_ID

    No business/domain assumptions are made here. The physical table is
    taken directly from the MartObject in the supplied MartPlan.
    """

    def bind(
        self,
        plan,
        mart_plan,
        database: str,
        schema: str,
    ) -> KPIExecutionBinding:

        if mart_plan is None:
            raise ValueError(
                "Execution binding requires a mart plan"
            )

        bindings = []

        for step in plan.steps:
            # Bind every field participating in the operation, not just the
            # primary measure. Window partitions/order fields and grouping
            # dimensions are physical dependencies too.
            logical_fields = list(step.fields or [])
            logical_fields.extend(step.group_by or [])
            logical_fields.extend(step.partition_by or [])
            logical_fields.extend(step.order_by or [])
            for logical_field in dict.fromkeys(logical_fields):
                bindings.append(
                    self._resolve_field(
                        logical_field=logical_field,
                        mart_plan=mart_plan,
                        database=database,
                        schema=schema,
                    )
                )

        if not bindings:
            raise ValueError(
                f"KPI has no executable fields: {plan.kpi_name}"
            )

        return KPIExecutionBinding(
            kpi_name=plan.kpi_name,
            fields=bindings,
        )

    @staticmethod
    def _resolve_field(
        logical_field: str,
        mart_plan,
        database: str,
        schema: str,
    ) -> KPIFieldBinding:

        parts = logical_field.split(".", 1)

        if len(parts) != 2:
            raise ValueError(
                "KPI fields must use 'object.column' format: "
                f"{logical_field}"
            )

        object_name = parts[0].strip().lower()
        column_name = parts[1].strip().lower()

        for obj in mart_plan.objects:

            logical_names = {obj.name.strip().lower()}
            logical_names.update(
                alias.strip().lower()
                for alias in (getattr(obj, "logical_aliases", None) or [])
                if isinstance(alias, str) and alias.strip()
            )
            if object_name not in logical_names:
                continue

            for column in obj.columns:

                if column.name.strip().lower() != column_name:
                    continue

                # The CURATED mart owns the physical Snowflake table name.
                # Use it whenever the artifact exposes physical_name.
                # The logical object name remains the compatibility
                # fallback for older artifact versions.
                physical_table = (
                    getattr(obj, "physical_name", None)
                    or obj.name
                )

                return KPIFieldBinding(
                    logical_field=logical_field,
                    database=database,
                    schema_name=schema,
                    table=physical_table,
                    column=column.name,
                )

            raise ValueError(
                f"Column '{column_name}' does not exist on mart object "
                f"'{object_name}'"
            )

        raise ValueError(
            f"Mart object '{object_name}' does not exist"
        )
