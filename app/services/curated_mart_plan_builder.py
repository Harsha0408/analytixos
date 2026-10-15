from app.services.snowflake_identifiers import physical_mart_name
from app.artifacts.mart_execution_plan import (
    MartExecutionObject,
    MartExecutionPlan,
)


class CuratedMartPlanBuilder:
    """
    Converts an approved MartPlan plus the current ingestion
    batch into a physical CURATED execution plan.

    No SQL is generated here.
    No Snowflake statements are executed here.
    """

    def build(
        self,
        mart_plan,
        project_id: str,
        batch_id: str,
        database: str,
        bronze_schema: str,
        bronze_table_map: dict[str, str] | None = None,
        warehouse: str | None = None,
        target_lag: str | None = None,
    ) -> MartExecutionPlan:

        if mart_plan is None:
            raise ValueError(
                "Curated mart planning requires a MartPlan"
            )
        
        if not project_id:
            raise ValueError(
                "Curated mart planning requires a project_id"
            )

        if not batch_id:
            raise ValueError(
                "Curated mart planning requires a batch_id"
            )

        if not database:
            raise ValueError(
                "Curated mart planning requires a database"
            )

        if not bronze_schema:
            raise ValueError(
                "Curated mart planning requires a Bronze schema"
            )

        objects = []

        for mart_object in mart_plan.objects:

            mapped = (bronze_table_map or {}).get(mart_object.source_table.strip().lower())
            source_table = mapped or (
                f"{project_id.upper()}_"
                f"{mart_object.source_table.upper()}_"
                f"{batch_id.upper()}"
            )

            columns = [
                column.name
                for column in mart_object.columns
            ]

            objects.append(
                MartExecutionObject(
                    logical_name=mart_object.name,
                    source_database=database,
                    source_schema=bronze_schema,
                    source_table=source_table,
                    target_database=database,
                    target_schema=mart_plan.schema_name,
                    target_table=(
                        mart_object.physical_name
                        or physical_mart_name(project_id, mart_object.name)
                    ),
                    columns=columns,
                    strategy=getattr(mart_object, "physical_strategy", "table"),
                    warehouse=warehouse,
                    target_lag=target_lag,
                )
            )

        return MartExecutionPlan(
            objects=objects
        )