
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.artifacts.execution_result import (
    ExecutionResult,
    ExecutionStatus,
)
from app.artifacts.merge_plan import MergePlan
from app.services.snowflake_merge import generate_merge_sql


class SnowflakeExecutor:
    """
    Controlled Snowflake execution boundary.

    Only validated MergePlan objects are accepted.
    SQL generation remains deterministic and is delegated
    to snowflake_merge.generate_merge_sql().
    """

    def __init__(self, connection=None, gateway=None):
        self.connection = connection
        self.gateway = gateway

    def execute_merge(
        self,
        plan: MergePlan,
    ) -> ExecutionResult:

        if self.connection is None:
            raise RuntimeError(
                "Snowflake connection is not configured"
            )

        sql = generate_merge_sql(plan)

        try:
            gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
            result = gateway.execute(sql, allowed_tables={plan.target_table, plan.source_table}, allowed_statement_types={"MERGE"})
            rows_inserted = rows_updated = 0
            if result.rows:
                try:
                    rows_inserted, rows_updated = self._extract_merge_counts(result.rows[0])
                except Exception:
                    pass
            return ExecutionResult(status=ExecutionStatus.SUCCESS, statement_type="MERGE", query_id=result.query_id, rows_inserted=rows_inserted, rows_updated=rows_updated)
        except Exception as exc:
            return ExecutionResult(status=ExecutionStatus.FAILED, statement_type="MERGE", error_message=str(exc))

    @staticmethod
    def _extract_merge_counts(
        result,
    ) -> tuple[int, int]:
        """
        Extract insert/update counts when the Snowflake
        connector exposes them.

        Unknown result shapes safely fall back to zero.
        """

        if not isinstance(result, (tuple, list)):
            return 0, 0

        if len(result) < 2:
            return 0, 0

        try:
            inserted = int(result[0] or 0)
            updated = int(result[1] or 0)

            if inserted < 0 or updated < 0:
                return 0, 0

            return inserted, updated

        except (TypeError, ValueError):
            return 0, 0