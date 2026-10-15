class FakeCuratedMartExecutor:
    """
    Test double for CuratedMartExecutor.

    It preserves the execution boundary without connecting
    to Snowflake. The supplied MartExecutionPlan is recorded
    so tests can verify that physical mart execution occurred.
    """

    def __init__(self):
        self.executed_plans = []

    def execute(self, plan):
        self.executed_plans.append(plan)

        return [
            {
                "logical_name": execution_object.logical_name,
                "source_table": execution_object.source_table,
                "target_table": execution_object.target_table,
                "query_id": "FAKE_MART_QUERY_ID",
            }
            for execution_object in plan.objects
        ]