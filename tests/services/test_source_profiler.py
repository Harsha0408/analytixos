from app.services.source_profiler import SourceProfiler


class FakeCursor:

    def __init__(self):
        self.executed = []
        self.description = []

    def execute(self, query, params=None):
        self.executed.append(
            (query, params)
        )

        if "COUNT(*) AS __ROW_COUNT__" in query:
            self.description = [
                ("__ROW_COUNT__",),
                ("__C0_NULL_COUNT",),
                ("__C0_DISTINCT_COUNT",),
                ("__C0_MIN",),
                ("__C0_MAX",),
                ("__C0_AVG",),
                ("__C1_NULL_COUNT",),
                ("__C1_DISTINCT_COUNT",),
                ("__C1_MIN",),
                ("__C1_MAX",),
            ]

    def fetchall(self):
        query = self.executed[-1][0]

        if "INFORMATION_SCHEMA.COLUMNS" in query:
            return [
                (
                    "CUSTOMER_ID",
                    "NUMBER",
                    "NO",
                ),
                (
                    "NAME",
                    "VARCHAR",
                    "YES",
                ),
            ]

        return []

    def fetchone(self):
        query = self.executed[-1][0]

        if "COUNT(*) AS __ROW_COUNT__" in query:
            return (
                100,     # row count

                0,       # CUSTOMER_ID null
                100,     # CUSTOMER_ID distinct
                1,       # CUSTOMER_ID min
                100,     # CUSTOMER_ID max
                50.5,    # CUSTOMER_ID avg

                4,       # NAME null
                96,      # NAME distinct
                "Alice", # NAME min
                "Zoe",   # NAME max
            )

        return (0,)

    def close(self):
        pass


class FakeConnection:

    def __init__(self):
        self.cursor_instance = FakeCursor()

    def cursor(self):
        return self.cursor_instance


def test_profile_table():

    profiler = SourceProfiler(
        FakeConnection()
    )

    result = profiler.profile_table(
        database="AUTO_ANALYTICS_DB",
        schema="BRONZE",
        table="CUSTOMERS",
    )

    assert result.name == "CUSTOMERS"
    assert result.row_count == 100
    assert len(result.columns) == 2

    assert result.columns[0].name == "CUSTOMER_ID"
    assert result.columns[0].data_type == "NUMBER"
    assert result.columns[0].nullable is False
    assert result.columns[0].null_count == 0


    assert result.columns[1].name == "NAME"
    assert result.columns[1].null_count == 4


def test_profile_table_includes_column_statistics():

    profiler = SourceProfiler(
        FakeConnection()
    )

    result = profiler.profile_table(
        database="AUTO_ANALYTICS_DB",
        schema="BRONZE",
        table="CUSTOMERS",
    )

    customer_id = result.columns[0]

    assert customer_id.distinct_count == 100
    assert customer_id.min_value == "1"
    assert customer_id.max_value == "100"
    assert customer_id.avg_value == 50.5

    name = result.columns[1]

    assert name.distinct_count == 96
    assert name.min_value == "Alice"
    assert name.max_value == "Zoe"
    assert name.avg_value is None


def test_profile_multiple_tables():

    profiler = SourceProfiler(
        FakeConnection()
    )

    result = profiler.profile_tables(
        database="AUTO_ANALYTICS_DB",
        schema="BRONZE",
        tables=[
            "CUSTOMERS",
            "ORDERS",
        ],
    )

    assert len(result.tables) == 2
    assert result.source_type == "snowflake"


def test_missing_table_rejected():

    class EmptyCursor(FakeCursor):

        def fetchall(self):
            return []

    class EmptyConnection:

        def cursor(self):
            return EmptyCursor()

    profiler = SourceProfiler(
        EmptyConnection()
    )

    try:
        profiler.profile_table(
            database="AUTO_ANALYTICS_DB",
            schema="BRONZE",
            table="DOES_NOT_EXIST",
        )

        assert False

    except ValueError as exc:
        assert "does not exist" in str(exc)