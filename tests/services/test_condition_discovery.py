from app.services.kpi.condition_discovery import (
    ConditionDiscovery,
)


class FakeCursor:

    def __init__(self):
        self.executed = []

    def execute(
        self,
        query,
        params=None,
    ):
        self.executed.append(
            (query, params)
        )

    def fetchall(self):
        return [
            ("completed", 60),
            ("pending", 25),
            ("cancelled", 15),
        ]

    def close(self):
        pass


class FakeConnection:

    def __init__(self):
        self.cursor_instance = FakeCursor()

    def cursor(self):
        return self.cursor_instance


def test_discovers_categorical_values():

    discovery = ConditionDiscovery(
        FakeConnection()
    )

    result = discovery.discover(
        database="AUTO_ANALYTICS_DB",
        schema="BRONZE",
        table="ORDERS",
        column="STATUS",
        data_type="VARCHAR",
        distinct_count=3,
    )

    assert len(result) == 3

    assert result[0].field == "STATUS"
    assert result[0].value == "completed"
    assert result[0].frequency == 60

    assert (
        result[0].confidence
        == 0.6
    )


def test_high_cardinality_column_skipped():

    discovery = ConditionDiscovery(
        FakeConnection()
    )

    result = discovery.discover(
        database="AUTO_ANALYTICS_DB",
        schema="BRONZE",
        table="ORDERS",
        column="CUSTOMER_ID",
        data_type="VARCHAR",
        distinct_count=10000,
    )

    assert result == []


def test_numeric_column_skipped():

    discovery = ConditionDiscovery(
        FakeConnection()
    )

    result = discovery.discover(
        database="AUTO_ANALYTICS_DB",
        schema="BRONZE",
        table="ORDERS",
        column="REVENUE",
        data_type="NUMBER",
        distinct_count=10,
    )

    assert result == []


def test_zero_distinct_values_skipped():

    discovery = ConditionDiscovery(
        FakeConnection()
    )

    result = discovery.discover(
        database="AUTO_ANALYTICS_DB",
        schema="BRONZE",
        table="ORDERS",
        column="STATUS",
        data_type="VARCHAR",
        distinct_count=0,
    )

    assert result == []
