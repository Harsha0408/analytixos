"""Live Snowflake System DMF verification. Opt in only on a disposable test role/schema."""
import os
import uuid

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.skipif(os.getenv("SNOWFLAKE_INTEGRATION_ENABLED") != "1", reason="set SNOWFLAKE_INTEGRATION_ENABLED=1 to run live Snowflake tests")
def test_live_snowflake_system_dmf_returns_real_measurement():
    from app.config.settings import load_config
    from app.services.snowflake_connection import SnowflakeConnectionFactory
    from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
    from app.services.analytics.snowflake_data_quality import SnowflakeDataQualityService

    config = load_config()
    connection = SnowflakeConnectionFactory(config.snowflake).connect()
    suffix = uuid.uuid4().hex[:12].upper()
    table = f"AI_DMF_CHECK_{suffix}"
    fqn = f'"{config.snowflake.database}"."{config.snowflake.schema_name}"."{table}"'
    gateway = SnowflakeExecutionGateway(connection, allowed_tables={fqn})
    try:
        # The unique temporary object is isolated to this integration session.
        connection.cursor().execute(f"CREATE TEMPORARY TABLE {fqn} (QUALITY_VALUE NUMBER)")
        connection.cursor().execute(f"INSERT INTO {fqn} (QUALITY_VALUE) VALUES (1), (2), (NULL)")
        service = SnowflakeDataQualityService(connection, gateway=gateway)
        measured = service._dmf("NULL_PERCENT", fqn, '"QUALITY_VALUE"', "QUALITY_VALUE")
        assert measured["implementation"] == "snowflake_system_dmf"
        assert measured["status"] == "success", measured
        assert float(measured["value"]) > 0
        row_count = service._row_count(fqn)
        assert row_count["status"] == "success", row_count
        assert int(row_count["value"]) == 3
    finally:
        try:
            connection.cursor().execute(f"DROP TABLE IF EXISTS {fqn}")
        finally:
            connection.close()
