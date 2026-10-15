import pytest

from app.config.settings import load_config
from app.services.snowflake_connection import (
    SnowflakeConnectionFactory,
)


@pytest.mark.integration
def test_live_snowflake_connection():
    config = load_config()

    factory = SnowflakeConnectionFactory(
        config.snowflake
    )

    connection = factory.connect()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                CURRENT_VERSION(),
                CURRENT_ACCOUNT(),
                CURRENT_USER(),
                CURRENT_ROLE(),
                CURRENT_WAREHOUSE(),
                CURRENT_DATABASE(),
                CURRENT_SCHEMA()
            """
        )

        row = cursor.fetchone()

        assert row is not None
        assert row[0] is not None
        assert row[1] is not None
        assert row[2] is not None
        assert row[3] is not None
        assert row[4] is not None

    finally:
        connection.close()