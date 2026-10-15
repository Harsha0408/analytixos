from unittest.mock import patch

import pytest

from app.config.settings import SnowflakeConfig
from app.services.snowflake_connection import SnowflakeConnectionFactory


def valid_config():
    return SnowflakeConfig(
        account="test_account",
        user="test_user",
        password="test_password",
        role="ACCOUNTADMIN",
        warehouse="TEST_WH",
        database="TEST_DB",
        schema_name="PUBLIC",
        private_key_path="/tmp/test_key.p8",
    )


def test_connection_factory_stores_config():
    config = valid_config()

    factory = SnowflakeConnectionFactory(config)

    assert factory.config is config


@patch("app.services.snowflake_connection.snowflake.connector.connect")
def test_connection_passes_configuration(mock_connect):
    factory = SnowflakeConnectionFactory(valid_config())

    factory.connect()

    mock_connect.assert_called_once_with(
        account="test_account",
        user="test_user",
        authenticator="SNOWFLAKE_JWT",
        private_key_file="/tmp/test_key.p8",
        role="ACCOUNTADMIN",
        warehouse="TEST_WH",
        database="TEST_DB",
        schema="PUBLIC",
    )


@patch("app.services.snowflake_connection.snowflake.connector.connect")
def test_connection_returns_connector_connection(mock_connect):
    expected = object()
    mock_connect.return_value = expected

    result = SnowflakeConnectionFactory(valid_config()).connect()

    assert result is expected


@patch("app.services.snowflake_connection.snowflake.connector.connect")
def test_connection_failure_propagates(mock_connect):
    mock_connect.side_effect = RuntimeError("connection failed")

    with pytest.raises(RuntimeError, match="connection failed"):
        SnowflakeConnectionFactory(valid_config()).connect()


def test_missing_account_rejected():
    with pytest.raises(Exception):
        SnowflakeConfig(
            account="",
            user="test_user",
            password="test_password",
            role="ACCOUNTADMIN",
            warehouse="TEST_WH",
            database="TEST_DB",
            schema_name="PUBLIC",
            private_key_path="/tmp/test_key.p8",
        )


def test_missing_user_rejected():
    with pytest.raises(Exception):
        SnowflakeConfig(
            account="test_account",
            user="",
            password="test_password",
            role="ACCOUNTADMIN",
            warehouse="TEST_WH",
            database="TEST_DB",
            schema_name="PUBLIC",
            private_key_path="/tmp/test_key.p8",
        )


def test_missing_all_authentication_methods_rejected():
    with pytest.raises(Exception):
        SnowflakeConfig(
            account="test_account",
            user="test_user",
            password=None,
            role="ACCOUNTADMIN",
            warehouse="TEST_WH",
            database="TEST_DB",
            schema_name="PUBLIC",
            private_key_path="",
            pat=None,
        )


def test_unknown_config_field_rejected():
    with pytest.raises(Exception):
        SnowflakeConfig(
            account="test_account",
            user="test_user",
            password="test_password",
            role="ACCOUNTADMIN",
            warehouse="TEST_WH",
            database="TEST_DB",
            schema_name="PUBLIC",
            private_key_path="/tmp/test_key.p8",
            hallucinated_field="bad",
        )