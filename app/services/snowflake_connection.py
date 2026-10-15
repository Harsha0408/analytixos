
import snowflake.connector

from app.config.settings import SnowflakeConfig


class SnowflakeConnectionFactory:
    """Create Snowflake connections using password, PAT, or RSA key-pair auth."""

    def __init__(self, config: SnowflakeConfig):
        self.config = config

    def connect(self):
        common = {
            "account": self.config.account,
            "user": self.config.user,
            "role": self.config.role,
            "warehouse": self.config.warehouse,
            "database": self.config.database,
            "schema": self.config.schema_name,
        }

        if self.config.private_key_path:
            return snowflake.connector.connect(
                **common,
                authenticator="SNOWFLAKE_JWT",
                private_key_file=self.config.private_key_path,
            )

        if self.config.pat:
            return snowflake.connector.connect(
                **common,
                authenticator="PROGRAMMATIC_ACCESS_TOKEN",
                password=self.config.pat,
            )

        if self.config.password:
            return snowflake.connector.connect(
                **common,
                password=self.config.password,
            )

        raise ValueError(
            "Configure SNOWFLAKE_PASSWORD, SNOWFLAKE_PAT, "
            "or SNOWFLAKE_PRIVATE_KEY_PATH."
        )
