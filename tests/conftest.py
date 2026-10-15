import os

# sqlglot is mandatory in the application/runtime. The constrained test suite can
# opt into lexical parsing in offline environments where dependencies cannot be
# downloaded; AST-specific tests are separately gated on sqlglot availability.
os.environ.setdefault("SNOWFLAKE_SQL_ALLOW_LEXICAL_FALLBACK", "1")


def pytest_collection_modifyitems(config, items):
    """Keep live Snowflake tests opt-in; never require credentials for unit tests."""
    import pytest

    if os.getenv("SNOWFLAKE_INTEGRATION_ENABLED") == "1":
        return
    skip_live = pytest.mark.skip(
        reason="live Snowflake integration test; set SNOWFLAKE_INTEGRATION_ENABLED=1 to opt in"
    )
    for item in items:
        if item.get_closest_marker("integration"):
            item.add_marker(skip_live)
