from types import SimpleNamespace

from app.agents.validation.validation_agent import ValidationAgent
from app.artifacts.analytics import RelationshipCandidate
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
    RelationshipDefinition,
    RelationshipType,
)
from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.artifacts.validation_report import ValidationStatus
from app.state.platform_state import PlatformFactoryState


class FakeGateway:
    def __init__(self, *, result_rows=((0,),), error=None):
        self.result_rows = list(result_rows)
        self.error = error
        self.calls = []

    def execute(self, sql, **kwargs):
        self.calls.append((sql, kwargs))
        if self.error:
            raise self.error
        return SimpleNamespace(rows=self.result_rows)


def _profile():
    return SourceProfile(
        source_type="multi_file",
        tables=[
            TableProfile(
                name="transactions",
                row_count=3,
                columns=[
                    ColumnProfile(name="transaction_id", data_type="NUMBER", nullable=False, null_count=0),
                    ColumnProfile(name="customer_id", data_type="VARCHAR", nullable=False, null_count=0),
                ],
            ),
            TableProfile(
                name="disputes",
                row_count=2,
                columns=[
                    ColumnProfile(name="dispute_id", data_type="NUMBER", nullable=False, null_count=0),
                    ColumnProfile(name="transaction_id", data_type="NUMBER", nullable=False, null_count=0),
                ],
            ),
        ],
    )


def _blueprint():
    return EntityBlueprint(
        entities=[
            EntityDefinition(
                name="transaction",
                source_table="transactions",
                entity_type="transaction",
                primary_keys=["transaction_id"],
                confidence=0.99,
            ),
            EntityDefinition(
                name="dispute",
                source_table="disputes",
                entity_type="dispute",
                primary_keys=["dispute_id"],
                confidence=0.99,
            ),
        ],
        relationships=[
            RelationshipDefinition(
                source_entity="dispute",
                target_entity="transaction",
                relationship_type=RelationshipType.MANY_TO_ONE,
                source_key=["transaction_id"],
                target_key=["transaction_id"],
                confidence=0.95,
            )
        ],
    )


def _state():
    return PlatformFactoryState(
        project_name="pilot_75b1014650e2",
        source_profile=_profile(),
        entity_blueprint=_blueprint(),
        cleaned_table_map={
            "transactions": "PILOT_75B1014650E2_TRANSACTIONS_CLEANED",
            "disputes": "PILOT_75B1014650E2_DISPUTES_CLEANED",
        },
    )


def test_relationship_validation_uses_physical_cleaned_tables_and_exact_allowlist():
    agent = ValidationAgent(
        connection=object(),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
    )
    gateway = FakeGateway(result_rows=[(0,)])
    agent.gateway = gateway

    check = agent._check_relationship_value_evidence(_state())

    assert check.status == ValidationStatus.PASSED
    assert len(gateway.calls) == 1
    sql, kwargs = gateway.calls[0]
    assert '"PILOT_75B1014650E2_DISPUTES_CLEANED"' in sql
    assert '"PILOT_75B1014650E2_TRANSACTIONS_CLEANED"' in sql
    assert 'AUTO_ANALYTICS_DB.CLEANED."transactions"' not in sql
    assert 'AUTO_ANALYTICS_DB.CLEANED."disputes"' not in sql
    expected = {
        "AUTO_ANALYTICS_DB.CLEANED.PILOT_75B1014650E2_DISPUTES_CLEANED",
        "AUTO_ANALYTICS_DB.CLEANED.PILOT_75B1014650E2_TRANSACTIONS_CLEANED",
    }
    assert kwargs["allowed_tables"] == expected
    assert set(kwargs["table_columns"]) == expected


def test_relationship_validation_preserves_canonical_lowercase_column_identifiers():
    agent = ValidationAgent(
        connection=object(),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
    )
    state = _state()
    state.entity_blueprint.relationships[0].source_key = ["TRANSACTION_ID"]
    state.entity_blueprint.relationships[0].target_key = ["TRANSACTION_ID"]
    gateway = FakeGateway(result_rows=[(0,)])
    agent.gateway = gateway

    check = agent._check_relationship_value_evidence(state)

    assert check.status == ValidationStatus.PASSED
    sql, kwargs = gateway.calls[0]
    # Cleaned columns are canonical lowercase and persisted quoted. The
    # validation query must use the identical case rather than uppercase them.
    assert 'child."transaction_id"' in sql
    assert 'parent."transaction_id"' in sql
    assert '"TRANSACTION_ID"' not in sql
    assert kwargs["table_columns"]["AUTO_ANALYTICS_DB.CLEANED.PILOT_75B1014650E2_DISPUTES_CLEANED"] == {"transaction_id"}


def test_relationship_validation_resolves_model_key_case_and_original_header_to_prepared_column():
    state = _state()
    relationship = state.entity_blueprint.relationships[0]
    relationship.source_key = ["TRANSACTION ID"]
    relationship.target_key = ["TRANSACTION_ID"]

    agent = ValidationAgent(
        connection=object(),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
    )
    gateway = FakeGateway(result_rows=[(0,)])
    agent.gateway = gateway

    check = agent._check_relationship_value_evidence(state)

    assert check.status == ValidationStatus.PASSED
    sql, _ = gateway.calls[0]
    assert 'child."transaction_id"' in sql
    assert 'parent."transaction_id"' in sql
    assert '"TRANSACTION_ID"' not in sql
    assert '"TRANSACTION ID"' not in sql


def test_invalid_declared_keys_fall_back_to_matching_observed_relationship_evidence():
    state = _state()
    relationship = state.entity_blueprint.relationships[0]
    relationship.source_key = ["model_guessed_child_key"]
    relationship.target_key = ["model_guessed_parent_key"]
    state.source_profile.relationship_candidates = [
        RelationshipCandidate(
            left_table="disputes",
            left_column="transaction_id",
            right_table="transactions",
            right_column="transaction_id",
            confidence=0.97,
            overlap_rate=0.99,
            cardinality="many_to_one",
            validated=True,
        )
    ]

    agent = ValidationAgent(
        connection=object(),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
    )
    gateway = FakeGateway(result_rows=[(0,)])
    agent.gateway = gateway

    check = agent._check_relationship_value_evidence(state)

    assert check.status == ValidationStatus.PASSED
    sql, _ = gateway.calls[0]
    assert 'child."transaction_id"' in sql
    assert 'parent."transaction_id"' in sql


def test_quote_identifier_preserves_case_and_escapes_embedded_quotes():
    assert ValidationAgent._quote_identifier("customer_id") == '"customer_id"'
    assert ValidationAgent._quote_identifier('odd"field') == '"odd""field"'


def test_relationship_validation_surfaces_gateway_error_without_cursor_nameerror():
    import pytest

    agent = ValidationAgent(
        connection=object(),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
    )
    agent.gateway = FakeGateway(error=ValueError("table outside approved catalog"))

    with pytest.raises(RuntimeError, match="Relationship-value SQL failed") as exc_info:
        agent._check_relationship_value_evidence(_state())

    assert "table outside approved catalog" in str(exc_info.value)
    assert "NameError" not in str(exc_info.value)


def test_relationship_validation_fails_clearly_when_physical_table_mapping_is_missing():
    import pytest

    agent = ValidationAgent(
        connection=object(),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
    )
    gateway = FakeGateway()
    agent.gateway = gateway
    state = _state()
    state.cleaned_table_map.pop("transactions")

    with pytest.raises(ValueError, match="cannot resolve logical tables to physical CLEANED tables") as exc_info:
        agent._check_relationship_value_evidence(state)

    assert "transactions" in str(exc_info.value)
    assert gateway.calls == []


def test_generated_relationship_query_passes_real_sql_guard_when_sqlglot_is_installed():
    import pytest
    pytest.importorskip("sqlglot")
    from app.services.security.sql_guard import SQLGuard

    agent = ValidationAgent(
        connection=object(),
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
    )
    gateway = FakeGateway(result_rows=[(0,)])
    agent.gateway = gateway
    agent._check_relationship_value_evidence(_state())
    sql, kwargs = gateway.calls[0]

    analysis = SQLGuard().validate(
        sql,
        allowed_tables=kwargs["allowed_tables"],
        table_columns=kwargs["table_columns"],
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
        allowed_statement_types={"SELECT"},
        strict_columns=True,
    )

    assert set(analysis.tables) == {
        "auto_analytics_db.cleaned.pilot_75b1014650e2_disputes_cleaned",
        "auto_analytics_db.cleaned.pilot_75b1014650e2_transactions_cleaned",
    }


def test_relationship_validation_merges_column_catalog_for_entities_from_same_physical_table():
    """Single-file entity splits can create a self-join over one CLEANED table."""
    from app.artifacts.entity_blueprint import RelationshipType

    state = PlatformFactoryState(
        project_name="pilot_single_file",
        source_profile=SourceProfile(
            source_type="file",
            tables=[
                TableProfile(
                    name="bakery",
                    row_count=3,
                    columns=[
                        ColumnProfile(name="product_id", data_type="VARCHAR", nullable=False, null_count=0),
                        ColumnProfile(name="recommended_product", data_type="VARCHAR", nullable=True, null_count=1),
                    ],
                )
            ],
        ),
        entity_blueprint=EntityBlueprint(
            entities=[
                EntityDefinition(name="Product", source_table="bakery", entity_type="product", primary_keys=["product_id"], confidence=0.9),
                EntityDefinition(name="Product Recommendation", source_table="bakery", entity_type="recommendation", primary_keys=["recommended_product"], confidence=0.8),
            ],
            relationships=[
                RelationshipDefinition(
                    source_entity="Product",
                    target_entity="Product Recommendation",
                    relationship_type=RelationshipType.ONE_TO_MANY,
                    source_key=["product_id"],
                    target_key=["recommended_product"],
                    confidence=0.7,
                )
            ],
        ),
        cleaned_table_map={"bakery": "PILOT_SINGLE_FILE_BAKERY_CLEANED"},
    )
    agent = ValidationAgent(connection=object(), database="AUTO_ANALYTICS_DB", schema="CLEANED")
    gateway = FakeGateway(result_rows=[(0,)])
    agent.gateway = gateway

    check = agent._check_relationship_value_evidence(state)

    assert check.status == ValidationStatus.PASSED
    assert len(gateway.calls) == 1
    _, kwargs = gateway.calls[0]
    physical_fqn = "AUTO_ANALYTICS_DB.CLEANED.PILOT_SINGLE_FILE_BAKERY_CLEANED"
    assert kwargs["allowed_tables"] == {physical_fqn}
    # Both aliases are backed by the same physical table, so the supplied strict
    # catalog must preserve both keys instead of overwriting the first one.
    assert kwargs["table_columns"][physical_fqn] == {"product_id", "recommended_product"}

    # Exercise the real strict SQL guard against the generated self-join, not
    # only the FakeGateway argument shape. This catches alias/FQN catalog drift.
    from app.services.security.sql_guard import SQLGuard
    SQLGuard().validate(
        gateway.calls[0][0],
        allowed_tables=kwargs["allowed_tables"],
        table_columns=kwargs["table_columns"],
        database="AUTO_ANALYTICS_DB",
        schema="CLEANED",
        allowed_statement_types={"SELECT"},
        strict_columns=True,
    )
