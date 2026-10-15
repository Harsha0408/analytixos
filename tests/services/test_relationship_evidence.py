import pandas as pd

from app.artifacts.analytics import RelationshipCandidate
from app.artifacts.entity_blueprint import (
    EntityBlueprint,
    EntityDefinition,
    RelationshipDefinition,
    RelationshipType,
)
from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
from app.services.analytics.relationship_detector import RelationshipDetector
from app.services.analytics.relationship_evidence import attach_relationship_keys, relationship_support


def _table(name, columns, rows=3):
    return TableProfile(
        name=name,
        row_count=rows,
        columns=[
            ColumnProfile(name=c, data_type=t, nullable=False, null_count=0, distinct_count=rows, sample_values=[])
            for c, t in columns
        ],
    )


def test_relationship_detector_ignores_shared_measures_and_labels():
    tables = {
        "disputes": pd.DataFrame({"TXN_ID": [1, 2, 3], "AMOUNT": [10, 20, 30], "CHANNEL": ["WEB", "WEB", "POS"]}),
        "transactions": pd.DataFrame({"TXN_ID": [1, 2, 3], "AMOUNT": [10, 20, 30], "CHANNEL": ["WEB", "WEB", "POS"]}),
    }
    candidates = RelationshipDetector().detect(tables)
    assert [(c.left_column, c.right_column) for c in candidates] == [("TXN_ID", "TXN_ID")]


def test_missing_relationship_keys_are_resolved_from_source_evidence():
    source = SourceProfile(
        source_type="csv",
        tables=[
            _table("disputes", [("DISPUTE_ID", "NUMBER"), ("TXN_ID", "NUMBER")]),
            _table("transactions", [("TXN_ID", "NUMBER"), ("AMOUNT", "NUMBER")]),
        ],
        relationship_candidates=[
            RelationshipCandidate(
                left_table="disputes", left_column="TXN_ID",
                right_table="transactions", right_column="TXN_ID",
                confidence=0.99, overlap_rate=1.0,
                cardinality="one_to_one", validated=True,
            )
        ],
    )
    blueprint = EntityBlueprint(
        entities=[
            EntityDefinition(name="Dispute", source_table="disputes", entity_type="event", primary_keys=["DISPUTE_ID"], confidence=0.99),
            EntityDefinition(name="Transaction", source_table="transactions", entity_type="object", primary_keys=["TXN_ID"], confidence=0.99),
        ],
        relationships=[RelationshipDefinition(
            source_entity="Dispute", target_entity="Transaction",
            relationship_type=RelationshipType.MANY_TO_ONE, confidence=0.99,
        )],
    )
    attach_relationship_keys(blueprint, source)
    rel = blueprint.relationships[0]
    assert rel.source_key == ["TXN_ID"]
    assert rel.target_key == ["TXN_ID"]


def test_model_planner_reports_grain_only_when_key_is_observed_unique():
    from app.artifacts.analytical_model import AnalyticalModelType
    from app.artifacts.entity_blueprint import EntityBlueprint, EntityDefinition
    from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
    from app.state.platform_state import PlatformFactoryState
    from app.services.analytics.model_planner import AnalyticalModelPlanner

    state = PlatformFactoryState(
        project_name="generic_schema",
        source_profile=SourceProfile(source_type="file", tables=[TableProfile(
            name="observations", row_count=3, columns=[
                ColumnProfile(name="record_ref", data_type="VARCHAR", nullable=False, null_count=0, distinct_count=3),
                ColumnProfile(name="measurement", data_type="FLOAT", nullable=True, null_count=1, distinct_count=2),
            ],
        )]),
        entity_blueprint=EntityBlueprint(entities=[EntityDefinition(
            name="Observed Record", source_table="observations", entity_type="record",
            primary_keys=["record_ref"], confidence=0.9,
        )], relationships=[]),
    )
    plan = AnalyticalModelPlanner().plan(state)
    assert plan.model_type == AnalyticalModelType.SEPARATE
    assert plan.relationship_count == 0
    assert "one row per record_ref" in plan.tables[0].grain
    assert "unique key" in plan.tables[0].grain


def test_model_planner_does_not_claim_unverified_key_is_grain():
    from app.artifacts.entity_blueprint import EntityBlueprint, EntityDefinition
    from app.artifacts.source_profile import ColumnProfile, SourceProfile, TableProfile
    from app.state.platform_state import PlatformFactoryState
    from app.services.analytics.model_planner import AnalyticalModelPlanner

    state = PlatformFactoryState(
        project_name="unkeyed_schema",
        source_profile=SourceProfile(source_type="file", tables=[TableProfile(
            name="observations", row_count=3, columns=[
                ColumnProfile(name="record_ref", data_type="VARCHAR", nullable=True, null_count=1, distinct_count=2),
                ColumnProfile(name="measurement", data_type="FLOAT", nullable=False, null_count=0, distinct_count=3),
            ],
        )]),
        entity_blueprint=EntityBlueprint(entities=[EntityDefinition(
            name="Observed Record", source_table="observations", entity_type="record",
            primary_keys=["record_ref"], confidence=0.9,
        )], relationships=[]),
    )
    plan = AnalyticalModelPlanner().plan(state)
    assert "no complete unique key verified" in plan.tables[0].grain


def test_relationship_candidate_is_rejected_when_current_source_profile_lacks_candidate_column():
    from app.artifacts.analytics import RelationshipCandidate
    source = SourceProfile(
        source_type="file",
        tables=[
            _table("left_source", [("join_ref", "VARCHAR")]),
            _table("right_source", [("other_ref", "VARCHAR")]),
        ],
        relationship_candidates=[RelationshipCandidate(
            left_table="left_source", left_column="stale_ref",
            right_table="right_source", right_column="other_ref",
            confidence=0.99, overlap_rate=1.0, cardinality="one_to_one", validated=True,
        )],
    )
    result = relationship_support(source, "left_source", "right_source", ["stale_ref"], ["other_ref"])
    assert result["supported"] is False
    assert "no_validated_value_evidence" in result["reason"]
