from app.artifacts.analytics import RelationshipCandidate
from app.artifacts.business_ontology import BusinessOntology
from app.artifacts.entity_blueprint import EntityBlueprint, EntityDefinition, RelationshipDefinition, RelationshipType
from app.artifacts.source_profile import SourceProfile, TableProfile, ColumnProfile
from app.services.analytics.model_planner import AnalyticalModelPlanner
from app.services.analytics.capability_assessor import CortexCapabilityAssessor
from app.artifacts.cortex_capability import CortexCapability
from app.state.platform_state import PlatformFactoryState


def _profile():
    return SourceProfile(
        source_type="multi_file",
        tables=[
            TableProfile(name="fact", row_count=100, columns=[
                ColumnProfile(name="FACT_ID", data_type="NUMBER", nullable=False, null_count=0, distinct_count=100),
                ColumnProfile(name="AMOUNT", data_type="NUMBER", nullable=True, null_count=2),
                ColumnProfile(name="EVENT_DATE", data_type="DATE", nullable=False, null_count=0),
                ColumnProfile(name="DIM_ID", data_type="NUMBER", nullable=False, null_count=0, distinct_count=10),
            ]),
            TableProfile(name="dim", row_count=10, columns=[
                ColumnProfile(name="DIM_ID", data_type="NUMBER", nullable=False, null_count=0, distinct_count=10),
                ColumnProfile(name="NAME", data_type="VARCHAR", nullable=False, null_count=0),
            ]),
        ],
        relationship_candidates=[RelationshipCandidate(
            left_table="fact", left_column="DIM_ID",
            right_table="dim", right_column="DIM_ID",
            confidence=0.98, overlap_rate=1.0, cardinality="many_to_one", validated=True,
        )],
    )


def test_model_planner_selects_star_from_many_to_one_relationship():
    state = PlatformFactoryState(
        project_name="p",
        source_profile=_profile(),
        business_ontology=BusinessOntology(concepts=[{"name":"fact","description":"fact","confidence":0.9}], processes=[{"name":"process","description":"process","involved_entities":["fact"],"confidence":0.9}]),
        entity_blueprint=EntityBlueprint(
            entities=[
                EntityDefinition(name="fact", source_table="fact", entity_type="event", primary_keys=["FACT_ID"], confidence=0.9),
                EntityDefinition(name="dim", source_table="dim", entity_type="reference", primary_keys=["DIM_ID"], confidence=0.9),
            ],
            relationships=[RelationshipDefinition(
                source_entity="fact", target_entity="dim", relationship_type=RelationshipType.MANY_TO_ONE,
                source_key=["DIM_ID"], target_key=["DIM_ID"], confidence=0.98,
            )],
        ),
    )
    plan = AnalyticalModelPlanner().plan(state)
    assert plan.model_type.value == "star"
    assert {t.role.value for t in plan.tables} == {"fact", "dimension"}


def test_capability_assessor_skips_text_ai_without_semantic_text_need():
    state = PlatformFactoryState(project_name="p", source_profile=_profile())
    state.ai_config = {
        "sentiment": True,
        "classification": True,
        "executive_insights": True,
        "cortex_analyst": True,
    }
    assessment = CortexCapabilityAssessor().assess(state)
    assert assessment.is_needed(CortexCapability.AI_COMPLETE)
    assert not assessment.is_needed(CortexCapability.SENTIMENT)


def test_capability_assessor_detects_pandas_object_narrative_text():
    state = PlatformFactoryState(
        project_name="p",
        source_profile=SourceProfile(
            source_type="csv",
            tables=[TableProfile(
                name="records",
                row_count=3,
                columns=[ColumnProfile(
                    name="DESCRIPTION",
                    data_type="object",
                    nullable=False,
                    null_count=0,
                    distinct_count=3,
                    sample_values=[
                        "The payment failed and was not refunded",
                        "This transaction looks suspicious",
                        "I was charged twice for the same order",
                    ],
                )],
            )],
        ),
        ai_config={"sentiment": True, "classification": True, "executive_insights": True, "cortex_analyst": True},
    )
    assessment = CortexCapabilityAssessor().assess(state)
    assert assessment.is_needed(CortexCapability.AI_CLASSIFY)
    assert assessment.is_needed(CortexCapability.SENTIMENT)
