from collections import defaultdict

from app.services.analytics.relationship_evidence import attach_relationship_keys, relationship_support
from app.artifacts.analytical_model import (
    AnalyticalModelPlan,
    AnalyticalModelType,
    ModelRole,
    ModelTable,
)


class AnalyticalModelPlanner:
    """Select a logical analytical model without confusing concepts with tables.

    A business reasoner may identify several logical concepts inside one source
    relation. That does not create physical tables by itself. Physical
    materialization is decided later from source-table evidence.
    """

    @staticmethod
    def _verified_grain(state, entity) -> tuple[str, bool]:
        """Infer table grain only from a complete, observed unique key.

        DataPreparationAgent records keys discovered against actual row values
        in dataset_outcomes. For callers without that evidence, only a single
        primary-key column with complete/unique profile statistics is accepted;
        composite keys are not assumed unique from individual-column statistics.
        """
        table = next(
            (item for item in (state.source_profile.tables or [])
             if item.name.strip().casefold() == entity.source_table.strip().casefold()),
            None,
        )
        outcomes = getattr(state, "dataset_outcomes", {}) or {}
        outcome = next(
            (value for key, value in outcomes.items()
             if str(key).strip().casefold() == entity.source_table.strip().casefold()),
            {},
        )
        observed_keys = outcome.get("inferred_key", []) if isinstance(outcome, dict) else []
        if isinstance(observed_keys, str):
            observed_keys = [observed_keys]
        observed_keys = [str(key).strip() for key in (observed_keys or []) if str(key).strip()]

        column_map = {
            column.name.strip().casefold(): column
            for column in (getattr(table, "columns", []) or [])
        }
        row_count = int(getattr(table, "row_count", 0) or 0) if table is not None else 0
        if observed_keys and all(key.casefold() in column_map for key in observed_keys):
            # The recorded deterministic key inference examines row-level
            # uniqueness for composite keys as well as component completeness.
            if all(int(getattr(column_map[key.casefold()], "null_count", 0) or 0) == 0 for key in observed_keys):
                return f"one row per ({', '.join(observed_keys)}) (observed complete and unique key)", True

        declared_keys = [str(key).strip() for key in (getattr(entity, "primary_keys", []) or []) if str(key).strip()]
        if len(declared_keys) == 1 and declared_keys[0].casefold() in column_map and row_count > 0:
            column = column_map[declared_keys[0].casefold()]
            if int(getattr(column, "null_count", 0) or 0) == 0 and getattr(column, "distinct_count", None) == row_count:
                return f"one row per {declared_keys[0]} (profile shows complete and unique key)", True

        return "source-row grain (no complete unique key verified)", False

    def plan(self, state) -> AnalyticalModelPlan:
        if state.entity_blueprint is None:
            raise ValueError("AnalyticalModelPlanner requires entity_blueprint")
        if state.source_profile is None:
            raise ValueError("AnalyticalModelPlanner requires source_profile")

        entities = state.entity_blueprint.entities
        attach_relationship_keys(state.entity_blueprint, state.source_profile)
        entity_by_name = {e.name.strip().casefold(): e for e in entities}
        candidate_relationships = list(state.entity_blueprint.relationships or [])
        relationships = []
        for relationship in candidate_relationships:
            source = entity_by_name.get(relationship.source_entity.strip().casefold())
            target = entity_by_name.get(relationship.target_entity.strip().casefold())
            if source is None or target is None:
                continue
            support = relationship_support(
                state.source_profile, source.source_table, target.source_table,
                list(getattr(relationship, "source_key", []) or []),
                list(getattr(relationship, "target_key", []) or []),
            )
            if support.get("supported"):
                relationships.append(relationship)
        unique_sources = {e.source_table.strip().casefold() for e in entities}

        incoming = defaultdict(int)
        outgoing = defaultdict(int)
        role_votes = defaultdict(list)
        for rel in relationships:
            source = rel.source_entity.casefold()
            target = rel.target_entity.casefold()
            rtype = rel.relationship_type.value if hasattr(rel.relationship_type, "value") else str(rel.relationship_type)
            if rtype == "many_to_one":
                role_votes[source].append(ModelRole.FACT)
                role_votes[target].append(ModelRole.DIMENSION)
                outgoing[source] += 1
                incoming[target] += 1
            elif rtype == "one_to_many":
                role_votes[source].append(ModelRole.DIMENSION)
                role_votes[target].append(ModelRole.FACT)
                outgoing[target] += 1
                incoming[source] += 1
            else:
                outgoing[source] += 1
                incoming[target] += 1

        bridge_candidates = []
        for rel in relationships:
            rtype = rel.relationship_type.value if hasattr(rel.relationship_type, "value") else str(rel.relationship_type)
            if rtype == "many_to_many":
                bridge_candidates.append({
                    "source_entity": rel.source_entity,
                    "target_entity": rel.target_entity,
                    "source_key": list(getattr(rel, "source_key", []) or []),
                    "target_key": list(getattr(rel, "target_key", []) or []),
                    "confidence": rel.confidence,
                    "recommendation": "Model a bridge/intersection structure only when the observed relationship requires it; do not duplicate the source data."
                })

        tables = []
        for entity in entities:
            key = entity.name.lower()
            votes = role_votes.get(key, [])
            if ModelRole.FACT in votes:
                role = ModelRole.FACT
            elif ModelRole.DIMENSION in votes:
                role = ModelRole.DIMENSION
            else:
                role = ModelRole.STANDALONE
            grain, grain_verified = self._verified_grain(state, entity)
            if role == ModelRole.FACT and grain_verified:
                grain = f"fact grain: {grain}"
            elif role == ModelRole.DIMENSION and grain_verified:
                grain = f"dimension grain: {grain}"
            tables.append(ModelTable(
                logical_name=entity.name,
                source_table=entity.source_table,
                role=role,
                grain=grain,
                confidence=min(0.99, entity.confidence if grain_verified else entity.confidence * 0.9),
            ))

        # One physical source relation is not a physical snowflake/star.
        # Logical concepts are retained and later represented as aliases of
        # the same curated object unless there is evidence for separate
        # physical relations.
        if len(unique_sources) == 1:
            model_type = AnalyticalModelType.SEPARATE
            rationale = (
                "All inferred logical concepts originate from one physical source relation; "
                "retain the concepts for semantic/KPI reasoning but avoid fabricating physical joins or tables."
            )
        elif not relationships:
            model_type = AnalyticalModelType.SEPARATE
            rationale = "Multiple source relations exist but no validated cross-source relationships were established."
        else:
            has_chain = any(incoming[e.name.casefold()] and outgoing[e.name.casefold()] for e in entities)
            model_type = AnalyticalModelType.SNOWFLAKE if has_chain else AnalyticalModelType.STAR
            rationale = (
                "Validated relationships form a normalized hierarchy across physical source relations; many-to-many relationships are retained as bridge candidates for controlled modeling."
                if model_type == AnalyticalModelType.SNOWFLAKE
                else "Validated cross-source relationships form a fact-to-dimension pattern."
            )

        confidence = min(0.99, sum(t.confidence for t in tables) / max(len(tables), 1))
        return AnalyticalModelPlan(
            model_type=model_type,
            tables=tables,
            rationale=rationale,
            confidence=confidence,
            relationship_count=len(relationships),
            bridge_candidates=bridge_candidates,
        )
