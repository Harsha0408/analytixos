from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

import os
import re

from app.agents.base.base_agent import BaseAgent
from app.artifacts.mart_plan import (
    MartColumn,
    MartObject,
    MartObjectType,
    MartPlan,
    MartRelationship,
)
from app.artifacts.validation_report import ValidationStatus
from app.services.snowflake_identifiers import physical_mart_name
from app.services.analytics.relationship_evidence import attach_relationship_keys, relationship_support
from app.state.platform_state import PlatformFactoryState, WorkflowStage


class MartAgent(BaseAgent):
    """Compile validated analytical intent into a physical curated contract.

    Logical entities are not automatically physical tables. When several
    logical concepts come from the same source relation, they are represented
    as aliases on one physical curated object. Separate physical objects are
    created only when the analytical model spans distinct source relations.
    """

    def __init__(self, schema_name: str | None = None):
        configured_schema = schema_name or os.getenv("SNOWFLAKE_CURATED_SCHEMA", "CURATED")
        configured_schema = str(configured_schema).strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", configured_schema):
            raise ValueError(f"Invalid curated schema identifier: {configured_schema!r}")
        self.schema_name = configured_schema

    @property
    def name(self) -> str:
        return "mart_agent"

    def run(self, state: PlatformFactoryState) -> PlatformFactoryState:
        if state.source_profile is None:
            raise ValueError("MartAgent requires a source profile")
        if state.entity_blueprint is None:
            raise ValueError("MartAgent requires an entity blueprint")
        if state.validation_report is None:
            raise ValueError("MartAgent requires a validation report")
        if state.validation_report.overall_status != ValidationStatus.PASSED:
            raise ValueError("MartAgent requires a passed validation report")

        # Resolve missing join keys from observed profiles before deciding which
        # conceptual relationships are safe to materialize.
        attach_relationship_keys(state.entity_blueprint, state.source_profile)

        if state.analytical_model_plan is not None:
            role_by_entity = {
                item.logical_name.lower(): item
                for item in state.analytical_model_plan.tables
            }
        else:
            # Legacy/unit-test contract: without an analytical model plan,
            # preserve the historical one-object-per-logical-entity behavior.
            role_by_entity = {
                entity.name.lower(): type("LegacyModel", (), {
                    "role": type("LegacyRole", (), {"value": "standalone"})(),
                    "grain": "one row per source record",
                    "logical_name": entity.name,
                })()
                for entity in state.entity_blueprint.entities
            }
        tables = {table.name.lower(): table for table in state.source_profile.tables}

        # Production: group concepts by their actual physical source relation.
        # Legacy tests/artifacts: keep one object per logical entity.
        groups: dict[str, list] = {}
        for entity in state.entity_blueprint.entities:
            group_key = entity.source_table.strip().lower() if state.analytical_model_plan is not None else f"{entity.source_table.strip().lower()}::{entity.name.strip().lower()}"
            groups.setdefault(group_key, []).append(entity)

        entity_to_physical: dict[str, str] = {}
        objects: list[MartObject] = []
        relationships = []

        entity_lookup = {e.name.casefold(): e for e in state.entity_blueprint.entities}
        grounded_relationships = []
        relationship_diagnostics = []
        for relationship in state.entity_blueprint.relationships:
            source_entity = entity_lookup.get(relationship.source_entity.casefold())
            target_entity = entity_lookup.get(relationship.target_entity.casefold())
            if source_entity is None or target_entity is None:
                relationship_diagnostics.append({
                    "relationship": f"{relationship.source_entity}->{relationship.target_entity}",
                    "status": "excluded",
                    "reason": "relationship_endpoint_not_found",
                })
                continue
            support = relationship_support(
                state.source_profile,
                source_entity.source_table,
                target_entity.source_table,
                list(getattr(relationship, "source_key", []) or []),
                list(getattr(relationship, "target_key", []) or []),
            )
            # Same-source concepts remain available to semantic reasoning, but
            # never become physical self-joins. Unsupported cross-source edges
            # are retained as diagnostics instead of aborting independent data.
            if support.get("supported"):
                grounded_relationships.append(relationship)
                relationship_diagnostics.append({
                    "relationship": f"{relationship.source_entity}->{relationship.target_entity}",
                    "status": "grounded",
                    "reason": support.get("reason"),
                    "evidence": support.get("evidence", []),
                })
            else:
                relationship_diagnostics.append({
                    "relationship": f"{relationship.source_entity}->{relationship.target_entity}",
                    "status": "excluded",
                    "reason": support.get("reason"),
                    "evidence": support.get("evidence", []),
                })
        has_cross_source_relationships = bool(grounded_relationships)

        for source_key, entities in groups.items():
            table = tables.get(entities[0].source_table.strip().lower())
            if table is None:
                raise ValueError(f"Source table not found: {entities[0].source_table}")

            model_items = [role_by_entity.get(e.name.lower()) for e in entities]
            model_items = [m for m in model_items if m is not None]
            fact_items = [m for m in model_items if m.role.value == "fact"]
            dimension_items = [m for m in model_items if m.role.value == "dimension"]
            standalone_items = [m for m in model_items if m.role.value == "standalone"]

            # Prefer a fact as the physical representative. Otherwise use the
            # first logical concept. Other concepts become logical aliases.
            representative = (fact_items or standalone_items or dimension_items or model_items)[0]
            representative_entity = next(e for e in entities if e.name.lower() == representative.logical_name.lower())
            role = representative.role.value
            prefix = {"fact": "FACT", "dimension": "DIM", "standalone": "OBJ"}.get(role, "OBJ")

            physical_name = physical_mart_name(
                state.data_scope.project_id if state.data_scope else state.project_name,
                f"{prefix}_{representative_entity.name}",
            )
            aliases = [e.name for e in entities if e.name.lower() != representative_entity.name.lower()]

            # Prefer a source key that is actually unique at the intended
            # physical grain. Otherwise preserve the reasoner's key for
            # semantic compatibility; physical validation can reject it.
            column_by_name = {c.name.lower(): c for c in table.columns}
            row_count = table.row_count
            def key_is_unique(key: str) -> bool:
                c = column_by_name.get(key.lower())
                return bool(c and c.null_count == 0 and c.distinct_count is not None and c.distinct_count == row_count)

            candidate_keys = list(representative_entity.primary_keys)
            unique_keys = [k for k in candidate_keys if key_is_unique(k)]
            primary_keys = unique_keys or candidate_keys

            columns = [
                MartColumn(name=c.name, source_column=c.name, data_type=c.data_type, nullable=c.nullable)
                for c in table.columns
            ]

            physical_strategy = (
                "dynamic_table"
                if os.getenv("AUTO_ANALYTICS_PREFER_DYNAMIC_TABLES", "0") == "1"
                and has_cross_source_relationships
                else "table"
            )

            objects.append(MartObject(
                name=representative_entity.name,
                physical_name=physical_name,
                object_type=MartObjectType.TABLE,
                source_table=representative_entity.source_table,
                columns=columns,
                primary_keys=primary_keys,
                confidence=representative_entity.confidence,
                model_role=role,
                grain=representative.grain,
                physical_strategy=physical_strategy,
                logical_aliases=aliases,
            ))

            for entity in entities:
                entity_to_physical[entity.name.lower()] = representative_entity.name

        # Only physical relationships between distinct curated objects are
        # materialized. Same-source logical relationships are semantic aliases,
        # not SQL joins.
        object_lookup = {o.name.casefold(): o for o in objects}
        for relationship in grounded_relationships:
            source_entity = entity_lookup.get(relationship.source_entity.casefold())
            target_entity = entity_lookup.get(relationship.target_entity.casefold())
            if source_entity is None or target_entity is None:
                raise ValueError("Mart relationship references an unknown entity")

            source_object_name = entity_to_physical[source_entity.name.lower()]
            target_object_name = entity_to_physical[target_entity.name.lower()]
            if source_object_name.lower() == target_object_name.lower():
                continue

            source_table = tables[source_entity.source_table.lower()]
            target_table = tables[target_entity.source_table.lower()]
            source_columns = {c.name.lower() for c in source_table.columns}
            target_columns = {c.name.lower() for c in target_table.columns}
            source_key = list(getattr(relationship, "source_key", []) or [])
            target_key = list(getattr(relationship, "target_key", []) or [])
            if source_key and target_key:
                if len(source_key) != len(target_key) or not all(k.lower() in source_columns for k in source_key) or not all(k.lower() in target_columns for k in target_key):
                    raise ValueError(f"Unable to establish relationship key evidence for {relationship.source_entity} -> {relationship.target_entity}")
            else:
                source_entity_def = source_entity
                for key in source_entity_def.primary_keys:
                    if key.lower() in source_columns and key.lower() in target_columns:
                        source_key = [key]
                        target_key = [key]
                        break
                if not source_key:
                    raise ValueError(f"Unable to establish relationship key evidence for {relationship.source_entity} -> {relationship.target_entity}")

            relationships.append(MartRelationship(
                source_object=source_object_name,
                target_object=target_object_name,
                relationship_type=relationship.relationship_type.value,
                source_key=source_key,
                target_key=target_key,
                confidence=relationship.confidence,
            ))

        state.mart_plan = MartPlan(
            schema_name=self.schema_name,
            objects=objects,
            relationships=relationships,
            relationship_diagnostics=relationship_diagnostics,
        )
        logger.debug("[MART MODEL] logical entities:", len(state.entity_blueprint.entities), "physical objects:", len(objects), "physical relationships:", len(relationships))
        for obj in objects:
            logger.debug(f"[MART OBJECT] {obj.name} -> {obj.physical_name} | aliases={obj.logical_aliases} | grain={obj.grain} | role={obj.model_role}")
        state.current_stage = WorkflowStage.MART_EXECUTION
        return state
