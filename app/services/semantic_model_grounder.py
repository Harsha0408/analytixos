from __future__ import annotations

import logging

from app.artifacts.semantic_model import SemanticMetric
from app.artifacts.kpi_catalog import KPIStatus
from app.services.semantic_validator import _resolve_table_reference

logger = logging.getLogger(__name__)


class SemanticModelGrounder:
    """Ground semantic metrics and relationships in approved artifacts.

    Metric definitions come from the approved KPI catalog. Relationships are
    retained only when the physical MartPlan declares a corresponding edge.
    This prevents a model from turning conceptual entities from one wide source
    table into speculative SQL joins.
    """

    @staticmethod
    def _quote_identifier(value: str) -> str:
        return '"' + str(value).replace('"', '""') + '"'

    @classmethod
    def _ground_relationships(cls, semantic_model, mart_plan) -> dict:
        proposed = list(semantic_model.relationships or [])
        if mart_plan is None:
            semantic_model.relationships = []
            return {
                "proposed_relationships": len(proposed),
                "grounded_relationships": 0,
                "discarded_relationships": [
                    {"relationship": relationship.join_expression,
                     "reason": "no physical MartPlan is available to validate an executable join"}
                    for relationship in proposed
                ],
                "source": "fail_closed_without_physical_mart_plan",
            }

        objects = list(mart_plan.objects or [])
        entities_by_name = {}
        duplicate_names = set()
        for entity in semantic_model.entities or []:
            key = str(entity.name).strip().casefold()
            if key in entities_by_name:
                duplicate_names.add(key)
            else:
                entities_by_name[key] = entity
        for key in duplicate_names:
            entities_by_name.pop(key, None)

        def obj_for_entity(entity):
            if entity is None:
                return None
            return _resolve_table_reference(str(entity.table), objects) or _resolve_table_reference(str(entity.name), objects)

        grounded = []
        discarded = []
        for relationship in proposed:
            left_key = str(relationship.left_entity).strip().casefold()
            right_key = str(relationship.right_entity).strip().casefold()
            left_entity = entities_by_name.get(left_key)
            right_entity = entities_by_name.get(right_key)
            if left_entity is None or right_entity is None:
                discarded.append({
                    "relationship": relationship.join_expression,
                    "reason": "semantic endpoint is missing or ambiguous",
                })
                continue

            left_obj = obj_for_entity(left_entity)
            right_obj = obj_for_entity(right_entity)
            if left_obj is None or right_obj is None:
                discarded.append({
                    "relationship": relationship.join_expression,
                    "reason": "endpoint cannot be mapped to a declared mart object",
                })
                continue

            matched_edges = []
            for edge in (mart_plan.relationships or []):
                edge_source = _resolve_table_reference(str(edge.source_object), objects)
                edge_target = _resolve_table_reference(str(edge.target_object), objects)
                if edge_source is None or edge_target is None:
                    continue
                if edge_source is left_obj and edge_target is right_obj:
                    matched_edges.append((edge, False, edge_source, edge_target))
                elif edge_source is right_obj and edge_target is left_obj:
                    matched_edges.append((edge, True, edge_source, edge_target))

            # No physical edge means no SQL join. This is the normal case when
            # several conceptual entities share one physical source/mart object.
            if not matched_edges:
                discarded.append({
                    "relationship": relationship.join_expression,
                    "reason": "not backed by a declared physical mart relationship",
                })
                continue
            if len(matched_edges) != 1:
                discarded.append({
                    "relationship": relationship.join_expression,
                    "reason": "multiple physical relationships match the same endpoint pair",
                })
                continue

            edge, reverse, edge_source, edge_target = matched_edges[0]
            source_keys = list(edge.source_key or [])
            target_keys = list(edge.target_key or [])
            if not source_keys or len(source_keys) != len(target_keys):
                discarded.append({
                    "relationship": relationship.join_expression,
                    "reason": "physical relationship key contract is empty or mismatched",
                })
                continue

            if reverse:
                left_keys, right_keys = target_keys, source_keys
            else:
                left_keys, right_keys = source_keys, target_keys

            left_columns = {str(c.name).casefold() for c in left_obj.columns}
            right_columns = {str(c.name).casefold() for c in right_obj.columns}
            if any(str(key).casefold() not in left_columns for key in left_keys) or any(
                str(key).casefold() not in right_columns for key in right_keys
            ):
                discarded.append({
                    "relationship": relationship.join_expression,
                    "reason": "physical relationship key is absent from the declared mart object",
                })
                continue

            left_name = cls._quote_identifier(left_obj.name)
            right_name = cls._quote_identifier(right_obj.name)
            canonical_join = " AND ".join(
                f"{left_name}.{cls._quote_identifier(left_key)} = "
                f"{right_name}.{cls._quote_identifier(right_key)}"
                for left_key, right_key in zip(left_keys, right_keys)
            )
            grounded.append(relationship.model_copy(update={"join_expression": canonical_join}))

        semantic_model.relationships = grounded
        report = {
            "proposed_relationships": len(proposed),
            "grounded_relationships": len(grounded),
            "discarded_relationships": discarded,
            "source": "declared_mart_plan_relationships",
        }
        logger.info(
            "semantic_relationships_grounded proposed=%d grounded=%d discarded=%d physical_edges=%d",
            len(proposed), len(grounded), len(discarded), len(mart_plan.relationships or []),
        )
        return report

    @classmethod
    def apply(cls, semantic_model, kpi_catalog, mart_plan=None, validation_report=None) -> dict:
        if semantic_model is None:
            raise ValueError("Semantic metric grounding requires a semantic model")
        if kpi_catalog is None:
            raise ValueError("Semantic metric grounding requires the approved KPI catalog")

        validated_names = {str(name).strip().casefold() for name in (getattr(validation_report, "approved_kpis", []) or [])}
        if validation_report is not None:
            approved = [
                kpi for kpi in kpi_catalog.kpis
                if kpi.computable and str(kpi.name).strip().casefold() in validated_names
                and str(getattr(getattr(kpi, "status", None), "value", getattr(kpi, "status", ""))).casefold() != "rejected"
            ]
            metric_source = "deterministic_validator_approved_draft_catalog"
        else:
            approved = [
                kpi for kpi in kpi_catalog.kpis
                if kpi.computable and kpi.status == KPIStatus.APPROVED
            ]
            metric_source = "approved_kpi_catalog"
        if not approved:
            raise ValueError("Semantic metric grounding requires at least one approved KPI (validated and computable)")

        proposed_count = len(semantic_model.metrics)
        semantic_model.metrics = [
            SemanticMetric(
                name=kpi.name,
                description=kpi.description,
                expression=kpi.formula,
            )
            for kpi in approved
        ]
        report = {
            "proposed_metrics": proposed_count,
            "grounded_metrics": len(semantic_model.metrics),
            "source": metric_source,
            "metric_names": [metric.name for metric in semantic_model.metrics],
        }
        logger.info(
            "semantic_metrics_grounded source=%s proposed=%d grounded=%d",
            metric_source, proposed_count, len(semantic_model.metrics),
        )
        relationship_report = cls._ground_relationships(semantic_model, mart_plan)
        relationship_report["mart_plan_relationship_diagnostics"] = list(
            getattr(mart_plan, "relationship_diagnostics", []) or []
        ) if mart_plan is not None else []
        report["relationship_grounding"] = relationship_report
        return report
