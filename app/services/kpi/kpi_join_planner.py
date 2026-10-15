import os

from app.services.snowflake_identifiers import physical_mart_name
from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
    KPIExecutionPlan,
)
from app.artifacts.kpi_join_plan import (
    KPIJoinExecutionPlan,
    KPIJoinStep,
    KPIJoinType,
    KPIQuerySource,
)


class KPIJoinPlanner:
    MIN_RELATIONSHIP_CONFIDENCE = min(1.0, max(0.0, float(os.getenv("KPI_JOIN_MIN_CONFIDENCE", "0.75"))))

    """
    Builds a deterministic join execution plan for a KPI.

    The planner does not infer business meaning.

    It uses only:
        - the KPI execution plan
        - the MartPlan
        - declared MartPlan relationships

    No joins are invented.

    Logical object matching is case-insensitive, but the
    original physical object names from the MartPlan are
    preserved for SQL generation.
    """

    def plan(
        self,
        execution_plan: KPIExecutionPlan,
        mart_plan,
        database: str,
        schema: str,
        project_id: str | None = None,
    ) -> KPIJoinExecutionPlan:

        required_objects = self._required_objects(
            execution_plan
        )

        required_objects = {
            self._canonical_object_name(name, mart_plan)
            for name in required_objects
        }

        if not required_objects:
            raise ValueError(
                f"KPI '{execution_plan.kpi_name}' "
                "does not reference any objects"
            )

        # ------------------------------------------------------
        # Normalize MartPlan object names ONLY for comparison.
        # ------------------------------------------------------

        available_objects = {
            obj.name.strip().lower()
            for obj in mart_plan.objects
        }

        missing_objects = (
            required_objects - available_objects
        )

        if missing_objects:
            raise ValueError(
                "KPI references objects that do not "
                f"exist in the mart plan: "
                f"{sorted(missing_objects)}"
            )

        # Ratios whose numerator and denominator each belong to one distinct
        # source are calculated as independent aggregates, not on a joined row
        # set. This prevents one-to-many joins from changing denominators or
        # multiplying measures. If a step spans multiple objects, normal join
        # planning continues and ambiguous paths are rejected below.
        if self._is_independent_cross_object_ratio(execution_plan, mart_plan):
            base_table = self._select_base_table(
                execution_plan=execution_plan,
                required_objects=required_objects,
                mart_plan=mart_plan,
                project_id=project_id,
            )
            return KPIJoinExecutionPlan(
                kpi_name=execution_plan.kpi_name,
                source=KPIQuerySource(database=database, schema_name=schema, base_table=base_table, joins=[]),
                fields=self._required_fields(execution_plan),
            )

        # ------------------------------------------------------
        # Resolve the physical base-table name from MartPlan.
        #
        # Example:
        #
        # Logical object names are normalized only for comparison;
        # physical MartPlan names are preserved for SQL generation.
        # ------------------------------------------------------

        base_table = self._select_base_table(
            execution_plan=execution_plan,
            required_objects=required_objects,
            mart_plan=mart_plan,
            project_id=project_id,
        )

        joins = []

        # ------------------------------------------------------
        # IMPORTANT:
        #
        # connected contains NORMALIZED names.
        #
        # base_table contains the ORIGINAL physical name.
        #
        # Therefore:
        #
        # base_table contains the physical object name while connected
        # contains normalized logical names.
        #
        # This prevents case mismatches.
        # ------------------------------------------------------

        base_logical = next((
            obj.name.strip().lower()
            for obj in mart_plan.objects
            if (obj.physical_name or obj.name).strip().lower() == base_table.strip().lower()
        ), base_table.strip().lower())
        connected = {base_logical}

        while connected != required_objects:

            join = self._find_join(
                connected=connected,
                required_objects=required_objects,
                mart_plan=mart_plan,
                project_id=project_id,
            )

            if join is None:

                remaining = (
                    required_objects - connected
                )

                raise ValueError(
                    "Unable to construct join path "
                    f"for KPI '{execution_plan.kpi_name}'. "
                    f"Unconnected objects: "
                    f"{sorted(remaining)}"
                )

            joins.append(join)

            # KPIJoinStep preserves the physical MartPlan
            # object name, so normalize only when tracking
            # connectivity.
            right_logical = next((
                obj.name.strip().lower() for obj in mart_plan.objects
                if (obj.physical_name or obj.name).strip().lower() == join.right_table.strip().lower()
                or obj.name.strip().lower() == join.right_table.strip().lower()
            ), join.right_table.strip().lower())
            connected.add(right_logical)

        fields = self._required_fields(
            execution_plan
        )

        source = KPIQuerySource(
            database=database,
            schema_name=schema,
            base_table=base_table,
            joins=joins,
        )

        return KPIJoinExecutionPlan(
            kpi_name=execution_plan.kpi_name,
            source=source,
            fields=fields,
        )

    @staticmethod
    def _is_independent_cross_object_ratio(execution_plan: KPIExecutionPlan, mart_plan) -> bool:
        if execution_plan.capability not in {KPIExecutionOperation.RATIO, KPIExecutionOperation.CONDITIONAL_RATIO} or len(execution_plan.steps) != 2:
            return False
        alias_to_object: dict[str, str] = {}
        for obj in mart_plan.objects:
            alias_to_object[obj.name.strip().lower()] = obj.name.strip().lower()
            for alias in (getattr(obj, "logical_aliases", None) or []):
                if isinstance(alias, str) and alias.strip():
                    alias_to_object[alias.strip().lower()] = obj.name.strip().lower()
        step_objects = []
        field_pattern = __import__("re").compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")
        for step in execution_plan.steps:
            found = {alias_to_object[field.split(".", 1)[0].strip().lower()] for field in step.fields if "." in field and field.split(".", 1)[0].strip().lower() in alias_to_object}
            if step.condition:
                found.update(alias_to_object[m.group(1).lower()] for m in field_pattern.finditer(step.condition) if m.group(1).lower() in alias_to_object)
            if len(found) != 1:
                return False
            step_objects.append(next(iter(found)))
        return step_objects[0] != step_objects[1]

    @staticmethod
    def _canonical_object_name(logical_name: str, mart_plan) -> str:
        key = logical_name.strip().lower()
        for obj in mart_plan.objects:
            if key == obj.name.strip().lower():
                return obj.name.strip().lower()
            aliases = {a.strip().lower() for a in (getattr(obj, "logical_aliases", None) or []) if isinstance(a, str) and a.strip()}
            if key in aliases:
                return obj.name.strip().lower()
        return key

    # ==========================================================
    # REQUIRED OBJECTS
    # ==========================================================

    @staticmethod
    def _required_objects(
        execution_plan: KPIExecutionPlan,
    ) -> set[str]:

        objects = set()

        for step in execution_plan.steps:

            for field in step.fields:

                parts = field.split(".")

                if len(parts) != 2:
                    raise ValueError(
                        "KPI fields must use "
                        "'object.column' format: "
                        f"{field}"
                    )

                objects.add(
                    parts[0]
                    .strip()
                    .lower()
                )

        return objects

    # ==========================================================
    # REQUIRED FIELDS
    # ==========================================================

    @staticmethod
    def _required_fields(
        execution_plan: KPIExecutionPlan,
    ) -> list[str]:

        fields = []

        for step in execution_plan.steps:

            for field in step.fields:

                if field not in fields:
                    fields.append(field)

        return fields

    # ==========================================================
    # BASE TABLE
    # ==========================================================

    @staticmethod
    def _select_base_table(
        execution_plan: KPIExecutionPlan,
        required_objects: set[str],
        mart_plan,
        project_id: str | None = None,
    ) -> str:

        """
        Select the first object referenced by the KPI
        as the deterministic base table.

        Object matching is case-insensitive, but the
        original physical object name from the MartPlan
        is preserved.

        Example:

            KPI field:
                entity.key_column

            normalized lookup:
                entity

            returned physical name:
                Entity
        """

        for step in execution_plan.steps:

            for field in step.fields:

                object_name = (
                    field.split(".")[0]
                    .strip()
                    .lower()
                )

                # --------------------------------------------------
                # Only process objects actually required by the KPI.
                # --------------------------------------------------

                if object_name not in required_objects:
                    continue

                # --------------------------------------------------
                # Resolve normalized name to the physical
                # MartPlan object name.
                # --------------------------------------------------

                for obj in mart_plan.objects:
                    logical_names = {obj.name.strip().lower()}
                    logical_names.update(
                        a.strip().lower()
                        for a in (getattr(obj, "logical_aliases", None) or [])
                        if isinstance(a, str) and a.strip()
                    )
                    if object_name in logical_names:
                        return obj.physical_name or (physical_mart_name(project_id, obj.name) if project_id else obj.name)

        raise ValueError(
            "Unable to determine KPI base table"
        )

    # ==========================================================
    # JOIN RESOLUTION
    # ==========================================================

    @staticmethod
    def _find_join(
        connected: set[str],
        required_objects: set[str],
        mart_plan,
        project_id: str | None = None,
    ):
        """Choose a declared join only when the path is unambiguous.

        Multiple relationships between the same pair of entities are not
        interchangeable. The planner refuses to choose the first one merely
        because of declaration order. Distinct edges needed to build a tree are
        ordered by confidence, while competing keys for the same pair fail closed.
        """
        import re
        object_by_alias = {}
        for obj in mart_plan.objects:
            object_by_alias[obj.name.strip().lower()] = obj
            for alias in (getattr(obj, "logical_aliases", None) or []):
                if isinstance(alias, str) and alias.strip():
                    object_by_alias[alias.strip().lower()] = obj

        candidates = []
        for relationship in mart_plan.relationships:
            relationship_type = str(getattr(relationship, "relationship_type", "")).lower()
            confidence = float(getattr(relationship, "confidence", 0.0) or 0.0)
            # A declared relationship is not automatically a safe join. Require
            # confidence and a non-many-to-many cardinality signal; uncertain
            # candidates stay available for human/model review but cannot become
            # execution paths by default.
            if confidence < KPIJoinPlanner.MIN_RELATIONSHIP_CONFIDENCE:
                continue
            if "many_to_many" in relationship_type or "many-to-many" in relationship_type:
                continue
            source_normalized = relationship.source_object.strip().lower()
            target_normalized = relationship.target_object.strip().lower()
            source_obj = object_by_alias.get(source_normalized)
            target_obj = object_by_alias.get(target_normalized)
            if source_obj is None or target_obj is None:
                continue
            source_logical = source_obj.name.strip().lower()
            target_logical = target_obj.name.strip().lower()
            source_physical = source_obj.physical_name or (physical_mart_name(project_id, source_obj.name) if project_id else source_obj.name)
            target_physical = target_obj.physical_name or (physical_mart_name(project_id, target_obj.name) if project_id else target_obj.name)

            if source_logical in connected and target_logical in required_objects and target_logical not in connected:
                candidates.append((source_logical, target_logical, relationship, source_physical, target_physical, relationship.source_key[0], relationship.target_key[0]))
            elif target_logical in connected and source_logical in required_objects and source_logical not in connected:
                candidates.append((target_logical, source_logical, relationship, target_physical, source_physical, relationship.target_key[0], relationship.source_key[0]))

        if not candidates:
            return None

        pair_counts = {}
        for left_logical, right_logical, rel, *_ in candidates:
            pair_counts.setdefault((left_logical, right_logical), []).append(rel)
        ambiguous = [(pair, rels) for pair, rels in pair_counts.items() if len(rels) > 1]
        if ambiguous:
            (left_logical, right_logical), rels = ambiguous[0]
            paths = [f"{r.source_object}.{','.join(r.source_key)} -> {r.target_object}.{','.join(r.target_key)} (confidence={r.confidence:.2f})" for r in rels]
            raise ValueError(
                "Ambiguous join path between " + left_logical + " and " + right_logical +
                ". Multiple declared keys could multiply or filter measures; choose a validated relationship explicitly. Candidates: " + "; ".join(paths)
            )

        # Prefer the strongest declared edge when the required graph has several
        # distinct next hops. Stable names make ties deterministic.
        candidates.sort(key=lambda c: (-float(c[2].confidence), c[0], c[1], c[5], c[6]))
        left_logical, right_logical, relationship, left_physical, right_physical, left_column, right_column = candidates[0]
        relationship_type = str(getattr(relationship, "relationship_type", "")).lower()
        join_type = KPIJoinType.LEFT if "one_to_many" in relationship_type and left_logical == relationship.source_object.strip().lower() else KPIJoinType.INNER
        return KPIJoinStep(
            join_type=join_type,
            left_table=left_physical,
            left_column=left_column,
            right_table=right_physical,
            right_column=right_column,
        )

