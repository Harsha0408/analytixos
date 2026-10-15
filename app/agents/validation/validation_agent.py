from app.agents.base.base_agent import BaseAgent
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway
from app.services.analytics.relationship_evidence import attach_relationship_keys, relationship_support
from app.services.analytics.data_preparation import DataPreparationService
from app.artifacts.validation_report import (
    ValidationCheck,
    ValidationReport,
    ValidationSeverity,
    ValidationStatus,
)
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStage,
)


class ValidationAgent(BaseAgent):
    """
    Deterministically validates Cortex-generated artifacts
    against source evidence available in Snowflake.

    Cortex performs inference.

    This agent independently checks whether the inferred model
    is actually supported by the source data.
    """

    def __init__(
        self,
        connection=None,
        database: str | None = None,
        schema: str | None = None,
    ):
        self.connection = connection
        self.database = database
        self.schema = schema
        self.gateway = SnowflakeExecutionGateway(connection) if connection is not None else None

    @property
    def name(self) -> str:
        return "validation_agent"

    def run(
        self,
        state: PlatformFactoryState,
    ) -> PlatformFactoryState:

        if state.source_profile is None:
            raise ValueError(
                "ValidationAgent requires a source profile"
            )

        if state.entity_blueprint is None:
            raise ValueError(
                "ValidationAgent requires an entity blueprint"
            )

        # Resolve missing physical relationship mappings before deterministic validation.
        attach_relationship_keys(state.entity_blueprint, state.source_profile)

        checks = []

        checks.append(
            self._check_entities_map_to_source_tables(
                state
            )
        )

        checks.append(
            self._check_primary_keys_exist(
                state
            )
        )

        checks.append(
            self._check_relationship_entities_exist(
                state
            )
        )

        checks.append(
            self._check_relationship_source_evidence(
                state
            )
        )

        checks.append(
            self._check_relationship_value_evidence(
                state
            )
        )

        checks.append(
            self._check_duplicate_entities(
                state
            )
        )

        checks.append(
            self._check_duplicate_relationships(
                state
            )
        )

        failed_checks = sum(
            1
            for check in checks
            if check.status == ValidationStatus.FAILED
        )

        overall_status = (
            ValidationStatus.PASSED
            if failed_checks == 0
            else ValidationStatus.FAILED
        )

        state.validation_report = ValidationReport(
            overall_status=overall_status,
            checks=checks,
            failed_checks=failed_checks,
        )

        if overall_status == ValidationStatus.PASSED:
            state.current_stage = WorkflowStage.MART
        else:
            state.current_stage = WorkflowStage.REPAIR

        return state

    def _check_entities_map_to_source_tables(
        self,
        state: PlatformFactoryState,
    ) -> ValidationCheck:

        source_tables = {
            table.name.lower()
            for table in state.source_profile.tables
        }

        invalid_entities = [
            entity.name
            for entity in state.entity_blueprint.entities
            if entity.source_table.lower()
            not in source_tables
        ]

        if invalid_entities:
            return ValidationCheck(
                check_name="entity_source_table_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Entities reference source tables that do "
                    f"not exist: {invalid_entities}"
                ),
                severity=ValidationSeverity.ERROR,
            )

        return ValidationCheck(
            check_name="entity_source_table_validation",
            status=ValidationStatus.PASSED,
            message=(
                "All entities map to existing source tables."
            ),
            severity=ValidationSeverity.INFO,
        )

    def _check_primary_keys_exist(
        self,
        state: PlatformFactoryState,
    ) -> ValidationCheck:

        tables = {
            table.name.lower(): {
                column.name.lower()
                for column in table.columns
            }
            for table in state.source_profile.tables
        }

        invalid_keys = []

        for entity in state.entity_blueprint.entities:
            table_columns = tables.get(
                entity.source_table.lower(),
                set(),
            )

            for primary_key in entity.primary_keys:
                if primary_key.lower() not in table_columns:
                    invalid_keys.append(
                        f"{entity.name}.{primary_key}"
                    )

        if invalid_keys:
            return ValidationCheck(
                check_name="primary_key_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Primary-key columns were not found in "
                    f"their source tables: {invalid_keys}"
                ),
                severity=ValidationSeverity.ERROR,
            )

        return ValidationCheck(
            check_name="primary_key_validation",
            status=ValidationStatus.PASSED,
            message=(
                "All proposed primary-key columns exist in "
                "their source tables."
            ),
            severity=ValidationSeverity.INFO,
        )

    def _check_relationship_entities_exist(
        self,
        state: PlatformFactoryState,
    ) -> ValidationCheck:

        entity_names = {
            entity.name.lower()
            for entity in state.entity_blueprint.entities
        }

        invalid_relationships = []

        for relationship in state.entity_blueprint.relationships:
            if (
                relationship.source_entity.lower()
                not in entity_names
                or relationship.target_entity.lower()
                not in entity_names
            ):
                invalid_relationships.append(
                    (
                        relationship.source_entity,
                        relationship.target_entity,
                    )
                )

        if invalid_relationships:
            return ValidationCheck(
                check_name="relationship_entity_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Relationships reference entities that "
                    "do not exist in the blueprint: "
                    f"{invalid_relationships}"
                ),
                severity=ValidationSeverity.ERROR,
            )

        return ValidationCheck(
            check_name="relationship_entity_validation",
            status=ValidationStatus.PASSED,
            message=(
                "All relationships reference existing entities."
            ),
            severity=ValidationSeverity.INFO,
        )

    def _check_relationship_source_evidence(
        self,
        state: PlatformFactoryState,
    ) -> ValidationCheck:
        """Separate conceptual relationship hypotheses from joinable source edges.

        Unsupported optional edges are retained as diagnostics and excluded from
        MartPlan materialization. Unknown entities and malformed blueprint
        endpoints remain fatal in the separate endpoint validation check.
        """
        entities = {entity.name.casefold(): entity for entity in state.entity_blueprint.entities}
        excluded = []
        grounded = []
        for relationship in state.entity_blueprint.relationships:
            source = entities.get(relationship.source_entity.casefold())
            target = entities.get(relationship.target_entity.casefold())
            if source is None or target is None:
                continue
            evidence = relationship_support(
                state.source_profile,
                source.source_table,
                target.source_table,
                list(getattr(relationship, "source_key", []) or []),
                list(getattr(relationship, "target_key", []) or []),
            )
            if evidence.get("supported"):
                grounded.append(f"{relationship.source_entity}->{relationship.target_entity}")
            else:
                excluded.append({
                    "relationship": f"{relationship.source_entity}->{relationship.target_entity}",
                    "reason": evidence.get("reason"),
                })

        if excluded:
            return ValidationCheck(
                check_name="relationship_source_evidence_validation",
                status=ValidationStatus.PASSED,
                message=(
                    f"Grounded {len(grounded)} executable relationship(s); excluded {len(excluded)} unsupported "
                    f"or same-source conceptual relationship(s) from physical joins. Diagnostics: {excluded}"
                ),
                severity=ValidationSeverity.WARNING,
            )
        return ValidationCheck(
            check_name="relationship_source_evidence_validation",
            status=ValidationStatus.PASSED,
            message=f"All {len(grounded)} proposed executable relationships have validated source-value evidence.",
            severity=ValidationSeverity.INFO,
        )

    def _check_relationship_value_evidence(
        self,
        state: PlatformFactoryState,
    ) -> ValidationCheck:
        """Check inferred relationship values against physical CLEANED tables.

        ``SourceProfile`` and ``EntityBlueprint`` use logical source-table names.
        The actual Snowflake table names are project-scoped and are recorded in
        ``state.cleaned_table_map``. This check must use those physical names for
        SQL, the exact table allowlist, and the column catalog.
        """
        if self.connection is None:
            return ValidationCheck(
                check_name="relationship_value_validation",
                status=ValidationStatus.PASSED,
                message=(
                    "Relationship value validation was skipped "
                    "because no Snowflake connection was provided."
                ),
                severity=ValidationSeverity.INFO,
            )

        if not self.database or not self.schema:
            return ValidationCheck(
                check_name="relationship_value_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Relationship value validation requires "
                    "a Snowflake database and schema."
                ),
                severity=ValidationSeverity.ERROR,
            )

        entities = {
            entity.name.lower(): entity
            for entity in state.entity_blueprint.entities
        }
        profiles = {
            table.name.lower(): table
            for table in state.source_profile.tables
        }
        cleaned_table_map = {
            str(logical_name).strip().lower(): str(physical_name).strip()
            for logical_name, physical_name in (state.cleaned_table_map or {}).items()
            if str(logical_name).strip() and str(physical_name).strip()
        }

        unsupported = []
        unresolved_mappings = []
        checked_relationships = 0

        for relationship in state.entity_blueprint.relationships:
            source = entities.get(relationship.source_entity.lower())
            target = entities.get(relationship.target_entity.lower())
            if source is None or target is None:
                continue

            source_profile = profiles.get(source.source_table.lower())
            target_profile = profiles.get(target.source_table.lower())
            if source_profile is None or target_profile is None:
                continue

            # Resolve logical input names to the physical table names created by
            # SnowflakeCleanedWriter. Never query a bare logical name in CLEANED.
            source_physical = cleaned_table_map.get(source.source_table.lower())
            target_physical = cleaned_table_map.get(target.source_table.lower())
            if not source_physical or not target_physical:
                missing = []
                if not source_physical:
                    missing.append(source.source_table)
                if not target_physical:
                    missing.append(target.source_table)
                raise ValueError(
                    "Relationship validation cannot resolve logical tables to physical CLEANED tables: "
                    f"relationship={relationship.source_entity!r}->{relationship.target_entity!r}; "
                    f"missing={missing}; available_logical_tables={sorted(cleaned_table_map)}"
                )

            source_keys = list(getattr(relationship, "source_key", []) or [])
            target_keys = list(getattr(relationship, "target_key", []) or [])
            # This is a *validation probe*, not permission to create a join.
            # Allow proposed keys to be checked against the approved physical
            # tables so observed overlap/cardinality can establish or refute
            # the relationship. The resulting edge still must satisfy the
            # validated evidence gate before it enters a physical MartPlan.
            if not source_keys or len(source_keys) != len(target_keys):
                source_keys, target_keys = [], []
            else:
                # Resolve model-produced key spellings to the exact column names
                # in the post-cleaning profile. This is schema-driven: the
                # cleaner intentionally canonicalizes columns, while an LLM may
                # return an uppercase or original-header spelling.
                resolved_source = [
                    self._resolve_profile_column(source_profile, key)
                    for key in source_keys
                ]
                resolved_target = [
                    self._resolve_profile_column(target_profile, key)
                    for key in target_keys
                ]
                if all(resolved_source) and all(resolved_target):
                    source_keys, target_keys = resolved_source, resolved_target
                else:
                    # If the declared keys do not exist after cleaning, use an
                    # observed cross-table relationship candidate only when it
                    # explicitly connects these two source tables and both
                    # candidate columns resolve to their real prepared columns.
                    candidate_keys = self._candidate_profile_keys(
                        state,
                        source,
                        target,
                        source_profile,
                        target_profile,
                    )
                    if candidate_keys is not None:
                        source_keys, target_keys = candidate_keys
                    else:
                        unresolved_mappings.append({
                            "relationship": f"{relationship.source_entity}->{relationship.target_entity}",
                            "source_table": source.source_table,
                            "target_table": target.source_table,
                            "declared_source_keys": list(getattr(relationship, "source_key", []) or []),
                            "declared_target_keys": list(getattr(relationship, "target_key", []) or []),
                            "source_columns": [column.name for column in source_profile.columns],
                            "target_columns": [column.name for column in target_profile.columns],
                        })
                        continue

            raw_relationship_type = getattr(relationship, "relationship_type", "")
            relationship_type = str(
                getattr(raw_relationship_type, "value", raw_relationship_type)
            ).lower().replace("-", "_").replace(" ", "_")
            if relationship_type in {"many_to_one", "many-to-one"}:
                parent_logical, child_logical = target.source_table, source.source_table
                parent_keys, child_keys = target_keys, source_keys
            elif relationship_type in {"one_to_many", "one-to-many"}:
                parent_logical, child_logical = source.source_table, target.source_table
                parent_keys, child_keys = source_keys, target_keys
            else:
                parent_logical, child_logical = target.source_table, source.source_table
                parent_keys, child_keys = target_keys, source_keys

            parent_physical = cleaned_table_map.get(parent_logical.lower())
            child_physical = cleaned_table_map.get(child_logical.lower())
            if not parent_physical or not child_physical:
                missing = []
                if not parent_physical:
                    missing.append(parent_logical)
                if not child_physical:
                    missing.append(child_logical)
                raise ValueError(
                    "Relationship validation cannot resolve physical table names after applying relationship direction: "
                    f"relationship={relationship.source_entity!r}->{relationship.target_entity!r}; "
                    f"missing={missing}; available_logical_tables={sorted(cleaned_table_map)}"
                )

            database_name = self._quote_identifier(self.database)
            schema_name = self._quote_identifier(self.schema)
            parent_table = self._quote_identifier(parent_physical)
            child_table = self._quote_identifier(child_physical)
            child_fqn = f"{self.database}.{self.schema}.{child_physical}"
            parent_fqn = f"{self.database}.{self.schema}.{parent_physical}"

            join_conditions = []
            non_null_conditions = []
            for child_key, parent_key in zip(child_keys, parent_keys):
                join_conditions.append(
                    f"child.{self._quote_identifier(child_key)} = parent.{self._quote_identifier(parent_key)}"
                )
                non_null_conditions.append(
                    f"child.{self._quote_identifier(child_key)} IS NOT NULL"
                )

            query = f"""
                SELECT COUNT(*)
                FROM {database_name}.{schema_name}.{child_table} child
                LEFT JOIN {database_name}.{schema_name}.{parent_table} parent
                    ON {' AND '.join(join_conditions)}
                WHERE {' AND '.join(non_null_conditions)}
                  AND parent.{self._quote_identifier(parent_keys[0])} IS NULL
            """
            if self.gateway is None:
                return ValidationCheck(
                    check_name="relationship_value_validation",
                    status=ValidationStatus.FAILED,
                    message="Validation requires a Snowflake gateway for relationship-value checks.",
                    severity=ValidationSeverity.ERROR,
                )

            # Multiple logical entities can legitimately map to the same physical
            # cleaned table (for example, Product and Product Recommendation inferred
            # from one spreadsheet). A dict literal keyed by FQN would silently let
            # the second alias overwrite the first alias's column set. Merge catalog
            # evidence per physical table so SQLGuard validates the union of columns
            # used by both sides of a self-join. This is still a strict allowlist: it
            # contains only the keys resolved from the prepared source profile.
            relationship_table_columns: dict[str, set[str]] = {}
            relationship_table_columns.setdefault(child_fqn, set()).update(child_keys)
            relationship_table_columns.setdefault(parent_fqn, set()).update(parent_keys)

            try:
                result = self.gateway.execute(
                    query,
                    allowed_tables={child_fqn, parent_fqn},
                    table_columns=relationship_table_columns,
                    database=self.database,
                    schema=self.schema,
                    allowed_statement_types={"SELECT"},
                )
            except Exception as exc:
                # SQL permissions, catalog mismatches, and connection failures are
                # infrastructure errors, not model-quality findings. Let the stage
                # fail with its real cause rather than routing it through model repair.
                raise RuntimeError(
                    "Relationship-value SQL failed for "
                    f"{relationship.source_entity!r}->{relationship.target_entity!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            checked_relationships += 1
            orphan_count = int(result.rows[0][0] or 0) if result.rows else 0
            if orphan_count > 0:
                unsupported.append((
                    relationship.source_entity,
                    relationship.target_entity,
                    orphan_count,
                ))

        if unresolved_mappings:
            return ValidationCheck(
                check_name="relationship_value_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Relationship key mappings could not be resolved against the prepared schema "
                    "or observed relationship evidence: "
                    f"{unresolved_mappings}"
                ),
                severity=ValidationSeverity.ERROR,
            )

        if unsupported:
            return ValidationCheck(
                check_name="relationship_value_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Relationships contain foreign-key values that do not resolve to source primary keys: "
                    f"{unsupported}"
                ),
                severity=ValidationSeverity.ERROR,
            )

        if checked_relationships == 0:
            return ValidationCheck(
                check_name="relationship_value_validation",
                status=ValidationStatus.PASSED,
                message=(
                    "No eligible single-column relationships were available for value-level validation."
                ),
                severity=ValidationSeverity.INFO,
            )

        return ValidationCheck(
            check_name="relationship_value_validation",
            status=ValidationStatus.PASSED,
            message=(
                f"All {checked_relationships} eligible relationship(s) passed value-level referential validation."
            ),
            severity=ValidationSeverity.INFO,
        )

    @staticmethod
    def _resolve_profile_column(profile, requested_name: str) -> str | None:
        """Return the exact prepared-column spelling for a model-provided key.

        Prefer case-insensitive exact name matching. If an LLM returned an
        original header with spaces/punctuation, try the same deterministic
        canonicalization used during preparation. Ambiguous canonical matches
        are rejected rather than guessed.
        """
        requested = str(requested_name).strip()
        if not requested:
            return None
        columns = [str(column.name) for column in profile.columns]
        exact = [name for name in columns if name.casefold() == requested.casefold()]
        if len(exact) == 1:
            return exact[0]
        canonical = DataPreparationService.canonical_column(requested)
        matches = [
            name for name in columns
            if DataPreparationService.canonical_column(name) == canonical
        ]
        return matches[0] if len(matches) == 1 else None

    @classmethod
    def _candidate_profile_keys(
        cls,
        state: PlatformFactoryState,
        source,
        target,
        source_profile,
        target_profile,
    ) -> tuple[list[str], list[str]] | None:
        """Resolve a relationship from observed cross-table evidence.

        Candidate metadata is considered only when its endpoints match the
        source/target tables in this relationship. The candidate's column names
        are then resolved against the prepared profiles, so no domain or field
        name is hardcoded.
        """
        candidates = list(
            getattr(state.source_profile, "relationship_candidates", []) or []
        )
        matched = []
        source_table = str(source.source_table).casefold()
        target_table = str(target.source_table).casefold()
        for candidate in candidates:
            left_table = str(getattr(candidate, "left_table", "")).casefold()
            right_table = str(getattr(candidate, "right_table", "")).casefold()
            if left_table == source_table and right_table == target_table:
                source_name = getattr(candidate, "left_column", None)
                target_name = getattr(candidate, "right_column", None)
            elif left_table == target_table and right_table == source_table:
                source_name = getattr(candidate, "right_column", None)
                target_name = getattr(candidate, "left_column", None)
            else:
                continue
            resolved_source = cls._resolve_profile_column(source_profile, source_name or "")
            resolved_target = cls._resolve_profile_column(target_profile, target_name or "")
            if not resolved_source or not resolved_target:
                continue
            matched.append((
                bool(getattr(candidate, "validated", False)),
                float(getattr(candidate, "confidence", 0.0) or 0.0),
                float(getattr(candidate, "overlap_rate", 0.0) or 0.0),
                resolved_source,
                resolved_target,
            ))
        if not matched:
            return None
        matched.sort(key=lambda item: item[:3], reverse=True)
        return [matched[0][3]], [matched[0][4]]

    @staticmethod
    def _quote_identifier(
        identifier: str,
    ) -> str:
        """
        Safely quote a Snowflake identifier.

        Double quotes inside the identifier are escaped
        according to SQL identifier rules.
        """

        # Preserve the exact spelling of identifiers. DataPreparationService
        # canonicalizes cleaned DataFrame columns to lowercase, and
        # write_pandas(quote_identifiers=True) persists those names as quoted,
        # case-sensitive Snowflake identifiers. Uppercasing here changes the
        # identifier and can produce INVALID IDENTIFIER for otherwise valid keys.
        escaped = str(identifier).strip().replace('"', '""')
        if not escaped:
            raise ValueError("Snowflake identifier must not be empty")
        return f'"{escaped}"'

    @staticmethod
    def _is_identifier_like(name: str) -> bool:
        normalized = str(name).strip().lower()
        return (
            normalized in {"id", "key", "code", "uuid", "identifier"}
            or normalized.endswith(("_id", "_key", "_code", "_uuid"))
        )

    @staticmethod
    def _types_compatible(
        source_type: str,
        target_type: str,
    ) -> bool:

        source = source_type.upper()
        target = target_type.upper()

        if source == target:
            return True

        numeric_types = {
            "NUMBER",
            "INTEGER",
            "BIGINT",
            "INT",
            "FLOAT",
            "DOUBLE",
            "DECIMAL",
        }

        if (
            source in numeric_types
            and target in numeric_types
        ):
            return True

        return False

    def _check_duplicate_entities(
        self,
        state: PlatformFactoryState,
    ) -> ValidationCheck:

        names = [
            entity.name.lower()
            for entity in state.entity_blueprint.entities
        ]

        duplicates = sorted(
            {
                name
                for name in names
                if names.count(name) > 1
            }
        )

        if duplicates:
            return ValidationCheck(
                check_name="duplicate_entity_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Duplicate entity names detected: "
                    f"{duplicates}"
                ),
                severity=ValidationSeverity.ERROR,
            )

        return ValidationCheck(
            check_name="duplicate_entity_validation",
            status=ValidationStatus.PASSED,
            message="No duplicate entity names detected.",
            severity=ValidationSeverity.INFO,
        )

    def _check_duplicate_relationships(
        self,
        state: PlatformFactoryState,
    ) -> ValidationCheck:

        relationships = [
            (
                relationship.source_entity.lower(),
                relationship.target_entity.lower(),
                relationship.relationship_type.value,
            )
            for relationship
            in state.entity_blueprint.relationships
        ]

        duplicates = sorted(
            {
                relationship
                for relationship in relationships
                if relationships.count(relationship) > 1
            }
        )

        if duplicates:
            return ValidationCheck(
                check_name="duplicate_relationship_validation",
                status=ValidationStatus.FAILED,
                message=(
                    "Duplicate relationships detected: "
                    f"{duplicates}"
                ),
                severity=ValidationSeverity.ERROR,
            )

        return ValidationCheck(
            check_name="duplicate_relationship_validation",
            status=ValidationStatus.PASSED,
            message=(
                "No duplicate relationships detected."
            ),
            severity=ValidationSeverity.INFO,
        )