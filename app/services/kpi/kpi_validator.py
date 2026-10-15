from __future__ import annotations
import logging

logger = logging.getLogger(__name__)


import re

from app.artifacts.kpi_catalog import (
    KPIDefinition,
    KPICatalog,
)

from app.artifacts.kpi_validation import (
    KPIValidationIssue,
    KPIValidationReport,
    KPIValidationStatus,
)


class KPIValidator:
    """
    Deterministic KPI validator.

    Cortex:
        proposes KPI meaning.

    Validator:
        verifies structural and computational support.

    The validator never:
        - invents fields
        - invents joins
        - generates SQL
        - changes KPI meaning
    """

    SIMPLE_CAPABILITIES = {
        "count",
        "count_distinct",
        "sum",
        "avg",
        "min",
        "max",
    }

    def validate(
        self,
        catalog: KPICatalog,
        mart_plan,
    ) -> KPIValidationReport:

        if mart_plan is None:
            raise ValueError(
                "KPIValidator requires a mart plan"
            )

        issues = []
        approved_kpis = []
        rejected_kpis = []

        signatures = {}

        logger.debug(
            "\n=================================================="
        )

        logger.debug(
            "KPI VALIDATION START"
        )

        logger.debug(
            "=================================================="
        )

        logger.debug(
            "\nMART OBJECTS:"
        )

        for obj in mart_plan.objects:

            logger.debug(
                f"  OBJECT: {obj.name}"
            )

            logger.debug(
                "    SOURCE:",
                getattr(
                    obj,
                    "source_table",
                    None,
                ),
            )

            logger.debug(
                "    COLUMNS:",
                ", ".join(
                    column.name
                    for column in obj.columns
                ),
            )

        logger.debug(
            "\n=================================================="
        )

        for kpi in catalog.kpis:

            logger.debug(
                "\n------------------------------------------"
            )

            logger.debug(
                "VALIDATING KPI:",
                kpi.name,
            )

            logger.debug(
                "CAPABILITY:",
                kpi.capability.value
                if hasattr(
                    kpi.capability,
                    "value",
                )
                else kpi.capability,
            )

            logger.debug(
                "FORMULA:",
                kpi.formula,
            )

            logger.debug(
                "REQUIRED FIELDS:",
                kpi.required_fields,
            )

            grounding_issues = self._ground_candidate_fields(kpi, mart_plan)
            if grounding_issues:
                issues.extend(grounding_issues)
                rejected_kpis.append(kpi.name)
                logger.debug("RESULT: REJECTED DURING FIELD GROUNDING")
                for issue in grounding_issues:
                    logger.debug("  REASON: %s", issue.message)
                continue

            kpi_issues = self._validate_kpi(
                kpi=kpi,
                mart_plan=mart_plan,
            )

            if kpi_issues:

                issues.extend(
                    kpi_issues
                )

                rejected_kpis.append(
                    kpi.name
                )

                logger.debug(
                    "RESULT: REJECTED"
                )

                for issue in kpi_issues:

                    logger.debug(
                        "  REASON:",
                        issue.message,
                    )

                continue

            signature = (
                self._kpi_signature(
                    kpi
                )
            )

            if signature in signatures:

                issue = KPIValidationIssue(
                    kpi_name=kpi.name,
                    status=(
                        KPIValidationStatus.FAILED
                    ),
                    message=(
                        "KPI is computationally "
                        "equivalent to "
                        f"'{signatures[signature]}'"
                    ),
                )

                issues.append(
                    issue
                )

                rejected_kpis.append(
                    kpi.name
                )

                logger.debug(
                    "RESULT: REJECTED"
                )

                logger.debug(
                    "  REASON:",
                    issue.message,
                )

                continue

            signatures[
                signature
            ] = kpi.name

            approved_kpis.append(
                kpi.name
            )

            logger.debug(
                "RESULT: APPROVED"
            )

        overall_status = (
            KPIValidationStatus.PASSED
            if not rejected_kpis
            else KPIValidationStatus.FAILED
        )

        logger.debug(
            "\n=================================================="
        )

        logger.debug(
            "KPI VALIDATION SUMMARY"
        )

        logger.debug(
            "Approved:",
            approved_kpis,
        )

        logger.debug(
            "Rejected:",
            rejected_kpis,
        )

        logger.debug(
            "Status:",
            overall_status.value,
        )

        logger.debug(
            "==================================================\n"
        )

        return KPIValidationReport(
            overall_status=overall_status,
            issues=issues,
            approved_kpis=approved_kpis,
            rejected_kpis=rejected_kpis,
        )

    # ==========================================================
    # KPI VALIDATION
    # ==========================================================


    @staticmethod
    def _normalize_ref_token(value: str) -> str:
        """Normalize a logical identifier for safe schema matching only."""
        value = str(value or "").strip().strip('"`[]')
        value = re.sub(r"\.(csv|parquet|json|ndjson|xlsx?|tsv)$", "", value, flags=re.IGNORECASE)
        return re.sub(r"[^a-z0-9]+", "", value.lower())

    @staticmethod
    def _replace_outside_single_quoted_literals(text: str, pattern: re.Pattern, replacement) -> str:
        """Apply identifier rewrites without changing SQL string literals."""
        chunks = re.split(r"('(?:''|[^'])*')", text)
        for index in range(0, len(chunks), 2):
            chunks[index] = pattern.sub(replacement, chunks[index])
        return "".join(chunks)

    def _ground_candidate_fields(self, kpi: KPIDefinition, mart_plan) -> list[KPIValidationIssue]:
        """Resolve proposed KPI field names against the actual mart schema.

        Only unambiguous schema-backed substitutions are allowed. This supports
        aliases, quoted identifiers and unqualified columns while refusing to
        guess when multiple mart objects expose the same column.
        """
        objects = list(getattr(mart_plan, "objects", []) or [])
        alias_map: dict[str, list] = {}
        column_map: dict[str, list[tuple[object, object]]] = {}

        for obj in objects:
            aliases = [getattr(obj, "name", None), getattr(obj, "physical_name", None),
                       getattr(obj, "source_table", None), *(getattr(obj, "logical_aliases", []) or [])]
            for alias in aliases:
                if not alias:
                    continue
                raw_alias = str(alias).strip().strip('"`[]')
                raw_alias = re.sub(r"\.(csv|parquet|json|ndjson|xlsx?|tsv)$", "", raw_alias, flags=re.IGNORECASE)
                key = self._normalize_ref_token(raw_alias)
                if key:
                    alias_map.setdefault(key, [])
                    if obj not in alias_map[key]:
                        alias_map[key].append(obj)
            for col in getattr(obj, "columns", []) or []:
                for label in (getattr(col, "name", None), getattr(col, "source_column", None)):
                    if not label:
                        continue
                    key = self._normalize_ref_token(label)
                    if key:
                        column_map.setdefault(key, [])
                        if not any(existing_obj is obj and getattr(existing_col, "name", None) == getattr(col, "name", None)
                                   for existing_obj, existing_col in column_map[key]):
                            column_map[key].append((obj, col))

        def canonical(obj, col) -> str:
            # Logical refs remain unquoted in required_fields so the governed
            # field binder can resolve them against the mart contract.
            return f"{obj.name}.{col.name}"

        def formula_identifier(value: object) -> str:
            """Quote unusual identifiers in formulas without changing logical refs."""
            token = str(value or "")
            # Existing logical formula grammar intentionally permits spaces in
            # object and column names. Quote punctuation (hyphens, brackets,
            # currency symbols, etc.) so parser and SQL layers see one token.
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_ ]*", token):
                return token
            return '"' + token.replace('"', '""') + '"'

        def formula_ref(obj, col) -> str:
            return f"{formula_identifier(obj.name)}.{formula_identifier(col.name)}"

        def formula_ref_from_logical(reference: str) -> str:
            if "." not in reference:
                return formula_identifier(reference)
            object_name, column_name = reference.rsplit(".", 1)
            return f"{formula_identifier(object_name)}.{formula_identifier(column_name)}"

        def resolve(reference: str, *, allow_unique_column_fallback: bool = True):
            ref = str(reference or "").strip().strip('"`[]')
            if not ref:
                return None, "empty field reference"
            if "." in ref:
                object_ref, column_ref = ref.rsplit(".", 1)
                object_key = self._normalize_ref_token(object_ref)
                column_key = self._normalize_ref_token(column_ref)
                matching_objects = alias_map.get(object_key, [])
                matches = []
                for obj in matching_objects:
                    for col in getattr(obj, "columns", []) or []:
                        names = {self._normalize_ref_token(getattr(col, "name", "")),
                                 self._normalize_ref_token(getattr(col, "source_column", ""))}
                        if column_key in names:
                            matches.append((obj, col))
                unique = {(id(obj), col.name): (obj, col) for obj, col in matches}
                if len(unique) == 1:
                    obj, col = next(iter(unique.values()))
                    return canonical(obj, col), None
                if len(unique) > 1:
                    return None, f"field reference {reference!r} is ambiguous within its object alias"
                # A mistyped/generated entity alias is recoverable only where
                # the column exists on exactly one mart object.
                if allow_unique_column_fallback:
                    fallback = column_map.get(column_key, [])
                    unique_fallback = {(id(obj), col.name): (obj, col) for obj, col in fallback}
                    if len(unique_fallback) == 1:
                        obj, col = next(iter(unique_fallback.values()))
                        return canonical(obj, col), None
                    if len(unique_fallback) > 1:
                        return None, f"field reference {reference!r} uses an unknown object alias and its column exists on multiple mart objects"
                return None, f"field reference {reference!r} does not exist in the mart schema or cannot be matched unambiguously"
            column_key = self._normalize_ref_token(ref)
            matches = column_map.get(column_key, [])
            unique = {(id(obj), col.name): (obj, col) for obj, col in matches}
            if len(unique) == 1:
                obj, col = next(iter(unique.values()))
                return canonical(obj, col), None
            if len(unique) > 1:
                return None, f"unqualified field {reference!r} is ambiguous across mart objects; qualify it with the logical object name"
            return None, f"field reference {reference!r} does not exist in the mart schema"

        issues: list[KPIValidationIssue] = []
        resolved_required: list[str] = []
        for field in list(kpi.required_fields or []):
            value, error = resolve(field)
            if error:
                issues.append(self._issue(kpi, f"Cannot ground required field {field!r}: {error}."))
            elif value not in resolved_required:
                resolved_required.append(value)
        if issues:
            return issues

        # Reconcile formula references with the schema. First translate any
        # qualified names using object/source/physical aliases. Successful
        # replacements are temporarily protected until all other normalization
        # passes finish. Without this protection, a shorter overlapping alias
        # (for example, "Transaction" when the canonical object is
        # "Sales Transaction") can match inside the canonical replacement and
        # prepend the entity name repeatedly. This is generic schema handling;
        # no dataset or field names are special-cased.
        formula = str(kpi.formula or "")
        protected_formula_refs: dict[str, str] = {}

        def protect_formula_ref(obj, col) -> str:
            target = formula_ref(obj, col)
            index = len(protected_formula_refs)
            token = f"__ANALYTIXOS_GROUNDED_REF_{index}__"
            while token in formula or token in protected_formula_refs:
                index += 1
                token = f"__ANALYTIXOS_GROUNDED_REF_{index}__"
            protected_formula_refs[token] = target
            return token

        aliases_to_objects = []
        for obj in objects:
            names = [getattr(obj, "name", None), getattr(obj, "physical_name", None),
                     getattr(obj, "source_table", None), *(getattr(obj, "logical_aliases", []) or [])]
            for alias in names:
                if not alias:
                    continue
                alias = str(alias).strip().strip('"`[]')
                alias = re.sub(r"\.(csv|parquet|json|ndjson|xlsx?|tsv)$", "", alias, flags=re.IGNORECASE)
                aliases_to_objects.append((alias, obj))
        # Longer aliases are considered before shorter aliases. Every successful
        # match is replaced by an opaque temporary token, so later aliases and
        # the generic qualified-reference pass cannot reinterpret a substring of
        # the already-grounded reference. The quoted-aware resolver below still
        # handles exotic quoted identifiers that do not match this schema pass.
        aliases_to_objects.sort(key=lambda item: len(item[0]), reverse=True)
        for alias, obj in aliases_to_objects:
            alias_pattern = re.escape(alias).replace(r"\ ", r"\s+")
            for col in getattr(obj, "columns", []) or []:
                col_aliases = {getattr(col, "name", ""), getattr(col, "source_column", "")}
                for col_alias in sorted((x for x in col_aliases if x), key=len, reverse=True):
                    col_pattern = re.escape(str(col_alias))
                    pattern = re.compile(
                        rf'(?<![A-Za-z0-9_])(?:["`\[])?{alias_pattern}(?:["`\]])?\s*\.\s*(?:["`\[])?{col_pattern}(?:["`\]])?(?![A-Za-z0-9_])',
                        re.IGNORECASE,
                    )
                    formula = self._replace_outside_single_quoted_literals(
                        formula, pattern, lambda _m, obj=obj, col=col: protect_formula_ref(obj, col)
                    )

        # COUNT(*) is equivalent to COUNT(non-null primary key) only when the
        # mart contract identifies one such key on one source object. Resolve
        # it from schema metadata; otherwise let validation reject it safely.
        if re.search(r"\bCOUNT\s*\(\s*\*\s*\)", formula, flags=re.IGNORECASE):
            required_objects = {
                field.split(".", 1)[0].strip().lower()
                for field in resolved_required if "." in field
            }
            base_objects = [obj for obj in objects if obj.name.strip().lower() in required_objects]
            if len(base_objects) == 1:
                obj = base_objects[0]
                primary_keys = {self._normalize_ref_token(value) for value in (getattr(obj, "primary_keys", []) or [])}
                non_null_keys = [column for column in (getattr(obj, "columns", []) or [])
                                 if self._normalize_ref_token(column.name) in primary_keys and not bool(getattr(column, "nullable", True))]
                if len(non_null_keys) == 1:
                    key_field = canonical(obj, non_null_keys[0])
                    formula = re.sub(r"\bCOUNT\s*\(\s*\*\s*\)", f"COUNT({formula_ref(obj, non_null_keys[0])})", formula, flags=re.IGNORECASE)
                    resolved_required = [key_field] + [field for field in resolved_required if field != key_field]
                else:
                    issues.append(self._issue(kpi, "COUNT(*) cannot be grounded safely: the source object does not expose exactly one non-null primary key."))
            else:
                issues.append(self._issue(kpi, "COUNT(*) cannot be grounded safely across multiple source objects; use a qualified non-null key."))
        if issues:
            return issues

        # Resolve any remaining compact object.column references. If the model
        # uses an unregistered object alias but the column is unique in the mart,
        # schema evidence safely grounds it; ambiguous columns remain unchanged
        # and are rejected by the normal deterministic validator.
        qualified_pattern = re.compile(
            r'(?<![A-Za-z0-9_])(?P<object>"[^"\n]+"|`[^`\n]+`|[A-Za-z_][A-Za-z0-9_]*)\s*\.\s*(?P<column>"[^"\n]+"|`[^`\n]+`|[A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])'
        )
        def resolve_qualified_match(match):
            reference = f"{match.group('object')}.{match.group('column')}"
            target, error = resolve(reference, allow_unique_column_fallback=True)
            if target and not error:
                # The canonical logical field is unquoted; quote only as needed
                # for the formula parser when a Kaggle column has punctuation.
                obj_name, column_name = target.rsplit(".", 1)
                return f"{formula_identifier(obj_name)}.{formula_identifier(column_name)}"
            return match.group(0)
        formula = self._replace_outside_single_quoted_literals(formula, qualified_pattern, resolve_qualified_match)

        # Qualify unqualified references only when the candidate's declared
        # fields provide one clear target. Strings such as 'FAILED' are kept.
        required_by_column: dict[str, list[str]] = {}
        for field in resolved_required:
            col_part = field.rsplit(".", 1)[-1]
            required_by_column.setdefault(self._normalize_ref_token(col_part), []).append(field)
        for key, fields in required_by_column.items():
            unique_fields = list(dict.fromkeys(fields))
            if len(unique_fields) != 1:
                continue
            col_part = unique_fields[0].rsplit(".", 1)[-1]
            token_pattern = re.compile(
                rf'(?<![A-Za-z0-9_.])(?<!["`\[])'
                rf'(?:["`])?{re.escape(col_part)}(?:["`])?'
                rf'(?![A-Za-z0-9_])(?!["`\]])', re.IGNORECASE,
            )
            formula = self._replace_outside_single_quoted_literals(
                formula, token_pattern, lambda _m, field=unique_fields[0]: formula_ref_from_logical(field)
            )

        # Restore schema-grounded references only after every rewrite pass has
        # finished. This prevents alias normalization from applying more than
        # once to the same reference while keeping the persisted formula clean.
        for token, canonical_reference in protected_formula_refs.items():
            formula = formula.replace(token, canonical_reference)

        # Normalize dimensions where a unique matching source field exists.
        def resolve_optional(fields, *, strict=False):
            output = []
            for field in fields or []:
                resolved, error = resolve(field)
                if error:
                    if strict:
                        issues.append(self._issue(kpi, f"Cannot ground grouping field {field!r}: {error}."))
                    output.append(field)
                else:
                    output.append(resolved)
            return output

        resolved_group_by = resolve_optional(getattr(kpi, "group_by", []), strict=True)
        resolved_dimensions = resolve_optional(getattr(kpi, "dimensions", []), strict=False)
        resolved_diagnostic_dimensions = resolve_optional(getattr(kpi, "diagnostic_dimensions", []), strict=False)
        resolved_partition_by = resolve_optional(getattr(kpi, "partition_by", []), strict=True)
        resolved_order_by = resolve_optional(getattr(kpi, "order_by", []), strict=True)
        if issues:
            return issues

        # Apply field normalization only after all required/grouping fields were
        # resolved successfully, so a rejected candidate isn't half-mutated.
        kpi.required_fields = resolved_required
        kpi.formula = formula
        kpi.group_by = resolved_group_by
        kpi.dimensions = resolved_dimensions
        kpi.diagnostic_dimensions = resolved_diagnostic_dimensions
        kpi.partition_by = resolved_partition_by
        kpi.order_by = resolved_order_by
        return []

    @staticmethod
    def _is_numeric_type(data_type: str) -> bool:
        """Recognize parameterized Snowflake numeric types and common dataframe dtypes."""
        base = re.sub(r"\s*\([^)]*\)", "", str(data_type or "")).strip().upper()
        base = re.sub(r"\s+", " ", base)
        numeric_bases = {
            "NUMBER", "DECIMAL", "NUMERIC", "FIXED", "FLOAT", "FLOAT4", "FLOAT8",
            "FLOAT32", "FLOAT64", "DOUBLE", "DOUBLE PRECISION", "REAL", "INT", "INTEGER",
            "BIGINT", "SMALLINT", "TINYINT", "BYTEINT", "INT8", "INT16", "INT32", "INT64",
            "UINT8", "UINT16", "UINT32", "UINT64", "LONG", "SHORT",
        }
        return base in numeric_bases or base.startswith(("NUMBER ", "DECIMAL ", "NUMERIC "))

    def _validate_kpi(
        self,
        kpi: KPIDefinition,
        mart_plan,
    ) -> list[KPIValidationIssue]:

        issues = []

        if not kpi.computable:

            issues.append(
                self._issue(
                    kpi,
                    "KPI is marked non-computable.",
                )
            )

        if not kpi.required_fields:

            issues.append(
                self._issue(
                    kpi,
                    "KPI has no required fields.",
                )
            )

            return issues

        available_fields = (
            self._available_fields(
                mart_plan
            )
        )

        # ------------------------------------------------------
        # Required field validation
        # ------------------------------------------------------

        missing_fields = [
            field
            for field in kpi.required_fields
            if field.strip().lower()
            not in available_fields
        ]

        if missing_fields:

            issues.append(
                self._issue(
                    kpi,
                    (
                        "Required field does not exist "
                        "in the mart plan: "
                        f"{missing_fields}"
                    ),
                )
            )

            return issues

        logger.debug(
            "AVAILABLE FIELD MATCH: PASS"
        )

        # ------------------------------------------------------
        # Formula field extraction
        # ------------------------------------------------------

        formula_fields = (
            self._extract_formula_fields(
                kpi.formula
            )
        )

        logger.debug(
            "EXTRACTED FORMULA FIELDS:",
            sorted(
                formula_fields
            ),
        )

        missing_formula_fields = [
            field
            for field in formula_fields
            if field not in available_fields
        ]

        if missing_formula_fields:

            issues.append(
                self._issue(
                    kpi,
                    (
                        "Formula references field(s) "
                        "that do not exist: "
                        f"{missing_formula_fields}"
                    ),
                )
            )

        # ------------------------------------------------------
        # Formula ↔ required fields
        # ------------------------------------------------------

        if not self._formula_matches_required_fields(
            kpi
        ):

            issues.append(
                self._issue(
                    kpi,
                    (
                        "Formula does not match the "
                        "declared required fields."
                    ),
                )
            )

        # ------------------------------------------------------
        # Capability ↔ formula ↔ semantic metric contract
        # ------------------------------------------------------

        formula_contract_error = self._formula_contract_error(kpi)
        if formula_contract_error:
            issues.append(self._issue(kpi, formula_contract_error))
        sum_semantics_error = self._sum_semantics_error(kpi)
        if sum_semantics_error:
            issues.append(self._issue(kpi, sum_semantics_error))

        # ------------------------------------------------------
        # Capability ↔ datatype
        # ------------------------------------------------------

        if not self._capability_is_compatible(
            kpi,
            mart_plan,
        ):

            issues.append(
                self._issue(
                    kpi,
                    (
                        "KPI capability is incompatible "
                        "with the supplied field data types."
                    ),
                )
            )
        else:

            logger.debug(
                "CAPABILITY TYPE CHECK: PASS"
            )

        # ------------------------------------------------------
        # Grouping contract
        #
        # KPIDefinition currently does not expose group_by,
        # therefore this safely defaults to [].
        # ------------------------------------------------------

        group_by = getattr(
            kpi,
            "group_by",
            [],
        )

        capability = (
            kpi.capability.value
            if hasattr(
                kpi.capability,
                "value",
            )
            else str(
                kpi.capability
            )
        )

        if (
            capability
            in self.SIMPLE_CAPABILITIES
            and group_by
        ):

            issues.append(
                self._issue(
                    kpi,
                    (
                        f"Capability '{capability}' "
                        "must not contain group_by."
                    ),
                )
            )

        if capability == "grouped_aggregation" and not group_by:
            issues.append(self._issue(kpi, "Grouped aggregation requires at least one group_by field."))

        if capability == "window":
            window_function = str(getattr(kpi, "window_function", "") or "").lower()
            if not window_function:
                match = re.search(
                    r"\b(ROW_NUMBER|RANK|DENSE_RANK|LEAD|LAG|COUNT_DISTINCT|COUNT|SUM|AVG|MIN|MAX)\s*\([^)]*\)\s*OVER\s*\(",
                    str(kpi.formula or ""), re.IGNORECASE,
                )
                window_function = match.group(1).lower() if match else ""
            if window_function not in {"row_number", "rank", "dense_rank", "lead", "lag", "sum", "count", "count_distinct", "avg", "min", "max"}:
                issues.append(self._issue(kpi, "Window KPI requires a supported window_function."))
            if window_function in {"row_number", "rank", "dense_rank", "lead", "lag"} and not (getattr(kpi, "order_by", []) or re.search(r"\bORDER\s+BY\b", str(kpi.formula or ""), re.IGNORECASE)):
                issues.append(self._issue(kpi, f"Window function {window_function} requires order_by fields."))
            offset = int(getattr(kpi, "window_offset", 1) or 1)
            if window_function in {"lead", "lag"} and not (1 <= offset <= 10000):
                issues.append(self._issue(kpi, "Window LEAD/LAG offset must be between 1 and 10000."))
            directions = list(getattr(kpi, "order_directions", []) or [])
            order_fields = list(getattr(kpi, "order_by", []) or [])
            if directions and len(directions) != len(order_fields):
                issues.append(self._issue(kpi, "order_directions must have one value per order_by field."))
            if any(str(item).lower() not in {"asc", "desc"} for item in directions):
                issues.append(self._issue(kpi, "Window order_directions may contain only asc or desc."))

        if capability == "nested_aggregation" and len(group_by) != 1:
            issues.append(self._issue(kpi, "Nested aggregation requires exactly one group_by field."))

        field_types_map = self._field_types(mart_plan)
        all_dimensions = list(group_by) + list(getattr(kpi, "partition_by", []) or []) + list(getattr(kpi, "order_by", []) or [])
        for group_field in all_dimensions:
            if group_field.strip().lower() not in field_types_map:
                issues.append(self._issue(kpi, f"Grouping/window field does not exist in the MART PLAN: {group_field}"))

        return issues

    # ==========================================================
    # ISSUE
    # ==========================================================

    @staticmethod
    def _issue(
        kpi: KPIDefinition,
        message: str,
    ) -> KPIValidationIssue:

        return KPIValidationIssue(
            kpi_name=kpi.name,
            status=(
                KPIValidationStatus.FAILED
            ),
            message=message,
        )

    # ==========================================================
    # AVAILABLE FIELDS
    # ==========================================================

    @staticmethod
    def _available_fields(
        mart_plan,
    ) -> set[str]:
        fields = set()
        for obj in mart_plan.objects:
            object_names = [obj.name.strip().lower()]
            object_names.extend(
                alias.strip().lower()
                for alias in (getattr(obj, "logical_aliases", None) or [])
                if isinstance(alias, str) and alias.strip()
            )
            for column in obj.columns:
                column_name = column.name.strip().lower()
                for object_name in object_names:
                    fields.add(f"{object_name}.{column_name}")
        return fields

    # ==========================================================
    # FIELD TYPES
    # ==========================================================

    @staticmethod
    def _field_types(
        mart_plan,
    ) -> dict[str, str]:
        result = {}
        for obj in mart_plan.objects:
            object_names = [obj.name.strip().lower()]
            object_names.extend(
                alias.strip().lower()
                for alias in (getattr(obj, "logical_aliases", None) or [])
                if isinstance(alias, str) and alias.strip()
            )
            for column in obj.columns:
                column_name = column.name.strip().lower()
                for object_name in object_names:
                    result[f"{object_name}.{column_name}"] = column.data_type.upper()
        return result

    # ==========================================================
    # FORMULA FIELD PARSER
    # ==========================================================

    @staticmethod
    def _extract_formula_fields(formula: str) -> set[str]:
        """Extract schema-qualified logical fields from supported KPI formulas.

        Identifiers may be unquoted (including logical object names with spaces)
        or quoted with Snowflake double quotes, backticks, or square brackets.
        Quoting allows autonomous discovery to handle punctuation in real-world
        Kaggle column names without treating punctuation as formula syntax.
        """
        if not formula:
            return set()

        text = str(formula).strip()
        quoted_identifier = r'(?:"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]+\])'
        unquoted_identifier = r'[A-Za-z_][A-Za-z0-9_ ]*'
        identifier = rf'(?:{quoted_identifier}|{unquoted_identifier})'
        qualified = rf'(?P<object>{identifier})\s*\.\s*(?P<column>{identifier})'

        def unquote(value: str) -> str:
            value = str(value or "").strip()
            if len(value) >= 2:
                if value[0] == value[-1] == '"':
                    value = value[1:-1].replace('""', '"')
                elif value[0] == value[-1] == '`':
                    value = value[1:-1].replace('``', '`')
                elif value[0] == '[' and value[-1] == ']':
                    value = value[1:-1]
            return value.strip()

        def add_match(target: set[str], object_name: str, column_name: str) -> None:
            obj = unquote(object_name)
            col = unquote(column_name)
            if obj and col:
                target.add(f"{obj}.{col}".casefold())

        fields: set[str] = set()
        distinct_pattern = re.compile(
            rf'COUNT\s*\(\s*DISTINCT\s+{qualified}\s*\)',
            flags=re.IGNORECASE,
        )
        for match in distinct_pattern.finditer(text):
            add_match(fields, match.group("object"), match.group("column"))

        # Exclude COUNT(DISTINCT ...) before scanning ordinary aggregates, so
        # DISTINCT cannot be mistaken for the underlying logical object name.
        remaining = distinct_pattern.sub("", text)
        aggregate_pattern = re.compile(
            rf'(?:COUNT|SUM|AVG|MIN|MAX)\s*\(\s*{qualified}\s*\)',
            flags=re.IGNORECASE,
        )
        for match in aggregate_pattern.finditer(remaining):
            add_match(fields, match.group("object"), match.group("column"))

        # Generic qualified refs cover text-AI and compound supported formulas.
        # Filter function names, SQL keywords and aggregate names from the object
        # position, but otherwise preserve exact schema-derived names.
        generic_pattern = re.compile(qualified, flags=re.IGNORECASE)
        excluded = {
            "COUNT", "SUM", "AVG", "MIN", "MAX", "DISTINCT",
            "AI_CLASSIFY", "SENTIMENT", "AI_TRANSLATE", "AI_EXTRACT",
            "AI_SUMMARIZE", "AI_COMPLETE", "EXTRACT_ANSWER", "SUMMARIZE",
            "CLASSIFY_TEXT", "SNOWFLAKE.CORTEX",
        }
        for match in generic_pattern.finditer(remaining):
            object_name = unquote(match.group("object"))
            column_name = unquote(match.group("column"))
            if object_name.upper() in excluded or (object_name.upper() == "SNOWFLAKE" and column_name.upper() == "CORTEX"):
                continue
            add_match(fields, object_name, column_name)

        return fields

    # ==========================================================
    # FORMULA / REQUIRED FIELD MATCH
    # ==========================================================

    @staticmethod
    def _formula_matches_required_fields(
        kpi: KPIDefinition,
    ) -> bool:

        formula_fields = (
            KPIValidator._extract_formula_fields(
                kpi.formula
            )
        )

        required_fields = {
            field.strip().lower()
            for field
            in kpi.required_fields
        }

        if not formula_fields:

            return False

        return formula_fields.issubset(
            required_fields
        )

    # ==========================================================
    # CAPABILITY / DATATYPE
    # ==========================================================

    @staticmethod
    def _sum_semantics_error(kpi: KPIDefinition) -> str | None:
        """Reject obviously non-additive fields from generic SUM KPI candidates.

        This is a conservative field-role guard, not entity-specific business
        logic. Token vocabulary is configurable so deployments can tune it to
        local naming conventions without patching code.
        """
        capability = str(getattr(kpi.capability, "value", kpi.capability)).casefold()
        if capability not in {"sum", "conditional_sum"}:
            return None
        import os
        defaults = {
            "age", "percent", "percentage", "pct", "ratio", "rate", "margin",
            "share", "index", "rank", "score", "probability", "confidence",
            "latitude", "longitude", "average", "avg", "mean",
        }
        non_additive = {
            token.strip().casefold()
            for token in os.getenv("KPI_NON_ADDITIVE_MEASURE_TOKENS", ",".join(sorted(defaults))).split(",")
            if token.strip()
        }
        field_names = [str(field).rsplit(".", 1)[-1] for field in (kpi.required_fields or [])]
        for field in field_names:
            tokens = {token for token in re.split(r"[^a-z0-9]+", field.casefold()) if token}
            if tokens & non_additive or "per" in tokens or any(token.endswith("_pct") for token in tokens):
                return (
                    f"SUM is not approved for field {field!r} because its schema name suggests a non-additive "
                    "rate, ratio, percentage, score, rank, age or other derived measure. Use a ratio/derived "
                    "formula or an explicitly reviewed metric definition instead."
                )
        return None

    @staticmethod
    def _formula_contract_error(kpi: KPIDefinition) -> str | None:
        """Reject capability/formula mismatches before they can execute.

        The check is intentionally structural and domain-agnostic. It does not
        infer a formula from the KPI name; it verifies that the declared execution
        capability agrees with the explicit formula and declared metric type.
        """
        capability = str(getattr(kpi.capability, "value", kpi.capability)).lower()
        formula = str(kpi.formula or "").strip()
        upper = formula.upper()
        root = re.match(r"([A-Z_]+)\s*\(", upper)
        root_fn = root.group(1) if root else ""
        checks = {
            "count": root_fn == "COUNT" and not re.match(r"COUNT\s*\(\s*DISTINCT\b", upper),
            "count_distinct": bool(re.match(r"COUNT\s*\(\s*DISTINCT\b", upper)),
            "sum": root_fn == "SUM" and not re.match(r"SUM\s*\(\s*IFF\s*\(", upper),
            "avg": root_fn == "AVG",
            "min": root_fn == "MIN",
            "max": root_fn == "MAX",
            "conditional_count": bool(re.match(r"(?:COUNT_IF|COUNTIF)\s*\(", upper)),
            "conditional_sum": bool(re.match(r"(?:SUM_IF|CONDITIONAL_SUM)\s*\(", upper)) and "/" not in upper,
            "ratio": "/" in upper and bool(re.search(r"\b(?:COUNT|COUNT_IF|COUNTIF|SUM|SUM_IF|AVG|MIN|MAX)\s*\(", upper)),
            "conditional_ratio": "/" in upper and bool(re.search(r"\b(?:COUNT_IF|COUNTIF)\s*\(", upper)),
            "window": bool(re.search(r"\bOVER\s*\(", upper)),
            "nested_aggregation": bool(re.search(r"\b(?:SUM|AVG|COUNT|COUNT_DISTINCT|MIN|MAX)\s*\(\s*(?:SUM|AVG|COUNT|COUNT_DISTINCT|MIN|MAX)\s*\(", upper)),
            "grouped_aggregation": bool(getattr(kpi, "group_by", []) or re.search(r"<[^<>]+>", upper)),
            "text_ai": any(token in upper for token in (
                "SENTIMENT(", "AI_CLASSIFY(", "AI_TRANSLATE(", "AI_EXTRACT(",
                "AI_SUMMARIZE(", "AI_COMPLETE(", "TEXT_AI",
            )),
            "derived": any(op in formula for op in (" + ", " - ", " * ", " / ")) and root_fn not in {"COUNT", "SUM", "AVG", "MIN", "MAX"},
        }
        if capability in checks and not checks[capability]:
            return (
                f"Formula/capability mismatch: capability '{capability}' does not match "
                f"formula '{formula}'. Regenerate the formula and capability as one consistent definition."
            )

        if capability == "text_ai" and getattr(kpi, "text_ai_operation", None):
            operation_markers = {
                "sentiment": ("SENTIMENT(",),
                "classification": ("AI_CLASSIFY(",),
                "translation": ("AI_TRANSLATE(",),
                "extraction": ("AI_EXTRACT(",),
                "summarization": ("AI_SUMMARIZE(",),
                "generation": ("AI_COMPLETE(",),
            }
            operation = str(kpi.text_ai_operation).strip().lower()
            if operation not in operation_markers or not any(marker in upper for marker in operation_markers.get(operation, ())):
                return (
                    f"TEXT_AI operation/formula mismatch: declared operation '{operation}' "
                    f"does not match formula '{formula}'. Regenerate typed operation metadata and formula together."
                )

        # Parsed user filters are retained in the canonical definition. They
        # must be represented by an explicit executable predicate before the
        # definition can be accepted; metadata-only filters must not disappear.
        intent_filters = [str(value).strip() for value in (getattr(kpi, "intent_filters", []) or []) if str(value).strip()]
        if intent_filters:
            formula_has_predicate = bool(
                re.search(r"\b(?:COUNT_IF|COUNTIF|SUM_IF|CONDITIONAL_SUM)\s*\(", upper)
                or re.search(r"\bCASE\s+WHEN\b", upper)
                or re.search(r"(?:<=|>=|<>|!=|(?<![<>=])=(?!=))", upper)
                or re.search(r"\bWHERE\b", upper)
            )
            if not formula_has_predicate:
                return (
                    "Parsed filter intent is present but the executable formula contains no explicit predicate. "
                    "Regenerate the formula so the requested filters are applied, or remove filters only if they are not part of the user's request."
                )

        requested_aggregation = str(getattr(kpi, "requested_aggregation", "") or "").strip().lower()
        expected_groups = {
            "count": {"count", "conditional_count"},
            "count_distinct": {"count_distinct"},
            "distinct_count": {"count_distinct"},
            "sum": {"sum", "conditional_sum", "nested_aggregation"},
            "total": {"sum", "conditional_sum", "nested_aggregation"},
            "average": {"avg", "nested_aggregation"},
            "avg": {"avg", "nested_aggregation"},
            "mean": {"avg", "nested_aggregation"},
            "minimum": {"min"},
            "min": {"min"},
            "maximum": {"max"},
            "max": {"max"},
            "ratio": {"ratio", "conditional_ratio"},
            "rate": {"ratio", "conditional_ratio", "grouped_aggregation"},
            "percentage": {"ratio", "conditional_ratio", "grouped_aggregation"},
        }
        accepted_capabilities = expected_groups.get(requested_aggregation)
        if accepted_capabilities is not None and capability not in accepted_capabilities:
            return (
                f"Requested aggregation '{requested_aggregation}' conflicts with generated capability '{capability}'. "
                "Regenerate the KPI using the aggregation required by the user's parsed intent."
            )

        metric_type = str(getattr(kpi, "metric_type", "unknown") or "unknown").strip().lower()
        if metric_type in {"currency", "duration", "numeric"} and capability in {"count", "count_distinct", "conditional_count"}:
            return (
                f"Metric type '{metric_type}' is incompatible with capability '{capability}'. "
                "Use a numeric aggregation for a numeric measure, or change metric_type only if the business question is a record count."
            )
        if metric_type == "percentage" and capability in {"count", "count_distinct", "conditional_count", "sum", "conditional_sum", "avg", "min", "max"}:
            return (
                f"Metric type 'percentage' is incompatible with capability '{capability}' without an explicit ratio or percentage formula."
            )
        return None

    def _capability_is_compatible(
        self,
        kpi: KPIDefinition,
        mart_plan,
    ) -> bool:

        field_types = (
            self._field_types(
                mart_plan
            )
        )

        capability = (
            kpi.capability.value
            if hasattr(
                kpi.capability,
                "value",
            )
            else str(
                kpi.capability
            )
        )

        types = []

        for field in kpi.required_fields:

            normalized = (
                field.strip().lower()
            )

            data_type = field_types.get(
                normalized
            )

            if data_type is None:
                return False

            types.append(
                data_type
            )

        # ------------------------------------------------------
        # Count
        # ------------------------------------------------------

        if capability == "count":
            return True

        # ------------------------------------------------------
        # Count distinct
        # ------------------------------------------------------

        if capability == "count_distinct":
            return True

        # ------------------------------------------------------
        # Numeric aggregations
        # ------------------------------------------------------

        if capability in {"min", "max"} and all(
            any(token in data_type for token in ("DATE", "TIME", "TIMESTAMP", "DATETIME"))
            for data_type in types
        ):
            return True

        numeric_flags = [self._is_numeric_type(data_type) for data_type in types]

        if capability in {
            "sum",
            "avg",
            "min",
            "max",
        }:

            return all(numeric_flags)

        if capability == "ratio":
            return len(types) >= 2

        if capability == "conditional_count":
            return len(types) >= 1

        if capability == "conditional_sum":
            # The validated formula identifies the measure; other required
            # fields may be categorical condition operands. At least one numeric
            # field must be present, and the compiler later binds the declared measure.
            return any(numeric_flags)

        if capability == "conditional_ratio":
            return len(types) >= 2

        if capability == "grouped_aggregation":
            group_by = getattr(kpi, "group_by", []) or []
            if not group_by or not types:
                return False
            formula_upper = str(kpi.formula or "").upper()
            if re.search(r"\bCOUNT\s*\(|\bCOUNT_IF\s*\(|\bCOUNTIF\s*\(", formula_upper):
                return True
            return any(numeric_flags)

        if capability == "derived":
            return len(types) >= 1

        if capability == "text_ai":
            return any(
                any(token in data_type for token in ("CHAR", "TEXT", "STRING", "VARCHAR", "OBJECT"))
                for data_type in types
            )

        if capability == "window":
            function = str(getattr(kpi, "window_function", "") or "").lower()
            if not function:
                match = re.search(
                    r"\b(ROW_NUMBER|RANK|DENSE_RANK|LEAD|LAG|COUNT_DISTINCT|COUNT|SUM|AVG|MIN|MAX)\s*\([^)]*\)\s*OVER\s*\(",
                    str(kpi.formula or ""), re.IGNORECASE,
                )
                function = match.group(1).lower() if match else ""
            if function in {"row_number", "rank", "dense_rank", "lead", "lag"}:
                return bool(getattr(kpi, "order_by", []) or re.search(r"\bORDER\s+BY\b", str(kpi.formula or ""), re.IGNORECASE))
            if function in {"sum", "avg", "min", "max"}:
                return bool(types) and self._is_numeric_type(types[0])
            if function in {"count", "count_distinct"}:
                return bool(types)
            return False

        if capability == "nested_aggregation":
            group_by = getattr(kpi, "group_by", []) or []
            if len(group_by) != 1 or len(types) < 2:
                return False
            aggregates = re.findall(
                r"\b(SUM|AVG|COUNT_DISTINCT|COUNT|MIN|MAX)\s*\(",
                str(kpi.formula or ""), re.IGNORECASE,
            )
            if len(aggregates) < 2:
                return False
            inner = aggregates[1].lower()
            group_keys = {str(field).strip().lower() for field in group_by}
            measure_types = [
                data_type for field, data_type in zip(kpi.required_fields, types)
                if str(field).strip().lower() not in group_keys
            ]
            if len(measure_types) != 1:
                return False
            measure_type = measure_types[0]
            if inner in {"sum", "avg", "min", "max"}:
                return self._is_numeric_type(measure_type)
            return inner in {"count", "count_distinct"}

        return False

    # ==========================================================
    # DUPLICATE SIGNATURE
    # ==========================================================

    @staticmethod
    def _kpi_signature(
        kpi: KPIDefinition,
    ) -> tuple:

        capability = (
            kpi.capability.value
            if hasattr(
                kpi.capability,
                "value",
            )
            else str(
                kpi.capability
            )
        )

        formula = re.sub(
            r"\s+",
            " ",
            kpi.formula
            .strip()
            .lower(),
        )

        fields = tuple(
            sorted(
                field.strip().lower()
                for field
                in kpi.required_fields
            )
        )

        # Semantic deduplication must distinguish formulas that have the same
        # operation but different grain, filters, units, or grouping dimensions.
        return (
            capability,
            fields,
            formula,
            str(getattr(kpi, "metric_type", "unknown") or "unknown").strip().lower(),
            str(getattr(kpi, "unit", "") or "").strip().lower(),
            str(getattr(kpi, "measure_concept", "") or "").strip().lower(),
            str(getattr(kpi, "requested_aggregation", "") or "").strip().lower(),
            tuple(sorted(str(v).strip().lower() for v in (getattr(kpi, "dimensions", []) or []))),
            tuple(sorted(str(v).strip().lower() for v in (getattr(kpi, "group_by", []) or []))),
            tuple(sorted(str(v).strip().lower() for v in (getattr(kpi, "intent_filters", []) or []))),
            str(getattr(kpi, "grain", "") or "").strip().lower(),
            tuple(sorted(
                __import__("json").dumps(item, sort_keys=True, separators=(",", ":"), default=str)
                for item in (getattr(kpi, "join_relationships", []) or [])
            )),
        )


