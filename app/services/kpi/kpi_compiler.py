from __future__ import annotations

import re
import hashlib
import json

from app.artifacts.kpi_catalog import KPIDefinition
from app.services.kpi.operator_registry import assert_plan_operator_supported, KPI_OPERATOR_REGISTRY_VERSION
from app.artifacts.kpi_execution_plan import (
    KPIExecutionOperation,
    KPIExecutionPlan,
    KPIExecutionStep,
    KPIWindowFunction,
)


class KPICompiler:
    """
    Converts an approved KPI definition into a deterministic
    execution plan.

    Cortex proposes the KPI.

    This compiler does not infer business meaning and does not
    execute SQL. It translates the declared KPI capability into
    executable operations.

    The compiler supports:
        - simple aggregations
        - conditional counts
        - ratios
        - conditional ratios
        - grouped aggregations / distributions
        - text AI
        - derived expressions

    Formula parsing is deliberately limited to supported
    analytical operations. It does not execute arbitrary SQL.
    """

    def compile(
        self,
        kpi: KPIDefinition,
    ) -> KPIExecutionPlan:

        if not kpi.computable:
            raise ValueError(
                f"KPI is marked non-computable: {kpi.name}"
            )

        if not kpi.required_fields:
            raise ValueError(
                f"KPI has no required fields: {kpi.name}"
            )

        capability = KPIExecutionOperation(
            kpi.capability.value
        )
        assert_plan_operator_supported(capability)

        # ======================================================
        # GROUPED KPI DETECTION
        # ======================================================
        #
        # Cortex may describe a distribution using a semantic
        # placeholder, for example:
        #
        #   COUNT_IF(DIMENSION = <value>) / COUNT(RECORD_ID)
        #
        # or:
        #
        #   COUNT_IF(ENTITY.DIMENSION = <value>)
        #   / COUNT(ENTITY.RECORD_ID)
        #
        # <channel_value> is NOT SQL.
        #
        # It means:
        #
        #   group by CHANNEL
        #
        # Therefore this must be converted into an explicit
        # GROUPED_AGGREGATION execution plan before the normal
        # conditional-ratio parser sees it.
        #
        # We also support a Cortex response that declares
        # conditional_ratio while containing a template
        # placeholder.
        #
        if (
            self._contains_template_placeholder(
                kpi.formula
            )
            and self._looks_like_grouped_ratio(
                kpi.formula
            )
        ):
            capability = (
                KPIExecutionOperation.GROUPED_AGGREGATION
            )

        steps = self._compile_steps(
            kpi=kpi,
            capability=capability,
        )

        definition_payload = kpi.model_dump(mode="json")
        definition_fingerprint = hashlib.sha256(
            json.dumps(definition_payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        return KPIExecutionPlan(
            kpi_name=kpi.name,
            capability=capability,
            steps=steps,
            formula=kpi.formula,
            computable=True,
            plan_version=1,
            operator_registry_version=KPI_OPERATOR_REGISTRY_VERSION,
            definition_fingerprint=definition_fingerprint,
            metric_type=str(getattr(kpi, "metric_type", "unknown") or "unknown"),
            unit=getattr(kpi, "unit", None),
            measure_concept=getattr(kpi, "measure_concept", None),
            grain=getattr(kpi, "grain", None),
            join_relationships=list(getattr(kpi, "join_relationships", []) or []),
            semantic_fingerprint=getattr(kpi, "semantic_fingerprint", None),
            requested_aggregation=getattr(kpi, "requested_aggregation", None),
            intent_filters=list(getattr(kpi, "intent_filters", []) or []),
            dimensions=list(getattr(kpi, "dimensions", []) or []),
        )

    # ==========================================================
    # STEP COMPILATION
    # ==========================================================

    def _compile_steps(
        self,
        kpi: KPIDefinition,
        capability: KPIExecutionOperation,
    ) -> list[KPIExecutionStep]:

        fields = list(kpi.required_fields)

        # ======================================================
        # SIMPLE AGGREGATIONS
        # ======================================================

        if capability in {
            KPIExecutionOperation.COUNT,
            KPIExecutionOperation.COUNT_DISTINCT,
            KPIExecutionOperation.SUM,
            KPIExecutionOperation.AVG,
            KPIExecutionOperation.MIN,
            KPIExecutionOperation.MAX,
        }:
            return [
                KPIExecutionStep(
                    operation=capability,
                    fields=fields,
                )
            ]

        # ======================================================
        # CONDITIONAL SUM
        # ======================================================

        if capability == KPIExecutionOperation.CONDITIONAL_SUM:
            measure, condition = self._extract_conditional_sum(kpi.formula, fields)
            ordered_fields = [measure] + [field for field in fields if field.lower() != measure.lower()]
            return [
                KPIExecutionStep(
                    operation=KPIExecutionOperation.CONDITIONAL_SUM,
                    fields=ordered_fields,
                    condition=condition,
                )
            ]

        # ======================================================
        # CONDITIONAL COUNT
        # ======================================================

        if capability == KPIExecutionOperation.CONDITIONAL_COUNT:

            condition = self._extract_condition(
                kpi.formula
            )

            return [
                KPIExecutionStep(
                    operation=(
                        KPIExecutionOperation.CONDITIONAL_COUNT
                    ),
                    fields=fields,
                    condition=condition,
                )
            ]

        # ======================================================
        # RATIO
        # ======================================================

        if capability == KPIExecutionOperation.RATIO:

            if len(fields) != 2:
                raise ValueError(
                    "Ratio KPI requires exactly two fields"
                )

            numerator_operation = (
                self._extract_ratio_operation(
                    kpi.formula,
                    position="numerator",
                )
            )

            denominator_operation = (
                self._extract_ratio_operation(
                    kpi.formula,
                    position="denominator",
                )
            )

            return [
                KPIExecutionStep(
                    operation=numerator_operation,
                    fields=[fields[0]],
                ),
                KPIExecutionStep(
                    operation=denominator_operation,
                    fields=[fields[1]],
                ),
            ]

        # ======================================================
        # CONDITIONAL RATIO
        # ======================================================

        if capability == KPIExecutionOperation.CONDITIONAL_RATIO:

            if len(fields) != 2:
                raise ValueError(
                    "Conditional ratio KPI requires "
                    "exactly two fields"
                )

            numerator_operation = (
                self._extract_ratio_operation(
                    kpi.formula,
                    position="numerator",
                )
            )

            denominator_operation = (
                self._extract_ratio_operation(
                    kpi.formula,
                    position="denominator",
                )
            )

            numerator_condition = (
                self._extract_condition(
                    kpi.formula
                )
            )

            return [
                KPIExecutionStep(
                    operation=numerator_operation,
                    fields=[fields[0]],
                    condition=numerator_condition,
                ),
                KPIExecutionStep(
                    operation=denominator_operation,
                    fields=[fields[1]],
                ),
            ]

        # ======================================================
        # GROUPED / DISTRIBUTION KPI
        # ======================================================
        #
        # Example:
        #
        #   COUNT_IF(CHANNEL = <channel_value>)
        #   / COUNT(RECORD_ID)
        #
        # This does NOT execute COUNT_IF with <channel_value>.
        #
        # Instead the compiler creates:
        #
        #   GROUP BY CHANNEL
        #
        # and the executor calculates:
        #
        #   COUNT(RECORD_ID)
        #   /
        #   SUM(COUNT(RECORD_ID)) OVER ()
        #
        # This makes the placeholder completely disappear before
        # SQL reaches Snowflake.
        #

        if capability == (
            KPIExecutionOperation.GROUPED_AGGREGATION
        ):

            if len(fields) < 2:
                raise ValueError(
                    "Grouped aggregation KPI requires "
                    "at least a dimension and measure field"
                )

            dimension = self._extract_group_dimension(
                kpi.formula,
                fields=fields,
            )

            # Placeholder ratios represent a distribution/share.
            if self._contains_template_placeholder(kpi.formula):
                measure = self._extract_count_field(
                    kpi.formula,
                    side="denominator",
                    fields=fields,
                )
                return [
                    KPIExecutionStep(
                        operation=KPIExecutionOperation.GROUPED_AGGREGATION,
                        fields=[dimension, measure],
                        group_by=[dimension],
                        aggregation=KPIExecutionOperation.COUNT,
                        expression="share",
                    )
                ]

            aggregation, measure = self._extract_grouped_aggregate(kpi.formula, fields)
            return [
                KPIExecutionStep(
                    operation=KPIExecutionOperation.GROUPED_AGGREGATION,
                    fields=[dimension, measure],
                    group_by=[dimension],
                    aggregation=aggregation,
                )
            ]

        # ======================================================
        # TEXT AI
        # ======================================================

        if capability == KPIExecutionOperation.TEXT_AI:

            return [
                KPIExecutionStep(
                    operation=capability,
                    fields=fields,
                    expression=kpi.formula,
                )
            ]

        # ======================================================
        # DERIVED
        # ======================================================

        if capability == KPIExecutionOperation.DERIVED:

            return [
                KPIExecutionStep(
                    operation=capability,
                    fields=fields,
                    expression=kpi.formula,
                )
            ]

        # ======================================================
        # WINDOW FUNCTIONS
        # ======================================================
        if capability == KPIExecutionOperation.WINDOW:
            function = getattr(kpi, "window_function", None)
            if not function:
                match = re.search(
                    r"\b(ROW_NUMBER|DENSE_RANK|RANK|COUNT_DISTINCT|COUNT|SUM|AVG|MIN|MAX)\s*\([^)]*\)\s*OVER\s*\(",
                    kpi.formula or "", re.IGNORECASE,
                )
                if match:
                    function = match.group(1).lower()
            if not function:
                raise ValueError("Window KPI requires a supported window_function.")
            try:
                window_function = KPIWindowFunction(str(function).lower())
            except ValueError as exc:
                raise ValueError(f"Unsupported window function: {function!r}") from exc
            partition_by = list(getattr(kpi, "partition_by", []) or [])
            order_by = list(getattr(kpi, "order_by", []) or [])
            directions = [str(item).lower() for item in (getattr(kpi, "order_directions", []) or [])]
            if directions and len(directions) != len(order_by):
                raise ValueError("order_directions must be empty or have one entry per order_by field")
            if any(item not in {"asc", "desc"} for item in directions):
                raise ValueError("Window order_directions may contain only 'asc' or 'desc'.")
            if window_function in {KPIWindowFunction.ROW_NUMBER, KPIWindowFunction.RANK, KPIWindowFunction.DENSE_RANK} and not order_by:
                raise ValueError(f"{window_function.value} requires at least one order_by field.")
            return [KPIExecutionStep(
                operation=KPIExecutionOperation.WINDOW,
                fields=fields,
                window_function=window_function,
                partition_by=partition_by,
                order_by=order_by,
                order_directions=directions,
                window_offset=int(getattr(kpi, "window_offset", 1) or 1),
            )]

        # ======================================================
        # NESTED AGGREGATION (CTE-BACKED)
        # ======================================================
        if capability == KPIExecutionOperation.NESTED_AGGREGATION:
            group_by = list(getattr(kpi, "group_by", []) or [])
            if len(group_by) != 1:
                raise ValueError("Nested aggregation requires exactly one validated group_by field.")
            aggregates = re.findall(r"\b(SUM|AVG|COUNT_DISTINCT|COUNT|MIN|MAX)\s*\(", kpi.formula or "", re.IGNORECASE)
            if len(aggregates) < 2:
                raise ValueError("Nested aggregation formula must declare an outer and inner aggregation.")
            outer = aggregates[0].lower()
            inner = aggregates[1].lower()
            dimension = group_by[0]
            measures = [field for field in fields if field.lower() != dimension.lower()]
            if len(measures) != 1:
                raise ValueError("Nested aggregation requires one measure field in addition to group_by.")
            try:
                inner_operation = KPIExecutionOperation(inner)
                KPIExecutionOperation(outer)
            except ValueError as exc:
                raise ValueError("Nested aggregation uses an unsupported inner or outer operation.") from exc
            return [KPIExecutionStep(
                operation=KPIExecutionOperation.NESTED_AGGREGATION,
                fields=[dimension, measures[0]],
                group_by=[dimension],
                aggregation=inner_operation,
                expression=outer,
            )]

        raise ValueError(
            f"Unsupported KPI capability: {capability}"
        )

    # ==========================================================
    # GROUPED KPI HELPERS
    # ==========================================================

    @staticmethod
    def _contains_template_placeholder(
        formula: str,
    ) -> bool:
        """
        Detect semantic placeholders such as:

            <channel_value>
            <status>
            <category>

        These are not executable SQL values.
        """

        if not isinstance(formula, str):
            return False

        return bool(
            re.search(
                r"<[^<>]+>",
                formula,
            )
        )

    @staticmethod
    def _looks_like_grouped_ratio(
        formula: str,
    ) -> bool:
        """
        Determine whether a formula represents a grouped
        distribution.

        Expected semantic shape:

            COUNT_IF(FIELD = <value>) / COUNT(ID)

        We deliberately do not require exact field names.

        The formula must contain:

            1. a template placeholder
            2. an equality condition involving that placeholder
            3. a ratio
            4. COUNT(...) somewhere in the denominator

        This is semantic parsing only. No SQL is generated here.
        """

        if not isinstance(formula, str):
            return False

        if not re.search(
            r"<[^<>]+>",
            formula,
        ):
            return False

        if not re.search(
            r"[A-Za-z_][A-Za-z0-9_.]*"
            r"\s*=\s*"
            r"(?:['\"]?\s*)?"
            r"<[^<>]+>"
            r"(?:\s*['\"]?)?",
            formula,
            flags=re.IGNORECASE,
        ):
            return False

        if "/" not in formula:
            return False

        if not re.search(
            r"\bCOUNT\s*\(",
            formula,
            flags=re.IGNORECASE,
        ):
            return False

        return True

    @staticmethod
    def _extract_grouped_aggregate(formula: str, fields: list[str]):
        normalized = formula.strip()
        match = re.search(r"\b(COUNT|COUNT_DISTINCT|SUM|AVG|MIN|MAX)\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\)", normalized, flags=re.IGNORECASE)
        if not match:
            raise ValueError("Grouped KPI must contain a supported aggregate such as COUNT(field) or SUM(field)")
        op_name, token = match.groups()
        column = token.split(".")[-1].strip().lower()
        measure = next((f for f in fields if f.split(".")[-1].strip().lower() == column), None)
        if measure is None:
            raise ValueError(f"Grouped KPI aggregate references a field not declared in required_fields: {token}")
        operation = KPIExecutionOperation.COUNT_DISTINCT if op_name.upper() == "COUNT_DISTINCT" else KPIExecutionOperation[op_name.upper()]
        return operation, measure

    @staticmethod
    def _extract_group_dimension(
        formula: str,
        fields: list[str],
    ) -> str:
        """
        Extract the grouping dimension from a semantic template.

        Supported examples:

            COUNT_IF(DIMENSION = <value>) / COUNT(RECORD_ID)

            COUNT_IF(ENTITY.DIMENSION = <value>)
                / COUNT(ENTITY.RECORD_ID)

            COUNT_IF(DIMENSION='<value>') / COUNT(RECORD_ID)

        The returned value is always taken from required_fields.
        """

        if not isinstance(formula, str):
            raise ValueError(
                "Grouped KPI formula must be a string"
            )

        # Direct grouped forms emitted by a reasoner: 
        #   COUNT(x) grouped by y
        #   SUM(x) by y
        direct = re.search(
            r"(?:GROUPED\s+BY|GROUP\s+BY|\bBY)\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$",
            formula,
            flags=re.IGNORECASE,
        )
        if direct:
            token = direct.group(1).strip()
            token_column = token.split(".")[-1].lower()
            for field in fields:
                if field.split(".")[-1].strip().lower() == token_column:
                    return field
            raise ValueError(f"Grouped KPI condition references a field not declared in required_fields: {token}")

        # ------------------------------------------------------
        # First find the equality expression containing the
        # semantic placeholder.
        #
        # We intentionally allow optional quotes around the
        # placeholder because Cortex may return:
        #
        #   CHANNEL = <channel_value>
        #
        # or:
        #
        #   CHANNEL = '<channel_value>'
        # ------------------------------------------------------

        match = re.search(
            r"([A-Za-z_][A-Za-z0-9_.]*)"
            r"\s*=\s*"
            r"(?:['\"]\s*)?"
            r"<[^<>]+>"
            r"(?:\s*['\"])?",
            formula,
            flags=re.IGNORECASE,
        )

        if not match:
            raise ValueError(
                "Grouped KPI placeholder must be attached "
                "to an equality condition, e.g. "
                "FIELD = <value>"
            )

        token = match.group(1).strip()

        token_column = (
            token.split(".")[-1]
            .strip()
            .lower()
        )

        # ------------------------------------------------------
        # Resolve against declared required_fields.
        #
        # We compare by column name rather than requiring exact
        # casing or exact logical object qualification.
        # ------------------------------------------------------

        for field in fields:

            field_column = (
                field.split(".")[-1]
                .strip()
                .lower()
            )

            if field_column == token_column:
                return field

        raise ValueError(
            "Grouped KPI condition references a field "
            "that is not declared in required_fields: "
            f"{token}"
        )

    @staticmethod
    def _extract_count_field(
        formula: str,
        side: str,
        fields: list[str],
    ) -> str:
        """
        Extract the COUNT(...) field from a grouped ratio.

        Example:

            COUNT_IF(CHANNEL = <channel_value>)
            / COUNT(RECORD_ID)

        returns:

            ENTITY.RECORD_ID

        based on required_fields.
        """

        if side not in {
            "numerator",
            "denominator",
        }:
            raise ValueError(
                f"Invalid grouped ratio side: {side}"
            )

        parts = formula.split("/")

        if len(parts) != 2:
            raise ValueError(
                "Grouped ratio KPI must contain exactly "
                "one '/' operator"
            )

        expression = (
            parts[0]
            if side == "numerator"
            else parts[1]
        ).strip()

        match = re.search(
            r"\bCOUNT\s*\(\s*"
            r"([A-Za-z_][A-Za-z0-9_.]*)"
            r"\s*\)",
            expression,
            flags=re.IGNORECASE,
        )

        if not match:
            raise ValueError(
                f"Grouped ratio {side} must contain "
                f"COUNT(field): {expression}"
            )

        token = match.group(1).strip()

        token_column = (
            token.split(".")[-1]
            .strip()
            .lower()
        )

        for field in fields:

            field_column = (
                field.split(".")[-1]
                .strip()
                .lower()
            )

            if field_column == token_column:
                return field

        raise ValueError(
            "Grouped KPI COUNT references a field that is "
            "not declared in required_fields: "
            f"{token}"
        )

    # ==========================================================
    # RATIO OPERATION EXTRACTION
    # ==========================================================

    @staticmethod
    def _extract_ratio_operation(
        formula: str,
        position: str,
    ) -> KPIExecutionOperation:
        """
        Extract the aggregate operation used by one side
        of a ratio formula.

        Supported examples:

            COUNT(A) / COUNT_DISTINCT(B)

            SUM(A) / COUNT(B)

            COUNT_IF(A = 'OPEN') / COUNT(B)

        COUNT_IF is checked before COUNT because COUNT_IF
        begins with the text "COUNT".
        """

        if position not in {
            "numerator",
            "denominator",
        }:
            raise ValueError(
                f"Invalid ratio position: {position}"
            )

        normalized = formula.strip()

        parts = normalized.split("/")

        if len(parts) != 2:
            raise ValueError(
                "Ratio KPI formula must contain exactly "
                "one '/' operator"
            )

        if position == "numerator":
            expression = parts[0].strip()
        else:
            expression = parts[1].strip()

        expression_upper = expression.upper()

        # ------------------------------------------------------
        # COUNT_IF
        # ------------------------------------------------------

        if expression_upper.startswith(
            "COUNT_IF"
        ):
            return (
                KPIExecutionOperation.CONDITIONAL_COUNT
            )

        # ------------------------------------------------------
        # Supported aggregate operations
        # ------------------------------------------------------

        supported_operations = [
            "COUNT_DISTINCT",
            "COUNT",
            "SUM",
            "AVG",
            "MIN",
            "MAX",
        ]

        for operation_name in supported_operations:

            if expression_upper.startswith(
                f"{operation_name}("
            ):
                return KPIExecutionOperation(
                    operation_name.lower()
                )

        raise ValueError(
            f"Unable to determine aggregate operation "
            f"for ratio {position}: {expression}"
        )

    @staticmethod
    def _extract_conditional_sum(formula: str, fields: list[str]) -> tuple[str, str]:
        """Parse the deliberately narrow SUM_IF(measure, condition) contract."""
        match = re.fullmatch(
            r"\s*(?:SUM_IF|CONDITIONAL_SUM)\s*\(\s*([^,()]+?)\s*,\s*(.+)\s*\)\s*",
            str(formula or ""), re.IGNORECASE,
        )
        if not match:
            raise ValueError("Conditional sum formula must use SUM_IF(measure_field, condition).")
        requested_measure = match.group(1).strip().strip('"')
        measure = next((field for field in fields if field.lower() == requested_measure.lower()), None)
        if measure is None:
            # Allow a unique column suffix only; the validator must already have
            # grounded ambiguous references before this compiler is reached.
            matches = [field for field in fields if field.rsplit(".", 1)[-1].strip('"').lower() == requested_measure.rsplit(".", 1)[-1].strip('"').lower()]
            if len(matches) == 1:
                measure = matches[0]
        if measure is None:
            raise ValueError(f"Conditional sum measure {requested_measure!r} is not among validated required fields.")
        condition = match.group(2).strip()
        if not condition:
            raise ValueError("Conditional sum requires a non-empty condition.")
        return measure, condition

    # ==========================================================
    # CONDITION EXTRACTION
    # ==========================================================

    @staticmethod
    def _extract_condition(
        formula: str,
    ) -> str:
        """
        Extract the condition from a COUNT_IF expression.

        Supported forms:

            COUNT_IF(condition)

        and:

            COUNT_IF(condition) / COUNT(field)

        Examples:

            COUNT_IF(status = 'OPEN')

            count_if(status = 'OPEN')

            COUNT_IF(status = 'OPEN') / COUNT(id)

        Returns only:

            status = 'OPEN'
        """

        if not isinstance(formula, str):
            raise ValueError(
                "Conditional KPI formula must be a string"
            )

        normalized = formula.strip()

        if not normalized:
            raise ValueError(
                "Conditional KPI formula cannot be empty"
            )

        # ------------------------------------------------------
        # Find COUNT_IF(
        # ------------------------------------------------------

        upper = normalized.upper()

        marker = "COUNT_IF"

        start = upper.find(marker)

        if start == -1:
            raise ValueError(
                "Conditional KPI formula must use "
                "COUNT_IF(...)"
            )

        open_paren = upper.find(
            "(",
            start + len(marker),
        )

        if open_paren == -1:
            raise ValueError(
                "Conditional KPI formula contains "
                "COUNT_IF without '('"
            )

        # ------------------------------------------------------
        # Find matching closing parenthesis.
        #
        # This handles:
        #
        #   COUNT_IF(LOWER(status) = 'open')
        #
        # rather than simply looking for the first ")".
        # ------------------------------------------------------

        depth = 0
        close_paren = None

        for index in range(
            open_paren,
            len(normalized),
        ):

            character = normalized[index]

            if character == "(":
                depth += 1

            elif character == ")":
                depth -= 1

                if depth == 0:
                    close_paren = index
                    break

        if close_paren is None:
            raise ValueError(
                "Invalid conditional KPI formula: "
                "COUNT_IF parenthesis is not closed"
            )

        condition = normalized[
            open_paren + 1:
            close_paren
        ].strip()

        if not condition:
            raise ValueError(
                "Conditional KPI formula has no condition"
            )

        return condition



