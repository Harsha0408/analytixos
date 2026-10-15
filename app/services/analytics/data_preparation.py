from __future__ import annotations

import os
import re
from typing import Any
from difflib import SequenceMatcher

import pandas as pd

from app.artifacts.data_preparation import (
    CleaningAction,
    CleaningRecommendation,
    ColumnMappingCandidate,
)


class DataPreparationService:
    """Evidence-driven, loss-minimizing data preparation.

    Raw source records are never destructively modified. Preparation creates a
    cleaned representation, preserves ambiguous values, and emits evidence that
    downstream modeling can use. Domain-specific imputation is intentionally not
    performed automatically.
    """

    MIN_PARSE_RATIO = float(os.getenv("DATA_PREP_MIN_PARSE_RATIO", "0.98"))
    CROSS_FILE_MAPPING_MIN_CONFIDENCE = float(
        os.getenv("DATA_COLUMN_MATCH_MIN_CONFIDENCE", "0.78")
    )
    # Destructive transformations are recommendation-only by default. Deployments
    # may opt into policy-based filling with DATA_PREP_AUTO_IMPUTE=1.
    AUTO_IMPUTE = os.getenv("DATA_PREP_AUTO_IMPUTE", "0") == "1"
    AUTO_IMPUTE_MAX_NULL_RATE = float(os.getenv("DATA_PREP_AUTO_IMPUTE_MAX_NULL_RATE", "0.20"))
    ALLOW_COLUMN_DROP = os.getenv("DATA_PREP_ALLOW_COLUMN_DROP", "0") == "1"
    # Identical rows can still represent separate events when a source lacks a
    # discriminator. Preserve them unless the deployment explicitly opts in.
    AUTO_DROP_EXACT_DUPLICATES = os.getenv("DATA_PREP_AUTO_DROP_EXACT_DUPLICATES", "0") == "1"
    IDENTIFIER_MIN_NON_NULL = int(os.getenv("DATA_PREP_IDENTIFIER_MIN_NON_NULL", "3"))

    @staticmethod
    def canonical_column(name: str) -> str:
        value = str(name).strip().lower()
        value = re.sub(r"[^a-z0-9]+", "_", value)
        value = re.sub(r"_+", "_", value).strip("_")
        return value or "column"

    @staticmethod
    def _numeric_parse_ratio(series: pd.Series) -> float:
        non_null = series.dropna().astype(str).str.strip()
        if non_null.empty:
            return 0.0
        parsed = pd.to_numeric(non_null.str.replace(",", "", regex=False), errors="coerce")
        return float(parsed.notna().mean())

    @staticmethod
    def _datetime_parse_ratio(series: pd.Series) -> float:
        non_null = series.dropna().astype(str).str.strip()
        if len(non_null) < 3:
            return 0.0
        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
        return float(parsed.notna().mean())

    def prepare(
        self,
        table_name: str,
        dataframe: pd.DataFrame,
    ) -> tuple[pd.DataFrame, list[CleaningRecommendation]]:
        result = dataframe.copy()
        recommendations: list[CleaningRecommendation] = []
        original_names = list(result.columns)
        canonical = []
        seen: dict[str, int] = {}

        for name in original_names:
            base = self.canonical_column(name)
            suffix = seen.get(base, 0)
            new_name = base if suffix == 0 else f"{base}_{suffix + 1}"
            seen[base] = suffix + 1
            canonical.append(new_name)
            if str(name) != new_name:
                recommendations.append(
                    CleaningRecommendation(
                        table=table_name,
                        column=str(name),
                        action=CleaningAction.NORMALIZE_COLUMN_NAME,
                        confidence=1.0,
                        rationale="Canonicalized the source column name without changing its values.",
                        applied=True,
                        canonical_column=new_name,
                    )
                )
        result.columns = canonical

        for column in list(result.columns):
            series = result[column]
            if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                cleaned = series.map(lambda x: x.strip() if isinstance(x, str) else x)
                blank_mask = cleaned.map(lambda x: isinstance(x, str) and x == "")
                if not cleaned.equals(series):
                    recommendations.append(
                        CleaningRecommendation(
                            table=table_name,
                            column=column,
                            action=CleaningAction.TRIM_TEXT,
                            confidence=1.0,
                            rationale="Trimmed leading/trailing whitespace from text values.",
                            applied=True,
                            canonical_column=column,
                        )
                    )
                if bool(blank_mask.any()):
                    cleaned = cleaned.mask(blank_mask, pd.NA)
                    recommendations.append(
                        CleaningRecommendation(
                            table=table_name,
                            column=column,
                            action=CleaningAction.EMPTY_TO_NULL,
                            confidence=1.0,
                            rationale="Converted empty strings to null because an empty value carries no information.",
                            applied=True,
                            canonical_column=column,
                        )
                    )

                numeric_ratio = self._numeric_parse_ratio(cleaned)
                tokens = self._tokens(str(column))
                temporal_hint = bool(tokens & {"date", "time", "timestamp", "datetime", "period"})
                identifier_hint = bool(tokens & {"id", "key", "uuid", "guid", "identifier", "code"})
                numeric_cast_applied = False

                if numeric_ratio > 0 and numeric_ratio < self.MIN_PARSE_RATIO:
                    recommendations.append(
                        CleaningRecommendation(
                            table=table_name,
                            column=column,
                            action=CleaningAction.FLAG_INVALID_VALUES,
                            confidence=numeric_ratio,
                            rationale="Mixed or partially numeric text was observed; values are not auto-cast because parsing evidence is insufficient.",
                            applied=False,
                            canonical_column=column,
                        )
                    )

                # Parsing is evidence-driven and each expensive inference runs at
                # most once per column. Preserve identifier-shaped fields and
                # explicitly temporal fields even when their values look numeric.
                if (
                    not temporal_hint
                    and not identifier_hint
                    and numeric_ratio >= self.MIN_PARSE_RATIO
                    and cleaned.dropna().nunique() > 1
                ):
                    parsed_numeric = pd.to_numeric(
                        cleaned.astype("string").str.replace(",", "", regex=False),
                        errors="coerce",
                    )
                    if parsed_numeric.notna().mean() >= numeric_ratio:
                        cleaned = parsed_numeric
                        numeric_cast_applied = True
                        recommendations.append(
                            CleaningRecommendation(
                                table=table_name,
                                column=column,
                                action=CleaningAction.CAST_NUMERIC,
                                confidence=numeric_ratio,
                                rationale="Observed values are overwhelmingly numeric and can be represented without material parse loss.",
                                applied=True,
                                canonical_column=column,
                            )
                        )

                if not numeric_cast_applied and not (identifier_hint and not temporal_hint):
                    # Avoid repeatedly parsing every text column as a datetime.
                    # Field-name hints prioritize likely dates, while a single
                    # value-based probe still supports unfamiliar date headers.
                    datetime_ratio = self._datetime_parse_ratio(cleaned)
                    if datetime_ratio > 0 and datetime_ratio < self.MIN_PARSE_RATIO:
                        recommendations.append(
                            CleaningRecommendation(
                                table=table_name,
                                column=column,
                                action=CleaningAction.FLAG_INVALID_VALUES,
                                confidence=datetime_ratio,
                                rationale="Date/time-like values were observed but parse coverage is insufficient for an automatic cast; the column is preserved for review.",
                                applied=False,
                                canonical_column=column,
                            )
                        )
                    if datetime_ratio >= self.MIN_PARSE_RATIO:
                        parsed_datetime = pd.to_datetime(cleaned, errors="coerce", format="mixed")
                        if parsed_datetime.notna().mean() >= datetime_ratio:
                            cleaned = parsed_datetime
                            recommendations.append(
                                CleaningRecommendation(
                                    table=table_name,
                                    column=column,
                                    action=CleaningAction.PARSE_DATETIME,
                                    confidence=datetime_ratio,
                                    rationale="Observed values are overwhelmingly parseable as datetimes without material parse loss.",
                                    applied=True,
                                    canonical_column=column,
                                )
                            )
                result[column] = cleaned

            if result[column].duplicated(keep=False).any():
                recommendations.append(
                    CleaningRecommendation(
                        table=table_name,
                        column=column,
                        action=CleaningAction.FLAG_DUPLICATES,
                        confidence=0.9,
                        rationale="Duplicate values were observed; values are flagged for modeling rather than deleted because duplicates can be legitimate.",
                        applied=False,
                        canonical_column=column,
                    )
                )

        exact_dupes = int(result.duplicated().sum())
        if exact_dupes:
            recommendations.append(
                CleaningRecommendation(
                    table=table_name,
                    column="__ROW__",
                    action=CleaningAction.FLAG_DUPLICATES,
                    confidence=0.95,
                    rationale=f"Observed {exact_dupes} exact duplicate rows; rows are preserved and surfaced for data-quality evaluation.",
                    applied=False,
                )
            )
        return result, recommendations

    @staticmethod
    def _tokens(value: str) -> set[str]:
        return {t for t in re.split(r"[^a-z0-9]+", value.lower()) if t}

    @classmethod
    def name_similarity(cls, left: str, right: str) -> float:
        left_norm, right_norm = cls.canonical_column(left), cls.canonical_column(right)
        ratio = SequenceMatcher(None, left_norm, right_norm).ratio()
        lt, rt = cls._tokens(left_norm), cls._tokens(right_norm)
        token_overlap = (2 * len(lt & rt) / max(1, len(lt) + len(rt))) if lt or rt else 0.0

        # Evidence-driven abbreviation similarity. A one-character token can
        # represent an abbreviated form of a longer observed token, but this
        # score is only one component; value overlap/cardinality are still
        # required before a cross-file canonicalization is applied.
        abbreviation_pairs = []
        for ltok in lt:
            for rtok in rt:
                if ltok == rtok:
                    abbreviation_pairs.append(1.0)
                elif len(ltok) == 1 and rtok.startswith(ltok):
                    abbreviation_pairs.append(1.0)
                elif len(rtok) == 1 and ltok.startswith(rtok):
                    abbreviation_pairs.append(1.0)
                else:
                    abbreviation_pairs.append(SequenceMatcher(None, ltok, rtok).ratio())
        abbreviation_score = (sum(abbreviation_pairs) / len(abbreviation_pairs)) if abbreviation_pairs else 0.0
        return max(ratio, token_overlap, abbreviation_score)

    @staticmethod
    def _identifier_role(column: str) -> bool:
        """Infer identifier role from generic schema cues, never entity names."""
        tokens = {token for token in re.split(r"[^a-z0-9]+", str(column).casefold()) if token}
        identifier_tokens = {"id", "key", "uuid", "guid", "identifier", "code", "reference", "ref"}
        return bool(tokens & identifier_tokens) or any(
            str(column).casefold().endswith(suffix)
            for suffix in ("_id", "_key", "_uuid", "_guid", "_identifier", "_code", "_reference")
        )

    def apply_quality_fixes(
        self,
        table_name: str,
        dataframe: pd.DataFrame,
        *,
        overrides: dict[str, Any] | None = None,
        protected_columns: list[str] | None = None,
    ) -> tuple[pd.DataFrame, list[CleaningRecommendation], list[CleaningRecommendation]]:
        """Apply explicitly configured or policy-authorized cleaning actions.

        Overrides remain backward-compatible strings (``"MEDIAN"``) and may
        also be structured mappings, e.g. ``{"strategy": "FORWARD_FILL",
        "order_by": "event_time", "group_by": ["entity_key"],
        "max_fill_gap": 2}``. Forward/backward fills require the explicit order
        contract; row order is never treated as chronology. Raw input is not
        mutated, and every action records its outcome without raw values.
        """
        from app.services.analytics.data_quality import DataQualityService

        raw_overrides = {str(k): v for k, v in (overrides or {}).items()}
        protected = {str(c).strip().casefold() for c in (protected_columns or [])}
        dq = DataQualityService()
        profile = dq.profile(table_name, dataframe)
        strategies: dict[str, str] = {}
        fill_config: dict[str, dict] = {}
        applied: list[CleaningRecommendation] = []
        review: list[CleaningRecommendation] = []

        for rec in profile.recommendations:
            key = f"{table_name}.{rec.column}"
            override_value = raw_overrides.get(key)
            # Preserve compatibility with case-insensitive override keys.
            if override_value is None:
                override_value = next((v for k, v in raw_overrides.items() if k.casefold() == key.casefold()), None)
            explicit = override_value is not None
            if isinstance(override_value, dict):
                override_cfg = dict(override_value)
                strategy = str(override_cfg.get("strategy", "LEAVE_NULL")).upper()
            else:
                override_cfg = {}
                strategy = str(override_value if explicit else rec.recommended_strategy).upper()

            if strategy == "DROP_COLUMN" and not (self.ALLOW_COLUMN_DROP or explicit):
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=max(0.0, 1.0 - rec.null_rate),
                    rationale="High-null column retained because automatic column deletion is disabled; use an explicit cleaning override to remove it.",
                    applied=False, canonical_column=rec.column,
                    parameters={"proposed_strategy": strategy, "null_rate": rec.null_rate},
                ))
                continue

            allowed = {"DROP_COLUMN", "DROP_ROWS", "MEAN", "MEDIAN", "MODE", "UNKNOWN", "FORWARD_FILL", "BACKWARD_FILL", "LEAVE_NULL", "KNN"}
            if strategy not in allowed:
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=0.0, rationale=f"Unsupported cleaning strategy {strategy!r}; column preserved for review.",
                    applied=False, canonical_column=rec.column, parameters={"proposed_strategy": strategy},
                ))
                continue

            if strategy in {"FORWARD_FILL", "BACKWARD_FILL"}:
                order_by = str(override_cfg.get("order_by", "")).strip()
                group_by = override_cfg.get("group_by", [])
                if isinstance(group_by, str):
                    group_by = [item.strip() for item in group_by.split(",") if item.strip()]
                else:
                    group_by = [str(item).strip() for item in (group_by or []) if str(item).strip()]
                max_fill_gap = override_cfg.get("max_fill_gap")
                if not order_by:
                    review.append(CleaningRecommendation(
                        table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                        confidence=0.0, rationale=(
                            f"{strategy} was not applied because the override did not provide an explicit sequence column. "
                            "File row order is not assumed to be chronological."
                        ), applied=False, canonical_column=rec.column,
                        parameters={"proposed_strategy": strategy, "requires_order_by": True},
                    ))
                    continue
                if order_by not in dataframe.columns:
                    review.append(CleaningRecommendation(
                        table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                        confidence=0.0, rationale=f"The configured sequence column {order_by!r} is absent; no fill was applied.",
                        applied=False, canonical_column=rec.column,
                        parameters={"proposed_strategy": strategy, "order_by": order_by},
                    ))
                    continue
                if any(group not in dataframe.columns for group in group_by):
                    missing_groups = [group for group in group_by if group not in dataframe.columns]
                    review.append(CleaningRecommendation(
                        table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                        confidence=0.0, rationale=f"Configured grouping columns are absent: {missing_groups}; no fill was applied.",
                        applied=False, canonical_column=rec.column,
                        parameters={"proposed_strategy": strategy, "group_by": ",".join(group_by)},
                    ))
                    continue
                fill_config[rec.column] = {"order_by": order_by, "group_by": group_by, "max_fill_gap": max_fill_gap}

            if not explicit and not self.AUTO_IMPUTE and strategy not in {"LEAVE_NULL"}:
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=max(0.0, 1.0 - rec.null_rate),
                    rationale="Automatic null remediation is disabled; the strategy is recorded as a recommendation and source values are retained.",
                    applied=False, canonical_column=rec.column,
                    parameters={"recommended_strategy": strategy, "null_rate": rec.null_rate},
                ))
                continue

            non_null = dataframe[rec.column].dropna() if rec.column in dataframe.columns else pd.Series(dtype="object")
            cardinality_ratio = non_null.nunique(dropna=True) / max(1, len(non_null))
            # High cardinality alone is not proof that a numeric column is an
            # identifier: a legitimate measure may have a unique value per row.
            # Use it as an identifier signal only for sufficiently populated
            # categorical/string fields, alongside generic schema cues/known keys.
            categorical_high_cardinality = (
                (pd.api.types.is_object_dtype(dataframe[rec.column])
                 or pd.api.types.is_string_dtype(dataframe[rec.column]))
                and len(non_null) >= max(self.IDENTIFIER_MIN_NON_NULL, 8)
                and cardinality_ratio >= 0.98
            ) if rec.column in dataframe.columns else False
            is_identifier = (
                self._identifier_role(rec.column)
                or rec.column.casefold() in protected
                or categorical_high_cardinality
            )
            if is_identifier and strategy not in {"LEAVE_NULL"}:
                # Never synthesize or mode-fill missing identifiers. An explicit
                # row-drop may be used by an operator, but no value is fabricated.
                if not (explicit and strategy == "DROP_ROWS"):
                    review.append(CleaningRecommendation(
                        table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                        confidence=cardinality_ratio,
                        rationale="Null remediation was withheld because schema cues or observed cardinality indicate an identifier role; synthetic identifiers can corrupt joins and entity identity.",
                        applied=False, canonical_column=rec.column,
                        parameters={"proposed_strategy": strategy, "identifier_role": True},
                    ))
                    continue

            if not explicit and rec.null_rate > self.AUTO_IMPUTE_MAX_NULL_RATE and strategy not in {"LEAVE_NULL", "DROP_COLUMN"}:
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=max(0.0, 1.0 - rec.null_rate),
                    rationale="Null rate exceeds the configured automatic-remediation ceiling; no imputation was applied.",
                    applied=False, canonical_column=rec.column,
                    parameters={"proposed_strategy": strategy, "null_rate": rec.null_rate},
                ))
                continue

            if strategy == "LEAVE_NULL":
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=max(0.0, 1.0 - rec.null_rate), rationale="Missing values were preserved under the selected policy.",
                    applied=False, canonical_column=rec.column,
                    parameters={"strategy": strategy, "null_rate": rec.null_rate},
                ))
                continue

            column_series = dataframe[rec.column] if rec.column in dataframe.columns else pd.Series(dtype="object")
            if strategy in {"MEAN", "MEDIAN", "MODE", "KNN", "UNKNOWN", "FORWARD_FILL", "BACKWARD_FILL"} and column_series.notna().sum() == 0:
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=0.0,
                    rationale=f"{strategy} was not applied because the column has no observed donor values; missing values remain null.",
                    applied=False, canonical_column=rec.column,
                    parameters={"proposed_strategy": strategy, "donor_values": 0, "null_rate": rec.null_rate},
                ))
                continue
            if strategy in {"MEAN", "MEDIAN", "KNN"} and not pd.api.types.is_numeric_dtype(column_series):
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=0.0,
                    rationale=f"{strategy} requires a numeric column; the source values were preserved for review.",
                    applied=False, canonical_column=rec.column,
                    parameters={"proposed_strategy": strategy, "observed_dtype": str(column_series.dtype)},
                ))
                continue
            if strategy == "UNKNOWN" and (pd.api.types.is_numeric_dtype(column_series) or pd.api.types.is_datetime64_any_dtype(column_series)):
                review.append(CleaningRecommendation(
                    table=table_name, column=rec.column, action=CleaningAction.LEAVE_UNCHANGED,
                    confidence=0.0,
                    rationale="UNKNOWN string filling is not applied to numeric or datetime columns because it would change their data type; source values were preserved.",
                    applied=False, canonical_column=rec.column,
                    parameters={"proposed_strategy": strategy, "observed_dtype": str(column_series.dtype)},
                ))
                continue

            strategies[rec.column] = strategy
            action = CleaningAction.IMPUTE_NULLS if strategy not in {"DROP_COLUMN", "DROP_ROWS"} else CleaningAction.LEAVE_UNCHANGED
            applied.append(CleaningRecommendation(
                table=table_name, column=rec.column, action=action,
                confidence=max(0.0, 1.0 - rec.null_rate),
                rationale=f"Configured {strategy} strategy was selected for application; result statistics are recorded after validation.",
                applied=False, canonical_column=rec.column,
                parameters={"strategy": strategy, **({"order_by": fill_config[rec.column]["order_by"],
                    "group_by": ",".join(fill_config[rec.column]["group_by"]),
                    "max_fill_gap": fill_config[rec.column]["max_fill_gap"]} if rec.column in fill_config else {})},
            ))

        result = dq.apply(dataframe, strategies, fill_config=fill_config) if strategies else dataframe.copy()
        audited_applied = []
        for recommendation in applied:
            column = recommendation.column
            strategy = str(recommendation.parameters.get("strategy", ""))
            if strategy in {"DROP_COLUMN", "DROP_ROWS"}:
                affected_values = None
                affected_rows = len(dataframe) - len(result) if strategy == "DROP_ROWS" else None
            elif column in dataframe.columns and column in result.columns:
                before_nulls = int(dataframe[column].isna().sum())
                after_nulls = int(result[column].isna().sum())
                affected_values = max(0, before_nulls - after_nulls)
                affected_rows = None
            else:
                affected_values = None
                affected_rows = None
            produced_effect = (
                strategy in {"DROP_COLUMN", "DROP_ROWS"}
                and ((strategy == "DROP_COLUMN" and column not in result.columns) or (strategy == "DROP_ROWS" and bool(affected_rows)))
            ) or (affected_values is not None and affected_values > 0)
            audited_applied.append(recommendation.model_copy(update={
                "applied": bool(produced_effect),
                "affected_values": affected_values,
                "affected_rows": affected_rows,
                "rationale": recommendation.rationale if produced_effect else (
                    f"{strategy} was evaluated but did not change any source values; no donor values or affected rows were available, so the operation is recorded as a no-op."
                ),
            }))
        applied = audited_applied

        if self.AUTO_DROP_EXACT_DUPLICATES:
            duplicate_rows = int(result.duplicated().sum())
            if duplicate_rows:
                result = result.drop_duplicates().reset_index(drop=True)
                applied.append(CleaningRecommendation(
                    table=table_name, column="__ROW__", action=CleaningAction.REMOVE_EXACT_DUPLICATES,
                    confidence=0.98, rationale="Removed exact duplicate rows under the explicit deployment policy; raw source data remains untouched.",
                    applied=True, affected_rows=duplicate_rows,
                    parameters={"strategy": "REMOVE_EXACT_DUPLICATES"},
                ))
        elif int(result.duplicated().sum()):
            duplicate_rows = int(result.duplicated().sum())
            review.append(CleaningRecommendation(
                table=table_name, column="__ROW__", action=CleaningAction.FLAG_DUPLICATES,
                confidence=0.95,
                rationale="Exact duplicate rows were detected but retained because automatic row deletion is disabled; review whether they are duplicate records or repeated valid events.",
                applied=False, affected_rows=duplicate_rows,
                parameters={"candidate_duplicate_rows": duplicate_rows},
            ))
        return result, applied, review

    @staticmethod
    def value_overlap(left: pd.Series, right: pd.Series) -> float:
        l = {str(v).strip().lower() for v in left.dropna().tolist()}
        r = {str(v).strip().lower() for v in right.dropna().tolist()}
        if not l or not r:
            return 0.0
        return len(l & r) / max(1, min(len(l), len(r)))

    @classmethod
    def mapping_candidates(
        cls,
        tables: dict[str, pd.DataFrame],
    ) -> list[ColumnMappingCandidate]:
        names = list(tables)
        candidates: list[ColumnMappingCandidate] = []
        for i, left_name in enumerate(names):
            left = tables[left_name]
            for right_name in names[i + 1:]:
                right = tables[right_name]
                for lc in left.columns:
                    for rc in right.columns:
                        if lc == rc:
                            continue
                        if not (
                            pd.api.types.is_object_dtype(left[lc])
                            or pd.api.types.is_string_dtype(left[lc])
                        ):
                            continue
                        if not (
                            pd.api.types.is_object_dtype(right[rc])
                            or pd.api.types.is_string_dtype(right[rc])
                        ):
                            continue
                        ns = cls.name_similarity(str(lc), str(rc))
                        overlap = cls.value_overlap(left[lc], right[rc])
                        lnon = left[lc].dropna()
                        rnon = right[rc].dropna()
                        luniq = lnon.nunique() / max(1, len(lnon))
                        runiq = rnon.nunique() / max(1, len(rnon))
                        cardinality = max(luniq, runiq)
                        confidence = min(
                            0.99,
                            0.45 * ns + 0.45 * overlap + 0.10 * cardinality,
                        )
                        if confidence < 0.65:
                            continue
                        recommendation = (
                            "Strong candidate for the same semantic field; validate entity role and relationship before joining."
                            if confidence >= cls.CROSS_FILE_MAPPING_MIN_CONFIDENCE
                            else "Possible semantic match; retain as candidate until stronger evidence is available."
                        )
                        candidates.append(
                            ColumnMappingCandidate(
                                left_table=left_name,
                                left_column=str(lc),
                                right_table=right_name,
                                right_column=str(rc),
                                name_similarity=ns,
                                value_overlap=overlap,
                                cardinality_support=cardinality,
                                confidence=confidence,
                                recommendation=recommendation,
                            )
                        )
        candidates.sort(key=lambda c: c.confidence, reverse=True)
        return candidates

    @classmethod
    def canonicalize_cross_file_columns(
        cls,
        tables: dict[str, pd.DataFrame],
        candidates: list[ColumnMappingCandidate],
    ) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, str]]]:
        """Apply only high-confidence, evidence-supported semantic aliases.

        The representative name is selected from observed column names based on
        token richness/length, never from an industry vocabulary.
        """
        parent: dict[tuple[str, str], tuple[str, str]] = {}

        def find(node):
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        high = [c for c in candidates if c.confidence >= cls.CROSS_FILE_MAPPING_MIN_CONFIDENCE]
        for c in high:
            union((c.left_table, c.left_column), (c.right_table, c.right_column))

        groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for node in list(parent):
            groups.setdefault(find(node), []).append(node)

        canonical_by_node: dict[tuple[str, str], str] = {}
        for nodes in groups.values():
            canonical = max(
                (column for _, column in nodes),
                key=lambda name: (len(cls._tokens(name)), len(str(name)), str(name)),
            )
            canonical = cls.canonical_column(canonical)
            for node in nodes:
                canonical_by_node[node] = canonical

        output: dict[str, pd.DataFrame] = {}
        column_map: dict[str, dict[str, str]] = {}
        for table_name, frame in tables.items():
            frame = frame.copy()
            rename: dict[str, str] = {}
            used: set[str] = set()
            for column in frame.columns:
                canonical = canonical_by_node.get((table_name, str(column)), str(column))
                if canonical in used and canonical != column:
                    suffix = 2
                    candidate = f"{canonical}_{suffix}"
                    while candidate in used:
                        suffix += 1
                        candidate = f"{canonical}_{suffix}"
                    canonical = candidate
                used.add(canonical)
                if str(column) != canonical:
                    rename[str(column)] = canonical
                column_map.setdefault(table_name, {})[str(column)] = canonical
            output[table_name] = frame.rename(columns=rename)
        return output, column_map
