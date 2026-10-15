from __future__ import annotations

from decimal import Decimal
import os
import pandas as pd

from app.artifacts.analytics import DataQualityProfile, DataQualityRecommendation


class DataQualityService:
    """Domain-agnostic NULL and data-quality analysis/transformation."""

    NUMERIC = {"int64", "int32", "float64", "float32", "Int64", "Float64"}
    DROP_COLUMN_NULL_RATE = float(os.getenv("DATA_QUALITY_DROP_COLUMN_NULL_RATE", "0.50"))
    SKEW_THRESHOLD = float(os.getenv("DATA_QUALITY_SKEW_THRESHOLD", "1.0"))
    MIN_NUMERIC_IMPUTE_SAMPLES = int(os.getenv("DATA_QUALITY_MIN_NUMERIC_IMPUTE_SAMPLES", "5"))
    MIN_NUMERIC_UNIQUES_FOR_SKEW = int(os.getenv("DATA_QUALITY_MIN_NUMERIC_UNIQUES_FOR_SKEW", "5"))
    KNN_MAX_NEIGHBORS = int(os.getenv("DATA_QUALITY_KNN_MAX_NEIGHBORS", "5"))

    def profile(
        self,
        table_name: str,
        dataframe: pd.DataFrame,
        *,
        source_frame: pd.DataFrame | None = None,
        applicability_mask: pd.DataFrame | None = None,
        unmatched_join_mask: pd.DataFrame | None = None,
    ) -> DataQualityProfile:
        """Profile a frame and, when supplied, classify missing-cell causes.

        Applicability and unmatched-join masks are per-cell boolean DataFrames
        aligned to the result frame. Context is applied in a deterministic,
        disjoint order: unmatched join, not applicable, parse failure, then
        source missing.
        Without context the service never guesses that a NULL is structural.
        """
        total_cells = int(dataframe.shape[0] * dataframe.shape[1])
        missing = dataframe.isna()
        total_nulls = int(missing.sum().sum())
        remaining = missing.copy()
        classification = {
            "source_missing": 0,
            "not_applicable": 0,
            "unmatched_join": 0,
            "parse_failure": 0,
            "unclassified_missing": 0,
        }

        if unmatched_join_mask is not None:
            unmatched_mask = unmatched_join_mask.reindex(index=dataframe.index, columns=dataframe.columns).fillna(False).astype(bool)
            unmatched_cells = remaining & unmatched_mask
            classification["unmatched_join"] = int(unmatched_cells.sum().sum())
            remaining = remaining & ~unmatched_cells

        if applicability_mask is not None:
            applicable = applicability_mask.reindex(index=dataframe.index, columns=dataframe.columns).fillna(False).astype(bool)
            not_applicable_cells = remaining & ~applicable
            classification["not_applicable"] = int(not_applicable_cells.sum().sum())
            remaining = remaining & ~not_applicable_cells

        original_missing_mask = None
        if source_frame is not None and source_frame.index.equals(dataframe.index):
            common_columns = [column for column in dataframe.columns if column in source_frame.columns]
            if common_columns:
                original_missing_mask = pd.DataFrame(False, index=dataframe.index, columns=dataframe.columns)
                original_missing_mask.loc[:, common_columns] = source_frame[common_columns].isna()
                parsed_to_null = source_frame[common_columns].notna() & dataframe[common_columns].isna()
                parse_failure_cells = pd.DataFrame(False, index=dataframe.index, columns=dataframe.columns)
                parse_failure_cells.loc[:, common_columns] = parsed_to_null
                parse_failure_cells &= remaining
                classification["parse_failure"] = int(parse_failure_cells.sum().sum())
                remaining = remaining & ~parse_failure_cells

        if original_missing_mask is not None:
            source_missing_cells = remaining & original_missing_mask
            classification["source_missing"] = int(source_missing_cells.sum().sum())
            remaining = remaining & ~source_missing_cells
        classification["unclassified_missing"] = int(remaining.sum().sum())
        recommendations = []
        for column in dataframe.columns:
            series = dataframe[column]
            null_count = int(series.isna().sum())
            if null_count == 0:
                continue
            rate = null_count / max(len(series), 1)
            dtype = str(series.dtype)
            strategy, rationale = self.recommend(series, rate)
            # A high NULL rate alone is not enough to recommend dropping a
            # column when the missingness cause has not been classified. A
            # schema-agnostic review is safer than destructive advice when the
            # frame may contain parse failures, join artifacts, or inapplicable
            # fields whose lineage was not supplied.
            if (
                strategy == "DROP_COLUMN"
                and source_frame is None
                and applicability_mask is None
                and unmatched_join_mask is None
            ):
                strategy = "REVIEW_MISSINGNESS"
                rationale = (
                    "Observed missingness exceeds the configured retention threshold, "
                    "but its cause is unclassified. Review source lineage and parse/join "
                    "context before recommending column removal."
                )
            recommendations.append(DataQualityRecommendation(
                table=table_name, column=str(column), null_count=null_count,
                null_rate=rate, data_type=dtype,
                recommended_strategy=strategy, rationale=rationale,
            ))
        return DataQualityProfile(
            recommendations=recommendations,
            total_null_cells=total_nulls,
            total_cells=total_cells,
            duplicate_rows=self._safe_duplicate_rows(dataframe),
            null_classification_counts=classification,
        )

    @staticmethod
    def _safe_duplicate_rows(dataframe: pd.DataFrame) -> int:
        try:
            return int(dataframe.duplicated().sum())
        except (TypeError, ValueError):
            # Pandas cannot hash some nested object cells. A canonical string view
            # provides a conservative, report-only fallback without changing source data.
            return int(dataframe.astype("string").fillna("<NULL>").duplicated().sum())

    def recommend(self, series: pd.Series, null_rate: float) -> tuple[str, str]:
        if null_rate >= self.DROP_COLUMN_NULL_RATE:
            return "DROP_COLUMN", "Observed missingness exceeds the configured column-retention threshold; retaining the column may add more noise than signal."
        if pd.api.types.is_numeric_dtype(series):
            clean = series.dropna()
            if len(clean) >= self.MIN_NUMERIC_IMPUTE_SAMPLES and float(clean.nunique()) > self.MIN_NUMERIC_UNIQUES_FOR_SKEW:
                skew = float(clean.skew()) if len(clean) > 2 else 0.0
                if abs(skew) > self.SKEW_THRESHOLD:
                    return "MEDIAN", "Observed numeric distribution is materially skewed, so the configured robust center is preferred."
            return "MEAN", "Observed numeric values are sufficiently populated for conservative mean imputation under the configured policy."
        if pd.api.types.is_datetime64_any_dtype(series):
            return "LEAVE_NULL", "Time-like values require an explicit sequence field and, for entity data, grouping keys before forward/backward filling. No order is inferred from file row position."
        return "MODE", "Categorical/text values can use the most frequent observed category as a conservative default."

    def apply(
        self, dataframe: pd.DataFrame, strategy_by_column: dict[str, str], *,
        order_by: str | None = None, group_by: list[str] | None = None,
        max_fill_gap: int | None = None,
        fill_config: dict[str, dict] | None = None,
    ) -> pd.DataFrame:
        """Apply validated cleaning policies without guessing row chronology.

        FORWARD_FILL/BACKWARD_FILL require an explicit sequence column. Optional
        grouping columns confine filling to each entity. Rows with a null sequence
        value remain untouched because their temporal position is unknown.
        """
        result = dataframe.copy()
        group_by = list(group_by or [])
        fill_config = dict(fill_config or {})
        if order_by is not None and order_by not in result.columns:
            raise ValueError(f"Fill order column not found: {order_by}")
        missing_groups = [column for column in group_by if column not in result.columns]
        if missing_groups:
            raise ValueError(f"Fill grouping column(s) not found: {missing_groups}")
        if max_fill_gap is not None and max_fill_gap < 1:
            raise ValueError("max_fill_gap must be a positive integer when provided")
        for column, strategy in strategy_by_column.items():
            if column not in result.columns:
                raise ValueError(f"Data-quality column not found: {column}")
            series = result[column]
            strategy = strategy.upper()
            if strategy == "DROP_ROWS":
                result = result.dropna(subset=[column])
            elif strategy == "DROP_COLUMN":
                result = result.drop(columns=[column])
            elif strategy == "MEAN":
                result[column] = series.fillna(series.mean())
            elif strategy == "MEDIAN":
                result[column] = series.fillna(series.median())
            elif strategy == "MODE":
                mode = series.mode(dropna=True)
                if not mode.empty:
                    result[column] = series.fillna(mode.iloc[0])
            elif strategy == "UNKNOWN":
                result[column] = series.fillna("UNKNOWN")
            elif strategy in {"FORWARD_FILL", "BACKWARD_FILL"}:
                options = dict(fill_config.get(column, {}) or {})
                column_order = options.get("order_by", order_by)
                column_groups = list(options.get("group_by", group_by) or [])
                column_limit = options.get("max_fill_gap", max_fill_gap)
                if column_order is None:
                    raise ValueError(
                        f"{strategy} for {column!r} requires an explicit order_by column; "
                        "file row order is not assumed to be chronological."
                    )
                if column_order not in result.columns:
                    raise ValueError(f"Fill order column not found: {column_order}")
                missing_groups = [name for name in column_groups if name not in result.columns]
                if missing_groups:
                    raise ValueError(f"Fill grouping column(s) not found: {missing_groups}")
                if column_limit is not None and int(column_limit) < 1:
                    raise ValueError("max_fill_gap must be a positive integer when provided")
                # Stable-sort only rows with a known sequence. Unknown-sequence
                # rows retain their original values and cannot leak values across
                # entity or temporal boundaries.
                valid_order = result[column_order].notna()
                working = result.loc[valid_order].copy()
                working["__dq_position__"] = [int(i) for i in range(len(result)) if bool(valid_order.iloc[i])]
                working = working.sort_values(column_order, kind="mergesort")
                if column_groups:
                    grouped = working.groupby(column_groups, dropna=False, sort=False)[column]
                    filled = grouped.ffill(limit=column_limit) if strategy == "FORWARD_FILL" else grouped.bfill(limit=column_limit)
                else:
                    filled = working[column].ffill(limit=column_limit) if strategy == "FORWARD_FILL" else working[column].bfill(limit=column_limit)
                for position, value in zip(working["__dq_position__"].tolist(), filled.tolist()):
                    result.iloc[position, result.columns.get_loc(column)] = value
            elif strategy == "LEAVE_NULL":
                continue
            elif strategy == "KNN":
                result = self._knn_impute(result, column)
            else:
                raise ValueError(f"Unsupported data-quality strategy: {strategy}")
        return result

    @staticmethod
    def _knn_impute(dataframe: pd.DataFrame, target_column: str) -> pd.DataFrame:
        try:
            from sklearn.impute import KNNImputer
        except ImportError as exc:
            raise RuntimeError("KNN imputation requires scikit-learn") from exc
        result = dataframe.copy()
        numeric = result.select_dtypes(include="number").columns.tolist()
        if target_column not in numeric:
            raise ValueError("KNN imputation is only supported for numeric columns")
        imputer = KNNImputer(n_neighbors=min(DataQualityService.KNN_MAX_NEIGHBORS, max(1, len(result) - 1)))
        imputed = imputer.fit_transform(result[numeric])
        # Only apply the requested target column; do not silently rewrite every
        # numeric feature used as a predictor.
        target_index = numeric.index(target_column)
        result[target_column] = imputed[:, target_index]
        return result
