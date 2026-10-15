from __future__ import annotations
import pandas as pd

from app.artifacts.analytics import DescriptiveProfile, DiagnosticProfile


class AnalyticsService:
    """Generic descriptive, pivot and diagnostic analytics."""

    def descriptive(self, table: str, dataframe: pd.DataFrame) -> DescriptiveProfile:
        numeric = []
        categorical = []
        for col in dataframe.columns:
            s = dataframe[col]
            if pd.api.types.is_numeric_dtype(s):
                numeric.append({
                    "column": str(col), "count": int(s.count()),
                    "mean": float(s.mean()) if s.count() else None,
                    "median": float(s.median()) if s.count() else None,
                    "std": float(s.std()) if s.count() > 1 else None,
                    "min": float(s.min()) if s.count() else None,
                    "max": float(s.max()) if s.count() else None,
                })
            else:
                counts = s.value_counts(dropna=False).head(10)
                categorical.append({
                    "column": str(col), "distinct": int(s.nunique(dropna=True)),
                    "top_values": [{"value": str(k), "count": int(v)} for k, v in counts.items()],
                })
        return DescriptiveProfile(table=table, row_count=len(dataframe), numeric_summary=numeric, categorical_summary=categorical)

    def pivot(self, dataframe: pd.DataFrame, index: str, columns: str, values: str, aggfunc: str = "sum") -> pd.DataFrame:
        if index not in dataframe or columns not in dataframe or values not in dataframe:
            raise ValueError("Pivot columns must exist in the supplied dataframe")
        allowed = {"sum", "mean", "median", "count", "min", "max"}
        if aggfunc not in allowed:
            raise ValueError(f"Unsupported pivot aggregation: {aggfunc}")
        return pd.pivot_table(dataframe, index=index, columns=columns, values=values, aggfunc=aggfunc, dropna=False)

    def diagnostic(self, table: str, dataframe: pd.DataFrame) -> DiagnosticProfile:
        numeric = dataframe.select_dtypes(include="number")
        correlations = []
        if numeric.shape[1] >= 2:
            corr = numeric.corr(method="pearson")
            for i, left in enumerate(corr.columns):
                for right in corr.columns[i + 1:]:
                    value = corr.loc[left, right]
                    if pd.notna(value):
                        correlations.append({"left": str(left), "right": str(right), "correlation": float(value), "strength": self._strength(float(value))})
        drivers = []
        for col in dataframe.columns:
            if pd.api.types.is_numeric_dtype(dataframe[col]):
                continue
            counts = dataframe[col].value_counts(dropna=False).head(10)
            for value, count in counts.items():
                drivers.append({"dimension": str(col), "value": str(value), "rows": int(count), "share": float(count / max(1, len(dataframe)))})
        drivers.sort(key=lambda x: x["share"], reverse=True)
        return DiagnosticProfile(table=table, correlations=correlations[:100], drivers=drivers[:50])

    @staticmethod
    def _strength(value: float) -> str:
        magnitude = abs(value)
        if magnitude >= 0.8: return "very strong"
        if magnitude >= 0.6: return "strong"
        if magnitude >= 0.4: return "moderate"
        if magnitude >= 0.2: return "weak"
        return "very weak"
