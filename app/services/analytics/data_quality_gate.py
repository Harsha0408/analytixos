from __future__ import annotations

import os


class DataQualityGate:
    """Deterministic quality gate combining local evidence and Snowflake DMFs."""

    def __init__(self):
        self.max_null_percent = float(os.getenv("DATA_QUALITY_MAX_NULL_PERCENT", "50"))
        self.max_outlier_percent = float(os.getenv("DATA_QUALITY_MAX_OUTLIER_PERCENT", "25"))
        self.duplicates_are_fatal = os.getenv("DATA_QUALITY_DUPLICATES_ARE_FATAL", "0") == "1"
        self.orphans_are_fatal = os.getenv("DATA_QUALITY_ORPHANS_ARE_FATAL", "0") == "1"
        self.require_dmf = os.getenv("DATA_QUALITY_REQUIRE_DMF", "1") == "1"

    def assess(self, *, state, dmf_results: list[dict]) -> dict:
        fatal: list[str] = []
        warnings: list[str] = []
        fatal_by_object: dict[str, list[str]] = {}
        successful = 0

        def add_fatal(message: str, obj: str | None = None) -> None:
            fatal.append(message)
            if obj:
                fatal_by_object.setdefault(str(obj), []).append(message)

        if not dmf_results:
            msg = "No Snowflake DMF measurements were produced for this quality gate."
            (fatal if self.require_dmf else warnings).append(msg)

        row_counts: dict[str, float] = {}
        null_counts: dict[tuple[str, str], float] = {}
        for item in dmf_results:
            if item.get("status") != "success":
                continue
            try:
                numeric = float(item.get("value"))
            except (TypeError, ValueError):
                continue
            metric = str(item.get("metric", ""))
            obj = str(item.get("object", "")).lower()
            col = str(item.get("column", "")).lower()
            if metric == "ROW_COUNT":
                row_counts[obj] = numeric
            elif metric == "NULL_COUNT":
                null_counts[(obj, col)] = numeric

        for item in dmf_results:
            status = item.get("status")
            metric = item.get("metric")
            value = item.get("value")
            if status in {"skipped", "not_applicable"}:
                reason = item.get("reason") or item.get("error") or "optional measurement not run"
                message = f"{metric} skipped for {item.get('object')}: {reason}"
                if item.get("required_measurement", False):
                    if self.require_dmf:
                        add_fatal(message, str(item.get("object") or "") or None)
                    else:
                        warnings.append(message)
                else:
                    warnings.append(message)
                continue
            if status == "unavailable":
                msg = f"{metric} unavailable: {item.get('error', 'unknown error')}"
                if item.get("required_measurement", False):
                    if self.require_dmf:
                        add_fatal(msg, str(item.get("object") or "") or None)
                    else:
                        warnings.append(msg)
                else:
                    warnings.append(msg)
                continue
            if status == "error":
                add_fatal(
                    f"{metric} execution error for {item.get('object')}: {item.get('error', 'unknown error')}",
                    str(item.get("object") or "") or None,
                )
                continue
            if value is None:
                msg = f"{metric} returned no value for {item.get('object')}"
                if item.get("required_measurement", False):
                    if self.require_dmf:
                        add_fatal(msg, str(item.get("object") or "") or None)
                    else:
                        warnings.append(msg)
                else:
                    warnings.append(msg)
                continue
            successful += 1

            try:
                numeric = float(value)
            except (TypeError, ValueError):
                warnings.append(f"{metric} returned non-numeric value for {item.get('object')}")
                continue

            obj = str(item.get("object", "")).lower()
            col = str(item.get("column", "")).lower()
            if metric == "ROW_COUNT" and numeric <= 0:
                add_fatal(f"{item.get('object')} has zero rows", obj)
            elif metric in {"NULL_PERCENT", "BLANK_PERCENT", "OUTLIER_IQR_PERCENT", "OUTLIER_PERCENT"}:
                if metric == "NULL_PERCENT":
                    if item.get("is_primary_key") and numeric > 0:
                        add_fatal(f"Primary-key field {item.get('object')} {item.get('column', '')} has {numeric:.2f}% NULL values", obj)
                    elif numeric > self.max_null_percent:
                        warnings.append(f"{metric}={numeric:.2f}% for {item.get('object')} {item.get('column', '')}")
                elif metric == "BLANK_PERCENT" and numeric > self.max_null_percent:
                    warnings.append(f"{metric}={numeric:.2f}% for {item.get('object')} {item.get('column', '')}")
                elif metric.startswith("OUTLIER") and numeric > self.max_outlier_percent:
                    warnings.append(f"{metric}={numeric:.2f}% for {item.get('object')} {item.get('column', '')}")
                if metric.startswith("OUTLIER"):
                    row_count = row_counts.get(obj)
                    null_count = null_counts.get((obj, col), 0.0)
                    sample_size = max(0.0, (row_count or 0.0) - null_count)
                    if row_count is not None and sample_size < 100:
                        item["quality_note"] = "Snowflake returns 0 for this outlier DMF when fewer than 100 non-null/non-NaN observations are available; treat zero as insufficient-evidence rather than proof of no outliers."
            elif metric == "DUPLICATE_COUNT" and numeric > 0:
                msg = f"DUPLICATE_COUNT={int(numeric)} for {item.get('object')} {item.get('column', '')}"
                if item.get("is_primary_key") or self.duplicates_are_fatal:
                    add_fatal(msg, obj)
                else:
                    warnings.append(msg)
            elif metric == "REFERENTIAL_INTEGRITY_COUNT" and numeric > 0:
                msg = f"REFERENTIAL_INTEGRITY_COUNT={int(numeric)} for {item.get('object')} -> {item.get('referenced_object')}"
                if self.orphans_are_fatal:
                    add_fatal(msg, str(item.get("object") or "") or None)
                else:
                    warnings.append(msg)

        if state.cleaned_data_quality_profile and state.cleaned_data_quality_profile.total_cells == 0:
            fatal.append("Prepared datasets contain no cells")

        measured_items = [item for item in dmf_results if item.get("status") not in {"skipped", "not_applicable"}]
        return {
            "status": "failed" if fatal else "passed",
            "fatal": fatal,
            "fatal_by_object": fatal_by_object,
            "failed_objects": list(fatal_by_object),
            "warnings": warnings,
            "checks": len(measured_items),
            "successful_checks": successful,
            "quality_coverage": round(successful / max(1, len(measured_items)), 4),
            "required_checks": sum(1 for r in dmf_results if r.get("required_measurement")),
            "required_checks_successful": sum(1 for r in dmf_results if r.get("required_measurement") and r.get("status") == "success"),
            "dmf_required": self.require_dmf,
        }
