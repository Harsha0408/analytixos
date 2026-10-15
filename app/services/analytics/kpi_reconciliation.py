"""Domain-agnostic KPI provenance and source-control reconciliation.

Only simple, single-field scalar aggregates are compared with an uploaded-source
control total, and only when the referenced source table/column resolves
unambiguously. Complex expressions, joined measures, filtered metrics, windowed
results, and transformed fields are explicitly marked not_comparable rather than
being guessed at. The report contains aggregate values and SQL lineage, never raw
source rows.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any


_SIMPLE_AGGREGATE = re.compile(r"^\s*(COUNT|SUM|AVG|MIN|MAX)\s*\((.*?)\)\s*$", re.IGNORECASE | re.DOTALL)
_NUMERIC_KEYS = {
    "SUM": "sum",
    "AVG": "average",
    "MIN": "minimum",
    "MAX": "maximum",
}


def _norm(value: Any) -> str:
    text = str(value or "").strip().strip('"').strip("'").casefold()
    text = re.sub(r"\.(csv|tsv|xlsx|xls|parquet|json)$", "", text)
    text = re.sub(r"[^a-z0-9]+", "", text)
    return text


def _number(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value).replace(",", "").replace("$", "").strip())
    except (InvalidOperation, ValueError, TypeError):
        return None
    return result if result.is_finite() else None


def _scalar_result_value(value: Any) -> Any:
    if isinstance(value, (int, float, Decimal, str)):
        return value
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], dict) and len(value[0]) == 1:
        return next(iter(value[0].values()))
    return None


def _first_alias(name: str, field_ref: str) -> str:
    """Return the qualifier in a simple field reference without assuming naming conventions."""
    if "." not in field_ref:
        return ""
    qualifier = field_ref.rsplit(".", 1)[0].strip().strip('"').strip("'")
    # Multi-part physical names are ambiguous; the final qualifier is the logical alias.
    qualifier = qualifier.rsplit(".", 1)[-1].strip().strip('"').strip("'")
    return qualifier


def build_kpi_reconciliation_report(state) -> dict:
    """Compare eligible successful KPI results with raw uploaded-source controls.

    This report is advisory by design: a transformed/filtered/joined metric may
    legitimately differ from its upload baseline. Such cases are not labelled a
    mismatch unless an unambiguous simple-aggregate comparison is possible.
    """
    current_run_id = (
        getattr(state, "correlation_id", None)
        or getattr(getattr(state, "workflow_run", None), "run_id", None)
    )
    prep = getattr(state, "data_preparation_report", None)
    audits = getattr(prep, "source_audit_summary", {}) or {}
    raw_profile = getattr(state, "raw_source_profile", None) or getattr(state, "source_profile", None)
    tables = list(getattr(raw_profile, "tables", []) or []) if raw_profile is not None else []
    profile_by_name = {_norm(getattr(table, "name", "")): table for table in tables}
    audit_by_name = {_norm(name): (name, audit) for name, audit in audits.items()}

    # Translate model aliases to source table names only when the model itself
    # carries that mapping. Never infer a business join or rewrite table names.
    alias_to_source: dict[str, str] = {}
    mart_plan = getattr(state, "mart_plan", None)
    for obj in (getattr(mart_plan, "objects", []) or []):
        source_table = str(getattr(obj, "source_table", "") or "").strip()
        if not source_table:
            continue
        for alias in (
            getattr(obj, "name", None), getattr(obj, "physical_name", None), source_table,
            *(getattr(obj, "logical_aliases", []) or []),
        ):
            token = _norm(alias)
            if token:
                alias_to_source.setdefault(token, source_table)

    definitions = {}
    catalog = getattr(state, "kpi_catalog", None)
    for definition in (getattr(catalog, "kpis", []) or []):
        definitions[str(getattr(definition, "name", "")).casefold()] = definition

    report_rows: list[dict] = []
    results = list(getattr(state, "kpi_execution_results", []) or [])
    for result in results:
        status = str(getattr(getattr(result, "status", None), "value", getattr(result, "status", "")) or "").casefold()
        if status != "success":
            continue
        name = str(getattr(result, "kpi_name", "") or "")
        definition = definitions.get(name.casefold())
        row = {
            "kpi_name": name,
            "run_id": getattr(result, "run_id", None),
            "query_id": getattr(result, "query_id", None),
            "definition_fingerprint": getattr(result, "definition_fingerprint", None),
            "result_fingerprint": getattr(result, "result_fingerprint", None),
            "sql": getattr(result, "sql", None),
            "formula": getattr(result, "formula", None) or getattr(definition, "formula", None),
            "actual_value": _scalar_result_value(getattr(result, "value", None)),
            "expected_source_value": None,
            "delta": None,
            "source_table": None,
            "source_column": None,
            "comparison": "not_comparable",
            "reason": None,
        }
        if not current_run_id or getattr(result, "run_id", None) != current_run_id:
            row["reason"] = "Result does not belong to the current workflow run."
            report_rows.append(row)
            continue
        if not definition:
            row["reason"] = "The current KPI catalog does not contain the executed definition."
            report_rows.append(row)
            continue
        if str(getattr(result, "approval_status", "")).casefold() != "approved":
            row["reason"] = "The KPI result is not linked to an approved definition."
            report_rows.append(row)
            continue
        if not row["query_id"] or not row["sql"] or not row["definition_fingerprint"] or not row["result_fingerprint"]:
            row["reason"] = "Required SQL/result provenance is incomplete."
            report_rows.append(row)
            continue
        if not audits or not tables:
            row["reason"] = "Uploaded-source control totals are unavailable."
            report_rows.append(row)
            continue

        formula = str(row["formula"] or "").strip()
        match = _SIMPLE_AGGREGATE.fullmatch(formula)
        if not match:
            row["reason"] = "Formula is not a plain scalar COUNT/SUM/AVG/MIN/MAX aggregate."
            report_rows.append(row)
            continue
        operation = match.group(1).upper()
        body = match.group(2).strip()
        distinct = bool(re.match(r"(?is)^DISTINCT\s+", body))
        target = re.sub(r"(?is)^DISTINCT\s+", "", body).strip()
        if target == "*":
            if operation != "COUNT":
                row["reason"] = "Only COUNT(*) has a table-row control equivalent."
                report_rows.append(row)
                continue
            field_ref = (getattr(definition, "required_fields", []) or [""])[0]
            column_name = "*"
        else:
            required_fields = list(getattr(definition, "required_fields", []) or [])
            if len(required_fields) != 1:
                row["reason"] = "The KPI references multiple fields; source-level reconciliation would be ambiguous."
                report_rows.append(row)
                continue
            field_ref = str(required_fields[0])
            column_name = field_ref.rsplit(".", 1)[-1].strip().strip('"').strip("'")
            target_norm = _norm(target.rsplit(".", 1)[-1])
            if _norm(column_name) != target_norm:
                row["reason"] = "Formula target and declared required field do not match."
                report_rows.append(row)
                continue
            if operation == "COUNT" and distinct and not target:
                row["reason"] = "COUNT DISTINCT target could not be resolved."
                report_rows.append(row)
                continue

        qualifier = _first_alias(name, field_ref)
        source_hint = alias_to_source.get(_norm(qualifier), qualifier)
        candidate_tables = []
        if source_hint and _norm(source_hint) in profile_by_name and _norm(source_hint) in audit_by_name:
            candidate_tables = [profile_by_name[_norm(source_hint)]]
        else:
            # Use an unambiguous column match only. Same-named fields across two
            # files must not be silently reconciled against the wrong source.
            for table in tables:
                if column_name == "*" or any(_norm(getattr(col, "name", "")) == _norm(column_name) for col in (getattr(table, "columns", []) or [])):
                    candidate_tables.append(table)
            candidate_tables = [t for t in candidate_tables if _norm(getattr(t, "name", "")) in audit_by_name]
        if len(candidate_tables) != 1:
            row["reason"] = "Source table/column does not resolve to exactly one uploaded dataset."
            report_rows.append(row)
            continue

        table = candidate_tables[0]
        source_name = str(getattr(table, "name", ""))
        audit_pair = audit_by_name.get(_norm(source_name))
        if not audit_pair:
            row["reason"] = "No source-control artifact matches the resolved table."
            report_rows.append(row)
            continue
        _, audit = audit_pair
        row["source_table"] = source_name
        row["source_column"] = column_name

        expected = None
        if column_name == "*":
            expected = Decimal(str(audit.get("rows"))) if audit.get("rows") is not None else None
        else:
            column = next((c for c in (getattr(table, "columns", []) or []) if _norm(getattr(c, "name", "")) == _norm(column_name)), None)
            if column is None:
                row["reason"] = "The source profile does not contain the declared field."
                report_rows.append(row)
                continue
            if operation == "COUNT" and distinct:
                count = getattr(column, "distinct_count", None)
                expected = Decimal(str(count)) if count is not None else None
            elif operation == "COUNT":
                rows_total = getattr(table, "row_count", None)
                null_count = getattr(column, "null_count", None)
                if rows_total is not None and null_count is not None:
                    expected = Decimal(str(max(0, int(rows_total) - int(null_count))))
            else:
                summaries = audit.get("numeric_summaries", []) or []
                summary = next((item for item in summaries if _norm(item.get("column")) == _norm(column_name)), None)
                key = _NUMERIC_KEYS.get(operation)
                expected = _number(summary.get(key)) if summary and key else None
        actual = _number(row["actual_value"])
        if expected is None or actual is None:
            row["reason"] = "Source control or result value is unavailable/non-numeric for this operation."
            report_rows.append(row)
            continue
        delta = actual - expected
        tolerance = max(Decimal("0.000001"), abs(expected) * Decimal("0.000001"))
        row["expected_source_value"] = format(expected.normalize(), "f")
        row["delta"] = format(delta.normalize(), "f")
        row["comparison"] = "matched" if abs(delta) <= tolerance else "mismatch"
        row["reason"] = (
            "Result matches the independently computed upload control."
            if row["comparison"] == "matched"
            else "Result differs from the uploaded-source control; inspect transformations, filters, grain and joins before deciding whether this is a defect."
        )
        report_rows.append(row)

    counts = {key: sum(1 for item in report_rows if item["comparison"] == key) for key in ("matched", "mismatch", "not_comparable")}
    return {
        "run_id": current_run_id,
        "status": "completed" if report_rows else "no_successful_kpi_results",
        "comparison_scope": "Only simple scalar aggregates with an unambiguous one-source field mapping are compared. Mismatches are flagged for review; transformations/filters can legitimately change values.",
        "counts": counts,
        "results": report_rows,
    }
