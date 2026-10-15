from __future__ import annotations

import os
from app.services.security.snowflake_execution_gateway import SnowflakeExecutionGateway

import pandas as pd


class SnowflakeDataQualityService:
    """Snowflake-native data quality measurement using built-in system DMFs.

    The service intentionally uses Snowflake's maintained system DMFs whenever a
    check has a supported built-in metric, and deterministic SQL for checks that
    require multi-column/table relationships not exposed as direct scalar calls.
    """

    STRING_METRICS = (
        "BLANK_PERCENT",
        "CASE_FORMAT_VIOLATION_PERCENT",
        "SPECIAL_CHARACTER_PERCENT",
        "UNTRIMMED_STRING_COUNT",
        "STRING_LENGTH_MIN",
        "STRING_LENGTH_MAX",
    )
    NUMERIC_METRICS = (
        "OUTLIER_IQR_PERCENT",
        "ZERO_PERCENT",
        "NEGATIVE_PERCENT",
    )

    def __init__(self, connection, gateway=None):
        self.connection = connection
        self.gateway = gateway

    @staticmethod
    def _quote(identifier: str) -> str:
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("Invalid Snowflake identifier")
        return '"' + identifier.strip().replace('"', '""') + '"'

    @staticmethod
    def _is_string_type(dtype: str) -> bool:
        value = str(dtype or "").strip().upper()
        return value in {"STRING", "STR"} or any(
            token in value for token in ("CHAR", "TEXT", "VARCHAR")
        )

    @staticmethod
    def _is_numeric_type(dtype: str) -> bool:
        value = str(dtype or "").strip().upper()
        return value.startswith((
            "INT", "UINT", "NUMBER", "NUMERIC", "DECIMAL", "FLOAT",
            "DOUBLE", "REAL", "BIGINT", "SMALLINT", "TINYINT",
        )) or value in {"INTEGER", "LONG", "SHORT"}

    @staticmethod
    def _is_datetime_type(dtype: str) -> bool:
        value = str(dtype or "").strip().upper()
        return value.startswith("DATE") or value.startswith("TIMESTAMP") or value.startswith("DATETIME")

    def _scalar(self, sql: str, *, allowed_tables=None, table_columns=None):
        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(
            sql, allowed_tables=allowed_tables, table_columns=table_columns,
            allowed_statement_types={"SELECT"}, strict_columns=bool(table_columns),
        )
        return result.rows[0][0] if result.rows else None

    def _dmf(
        self,
        metric: str,
        table_fqn: str,
        projection: str,
        column_label: str,
        *,
        is_primary_key: bool = False,
    ) -> dict:
        sql = f"SELECT SNOWFLAKE.CORE.{metric}(SELECT {projection} FROM {table_fqn})"
        try:
            value = self._scalar(sql, allowed_tables={table_fqn}, table_columns={table_fqn: {column_label}})
            return {
                "object": table_fqn,
                "metric": metric,
                "column": column_label,
                "value": value,
                "status": "success",
                "sql": sql,
                "is_primary_key": is_primary_key,
                "implementation": "snowflake_system_dmf",
                "required_measurement": metric in {"NULL_PERCENT", "NULL_COUNT"} or metric == "DUPLICATE_COUNT" and is_primary_key,
            }
        except Exception as exc:
            return {
                "object": table_fqn,
                "metric": metric,
                "column": column_label,
                "value": None,
                "status": "unavailable",
                "error": str(exc),
                "sql": sql,
                "is_primary_key": is_primary_key,
                "implementation": "snowflake_system_dmf",
                "required_measurement": metric in {"NULL_PERCENT", "NULL_COUNT"} or metric == "DUPLICATE_COUNT" and is_primary_key,
            }

    @classmethod
    def _supports_null_dmf_type(cls, dtype: str) -> bool:
        """Return whether the profile gives evidence for a supported NULL DMF type.

        Snowflake's NULL_COUNT/NULL_PERCENT system DMFs support VARCHAR, DATE,
        NUMBER/FLOAT and timestamp types, but not BOOLEAN, TIME, VARIANT, OBJECT,
        ARRAY or BINARY. A pandas ``object`` dtype normally materializes as
        VARCHAR in our CSV ingestion path; an uppercase Snowflake OBJECT type does
        not. Unknown types use deterministic SQL rather than making an invalid
        system-DMF call a fatal quality failure.
        """
        raw = str(dtype or "").strip()
        if raw.lower() in {"object", "str", "string", "category"}:
            return True
        upper = raw.upper()
        if any(token in upper for token in ("VARIANT", "ARRAY", "OBJECT", "BINARY", "GEOGRAPHY", "GEOMETRY")):
            return False
        return cls._is_string_type(raw) or cls._is_numeric_type(raw) or cls._is_datetime_type(raw)

    def _null_metric_sql(
        self,
        metric: str,
        table_fqn: str,
        column: str,
        *,
        is_primary_key: bool = False,
    ) -> dict:
        """Measure nulls with portable SQL when a system DMF type is unsupported."""
        quoted = self._quote(column)
        if metric == "NULL_COUNT":
            expression = f"COALESCE(COUNT_IF({quoted} IS NULL), 0)"
        elif metric == "NULL_PERCENT":
            expression = (
                f"100.0 * COALESCE(COUNT_IF({quoted} IS NULL), 0) "
                f"/ NULLIF(COUNT(*), 0)"
            )
        else:
            raise ValueError(f"Unsupported deterministic null metric: {metric}")
        sql = f"SELECT {expression} FROM {table_fqn}"
        try:
            value = self._scalar(
                sql,
                allowed_tables={table_fqn},
                table_columns={table_fqn: {column}},
            )
            return {
                "object": table_fqn,
                "metric": metric,
                "column": column,
                "value": value,
                "status": "success" if value is not None else "unavailable",
                "sql": sql,
                "is_primary_key": is_primary_key,
                "implementation": "deterministic_sql_null_metric",
                "required_measurement": True,
            }
        except Exception as exc:
            return {
                "object": table_fqn,
                "metric": metric,
                "column": column,
                "value": None,
                "status": "unavailable",
                "error": str(exc),
                "sql": sql,
                "is_primary_key": is_primary_key,
                "implementation": "deterministic_sql_null_metric",
                "required_measurement": True,
            }

    def _row_count(self, table_fqn: str) -> dict:
        sql = f"SELECT COUNT(*) FROM {table_fqn}"
        try:
            value = self._scalar(sql, allowed_tables={table_fqn})
            return {
                "object": table_fqn,
                "metric": "ROW_COUNT",
                "column": "*",
                "value": value,
                "status": "success",
                "sql": sql,
                "implementation": "snowflake_count",
                "required_measurement": True,
            }
        except Exception as exc:
            return {
                "object": table_fqn,
                "metric": "ROW_COUNT",
                "column": "*",
                "value": None,
                "status": "unavailable",
                "error": str(exc),
                "sql": sql,
                "implementation": "snowflake_count",
                "required_measurement": True,
            }

    def _duplicate_count(
        self,
        table_fqn: str,
        keys: list[str],
        *,
        is_primary_key: bool,
        key_types: dict[str, str] | None = None,
        use_system_dmf: bool = True,
    ) -> dict:
        key_types = {str(k).casefold(): str(v or "") for k, v in (key_types or {}).items()}
        dmf_supported = bool(keys) and all(
            self._supports_null_dmf_type(key_types.get(str(key).casefold(), ""))
            for key in keys
        )
        if len(keys) == 1 and dmf_supported and use_system_dmf:
            return self._dmf(
                "DUPLICATE_COUNT",
                table_fqn,
                self._quote(keys[0]),
                keys[0],
                is_primary_key=is_primary_key,
            )

        # Deterministic fallback for composite keys and types unsupported by the
        # system DUPLICATE_COUNT DMF (for example BOOLEAN or semi-structured data).
        # Count duplicate surplus by grouping the full key tuple; no generated alias
        # is referenced as a physical source column by downstream SQL governance.
        projection = ", ".join(self._quote(k) for k in keys)
        sql = (
            f"SELECT COALESCE(SUM(COUNT(*) - 1) OVER (), 0) "
            f"FROM {table_fqn} GROUP BY {projection}"
        )
        implementation = "deterministic_composite_key_check" if len(keys) > 1 else "deterministic_sql_duplicate_check"
        try:
            value = self._scalar(sql, allowed_tables={table_fqn}, table_columns={table_fqn: set(keys)})
            return {
                "object": table_fqn,
                "metric": "DUPLICATE_COUNT",
                "column": ",".join(keys),
                "value": value,
                "status": "success",
                "sql": sql,
                "is_primary_key": is_primary_key,
                "implementation": implementation,
                "required_measurement": bool(is_primary_key),
            }
        except Exception as exc:
            return {
                "object": table_fqn,
                "metric": "DUPLICATE_COUNT",
                "column": ",".join(keys),
                "value": None,
                "status": "unavailable",
                "error": str(exc),
                "sql": sql,
                "is_primary_key": is_primary_key,
                "implementation": implementation,
                "required_measurement": bool(is_primary_key),
            }

    def _unique_count(
        self, table_fqn: str, column: str, *, is_primary_key: bool, data_type: str,
        use_system_dmf: bool = True,
    ) -> dict:
        if self._supports_null_dmf_type(data_type) and use_system_dmf:
            return self._dmf(
                "UNIQUE_COUNT", table_fqn, self._quote(column), column,
                is_primary_key=is_primary_key,
            )
        quoted = self._quote(column)
        sql = f"SELECT COUNT(DISTINCT {quoted}) FROM {table_fqn}"
        try:
            value = self._scalar(sql, allowed_tables={table_fqn}, table_columns={table_fqn: {column}})
            return {
                "object": table_fqn, "metric": "UNIQUE_COUNT", "column": column,
                "value": value, "status": "success" if value is not None else "unavailable",
                "sql": sql, "is_primary_key": is_primary_key,
                "implementation": "deterministic_sql_unique_count", "required_measurement": bool(is_primary_key),
            }
        except Exception as exc:
            return {
                "object": table_fqn, "metric": "UNIQUE_COUNT", "column": column,
                "value": None, "status": "unavailable", "error": str(exc),
                "sql": sql, "is_primary_key": is_primary_key,
                "implementation": "deterministic_sql_unique_count", "required_measurement": bool(is_primary_key),
            }

    def _referential_integrity(
        self,
        *,
        child_fqn: str,
        child_column: str,
        parent_fqn: str,
        parent_column: str,
    ) -> dict:
        child_col = self._quote(child_column)
        parent_col = self._quote(parent_column)
        sql = (
            f"SELECT COUNT(*) FROM {child_fqn} c "
            f"LEFT JOIN {parent_fqn} p ON c.{child_col} = p.{parent_col} "
            f"WHERE c.{child_col} IS NOT NULL AND p.{parent_col} IS NULL"
        )
        try:
            value = self._scalar(
                sql, allowed_tables={child_fqn, parent_fqn},
                table_columns={child_fqn: {child_column}, parent_fqn: {parent_column}},
            )
            return {
                "object": child_fqn,
                "metric": "REFERENTIAL_INTEGRITY_COUNT",
                "column": child_column,
                "referenced_object": parent_fqn,
                "referenced_column": parent_column,
                "value": value,
                "status": "success",
                "sql": sql,
                "is_primary_key": False,
                "implementation": "deterministic_referential_check",
                "required_measurement": True,
            }
        except Exception as exc:
            return {
                "object": child_fqn,
                "metric": "REFERENTIAL_INTEGRITY_COUNT",
                "column": child_column,
                "referenced_object": parent_fqn,
                "referenced_column": parent_column,
                "value": None,
                "status": "unavailable",
                "error": str(exc),
                "sql": sql,
                "is_primary_key": False,
                "implementation": "deterministic_referential_check",
                "required_measurement": True,
            }

    def _execute_quality_batch(
        self, table_fqn: str, columns: list[str], *, batch_index: int = 0
    ) -> tuple[dict[str, object], str | None, str]:
        """Measure row/null counts for many columns in one governed SELECT.

        Returning raw scalar aliases keeps the batching layer easy to test without
        opening a live Snowflake session. The SQL has no type-specific operations:
        COUNT_IF(column IS NULL) works for nullable scalar and semi-structured fields.
        """
        selected = list(columns)
        projection = ['COUNT(*) AS "Q_ROW_COUNT"']
        for index, column in enumerate(selected):
            quoted = self._quote(column)
            projection.append(f'COALESCE(COUNT_IF({quoted} IS NULL), 0) AS "Q_NULL_COUNT_{index}"')
            projection.append(
                f'100.0 * COALESCE(COUNT_IF({quoted} IS NULL), 0) '
                f'/ NULLIF(COUNT(*), 0) AS "Q_NULL_PERCENT_{index}"'
            )
        sql = f"SELECT {', '.join(projection)} FROM {table_fqn}"
        gateway = self.gateway or SnowflakeExecutionGateway(self.connection)
        result = gateway.execute(
            sql,
            allowed_tables={table_fqn},
            table_columns={table_fqn: set(selected)},
            allowed_statement_types={"SELECT"},
            strict_columns=True,
        )
        if not result.rows:
            raise ValueError("Batched data-quality query returned no row")
        names = [str(name).strip('"').upper() for name in (result.columns or [])]
        row = result.rows[0]
        if not names:
            # Some DB connector wrappers don't expose cursor.description consistently.
            names = ["Q_ROW_COUNT"] + [part for i in range(len(selected)) for part in (f"Q_NULL_COUNT_{i}", f"Q_NULL_PERCENT_{i}")]
        values = {name: row[index] for index, name in enumerate(names) if index < len(row)}
        if "Q_ROW_COUNT" not in values:
            raise ValueError("Batched data-quality query omitted Q_ROW_COUNT")
        return values, getattr(result, "query_id", None), sql

    def _batched_table_metrics(
        self, table_fqn: str, profile, *, primary_keys: list[str] | None = None
    ) -> list[dict]:
        """Run required row/null checks with bounded, resilient batched SQL calls.

        A failing wide projection is recursively split to isolate a column-specific
        issue. Only the smallest failing unit falls back to scalar SQL; this avoids
        turning one problematic field into hundreds of avoidable Snowflake round
        trips. Connection/authorization failures are recorded as unavailable without
        retrying every column.
        """
        columns = list(getattr(profile, "columns", []) or []) if profile is not None else []
        if not columns:
            return [self._row_count(table_fqn)]

        batch_size = max(1, int(os.getenv("DATA_QUALITY_BATCH_COLUMNS", "80")))
        results: list[dict] = []
        observed_row_counts: list[int] = []
        row_count_recorded = False
        key_set = {str(key).casefold() for key in (primary_keys or [])}
        batches = [columns[i:i + batch_size] for i in range(0, len(columns), batch_size)]
        fatal_markers = (
            "insufficient privileges", "not authorized", "permission denied",
            "authentication", "connection refused", "network error",
            "warehouse is suspended", "session is no longer valid", "timed out",
        )

        def record_unavailable(column, error: Exception) -> None:
            nonlocal row_count_recorded
            is_primary_key = str(column.name).casefold() in key_set
            for metric in ("NULL_PERCENT", "NULL_COUNT"):
                quoted = self._quote(str(column.name))
                expression = (
                    f"100.0 * COALESCE(COUNT_IF({quoted} IS NULL), 0) / NULLIF(COUNT(*), 0)"
                    if metric == "NULL_PERCENT" else f"COALESCE(COUNT_IF({quoted} IS NULL), 0)"
                )
                sql = f"SELECT {expression} FROM {table_fqn}"
                results.append({
                    "object": table_fqn, "metric": metric, "column": str(column.name),
                    "value": None, "status": "unavailable", "error": str(error), "sql": sql,
                    "is_primary_key": is_primary_key, "implementation": "deterministic_sql_null_metric",
                    "required_measurement": True,
                })
            if not row_count_recorded and not results:
                results.append(self._row_count(table_fqn))
                row_count_recorded = True

        def measure_batch(batch_columns, batch_index: int) -> None:
            nonlocal row_count_recorded
            names = [str(column.name) for column in batch_columns]
            try:
                values, query_id, sql = self._execute_quality_batch(
                    table_fqn, names, batch_index=batch_index
                )
                row_count = values.get("Q_ROW_COUNT")
                if row_count is None:
                    raise ValueError("Batched query returned a null row count")
                observed_row_counts.append(int(row_count))
                if not row_count_recorded:
                    results.append({
                        "object": table_fqn, "metric": "ROW_COUNT", "column": "*",
                        "value": int(row_count), "status": "success", "sql": sql,
                        "query_id": query_id, "implementation": "batched_sql_quality_scan",
                        "required_measurement": True,
                    })
                    row_count_recorded = True
                for index, column in enumerate(batch_columns):
                    count_alias = f"Q_NULL_COUNT_{index}"
                    percent_alias = f"Q_NULL_PERCENT_{index}"
                    if count_alias not in values or percent_alias not in values:
                        raise ValueError(f"Batched quality query omitted expected aliases for column {column.name!r}")
                    is_primary_key = str(column.name).casefold() in key_set
                    for metric, value in (("NULL_COUNT", values.get(count_alias)), ("NULL_PERCENT", values.get(percent_alias))):
                        results.append({
                            "object": table_fqn, "metric": metric, "column": str(column.name),
                            "value": value, "status": "success" if value is not None else "unavailable",
                            "sql": sql, "query_id": query_id, "is_primary_key": is_primary_key,
                            "implementation": "batched_sql_quality_scan", "required_measurement": True,
                        })
            except Exception as exc:
                if any(marker in str(exc).casefold() for marker in fatal_markers):
                    if not row_count_recorded:
                        results.append(self._row_count(table_fqn))
                        row_count_recorded = True
                    for column in batch_columns:
                        record_unavailable(column, exc)
                    results.append({
                        "object": table_fqn, "metric": "BATCHED_NULL_SCAN_FALLBACK", "column": "*",
                        "value": None, "status": "skipped", "error": str(exc),
                        "implementation": "no_retry_operational_failure", "required_measurement": False,
                        "reason": "An operational Snowflake failure prevented the batched scan; per-column retries were suppressed.",
                    })
                    return

                # Split larger projections to isolate invalid/unsupported columns.
                # A one-column batch is the smallest reproducible unit and uses
                # deterministic scalar SQL as its final recovery path.
                if len(batch_columns) > 1:
                    midpoint = len(batch_columns) // 2
                    results.append({
                        "object": table_fqn, "metric": "BATCHED_NULL_SCAN_SPLIT", "column": ",".join(names),
                        "value": None, "status": "skipped", "error": str(exc),
                        "implementation": "recursive_column_batch_isolation", "required_measurement": False,
                        "reason": "A failed projection was split to isolate a column-specific or SQL-contract issue.",
                    })
                    measure_batch(batch_columns[:midpoint], batch_index * 2 + 1)
                    measure_batch(batch_columns[midpoint:], batch_index * 2 + 2)
                    return

                column = batch_columns[0]
                is_primary_key = str(column.name).casefold() in key_set
                fallback_results = [
                    self._null_metric_sql(metric, table_fqn, str(column.name), is_primary_key=is_primary_key)
                    for metric in ("NULL_PERCENT", "NULL_COUNT")
                ]
                results.extend(fallback_results)
                results.append({
                    "object": table_fqn, "metric": "BATCHED_NULL_SCAN_FALLBACK", "column": str(column.name),
                    "value": None, "status": "skipped", "error": str(exc),
                    "implementation": "deterministic_per_column_fallback", "required_measurement": False,
                    "reason": "The column-specific batched query failed; null checks were retried individually.",
                })

        for batch_index, batch_columns in enumerate(batches):
            measure_batch(batch_columns, batch_index)

        if observed_row_counts and len(set(observed_row_counts)) > 1:
            results.append({
                "object": table_fqn, "metric": "BATCH_ROW_COUNT_CONSISTENCY",
                "column": "*", "value": None, "status": "skipped",
                "required_measurement": False,
                "reason": "Row counts differed between bounded scans; the table may have changed during measurement.",
                "observed_row_counts": observed_row_counts,
            })
        results.append({
            "object": table_fqn, "metric": "EXTENDED_DMF_CHECKS_STATUS",
            "column": "*", "value": None, "status": "skipped",
            "implementation": "not_run_in_batched_mode", "required_measurement": False,
            "reason": "Extended per-column checks are available in DATA_QUALITY_MEASUREMENT_MODE=legacy; core null and row checks were batched.",
        })
        return results

    def assess_tables(
        self,
        tables: dict[str, str],
        source_profile=None,
        primary_keys: dict[str, list[str]] | None = None,
        relationships=None,
    ) -> list[dict]:
        if self.connection is None:
            return []
        results: list[dict] = []
        primary_keys = {str(k).lower(): list(v) for k, v in (primary_keys or {}).items()}
        profile_lookup = {t.name.lower(): t for t in (source_profile.tables if source_profile else [])}

        for logical_name, table_fqn in tables.items():
            profile = profile_lookup.get(logical_name.lower())
            # Curated mart objects may not share logical names with source
            # profile tables. In that case construct the minimum column profile
            # from the mart object metadata so DMFs still cover the persisted
            # curated object.
            if profile is None and source_profile is not None:
                try:
                    for candidate in source_profile.tables:
                        if str(candidate.name).lower() == str(logical_name).lower():
                            profile = candidate
                            break
                except Exception:
                    profile = None
            measurement_mode = os.getenv("DATA_QUALITY_MEASUREMENT_MODE", "batched").strip().lower()
            if measurement_mode not in {"batched", "legacy"}:
                measurement_mode = "batched"
            if measurement_mode == "batched":
                results.extend(self._batched_table_metrics(
                    table_fqn, profile, primary_keys=primary_keys.get(logical_name.lower(), [])
                ))
            else:
                results.append(self._row_count(table_fqn))
            if profile and measurement_mode == "legacy":
                key_set = {str(k).lower() for k in primary_keys.get(logical_name.lower(), [])}
                for column in profile.columns:
                    quoted = self._quote(column.name)
                    dtype = str(column.data_type or "")
                    is_pk = column.name.lower() in key_set

                    # Use system DMFs only where the profile supports their type
                    # contract. BOOLEAN and other unsupported/ambiguous types get
                    # equivalent deterministic SQL measurements instead of a
                    # guaranteed-invalid DMF invocation that can block the run.
                    if self._supports_null_dmf_type(dtype):
                        results.append(self._dmf("NULL_PERCENT", table_fqn, quoted, column.name, is_primary_key=is_pk))
                        results.append(self._dmf("NULL_COUNT", table_fqn, quoted, column.name, is_primary_key=is_pk))
                    else:
                        results.append(self._null_metric_sql("NULL_PERCENT", table_fqn, column.name, is_primary_key=is_pk))
                        results.append(self._null_metric_sql("NULL_COUNT", table_fqn, column.name, is_primary_key=is_pk))

                    if self._is_string_type(dtype):
                        results.append(self._dmf("INVALID_NUMERIC_TYPE_CAST_PERCENT", table_fqn, quoted, column.name, is_primary_key=is_pk))
                        for metric in self.STRING_METRICS:
                            results.append(self._dmf(metric, table_fqn, quoted, column.name, is_primary_key=is_pk))
                    elif self._is_numeric_type(dtype):
                        for metric in self.NUMERIC_METRICS:
                            results.append(self._dmf(metric, table_fqn, quoted, column.name, is_primary_key=is_pk))
                    elif self._is_datetime_type(dtype):
                        results.append(self._dmf("FUTURE_TIMESTAMP_PERCENT", table_fqn, quoted, column.name, is_primary_key=is_pk))

            keys = primary_keys.get(logical_name.lower(), [])
            if keys:
                key_types = {}
                if profile is not None:
                    for key in keys:
                        key_profile = next((c for c in profile.columns if c.name.casefold() == key.casefold()), None)
                        if key_profile is not None:
                            key_types[key] = str(key_profile.data_type or "")
                results.append(self._duplicate_count(
                    table_fqn, keys, is_primary_key=True, key_types=key_types,
                    use_system_dmf=(os.getenv("DATA_QUALITY_MEASUREMENT_MODE", "batched").strip().lower() == "legacy"),
                ))
                if len(keys) == 1 and profile is not None:
                    key_profile = next((c for c in profile.columns if c.name.casefold() == keys[0].casefold()), None)
                    if key_profile is not None and not self._is_string_type(key_profile.data_type):
                        results.append(self._unique_count(
                            table_fqn, keys[0], is_primary_key=True,
                            data_type=key_types.get(keys[0], ""),
                            use_system_dmf=(os.getenv("DATA_QUALITY_MEASUREMENT_MODE", "batched").strip().lower() == "legacy"),
                        ))

        if relationships:
            for rel in relationships:
                # Source profiling emits RelationshipCandidate(left_table/left_column,
                # right_table/right_column), while the later mart planner emits
                # relationships with source_object/target_object and source_key/
                # target_key. Accept both contracts here; normalization runs before
                # a MartPlan exists, so assuming only the latter crashes the live flow.
                left_name = getattr(rel, "source_object", None) or getattr(rel, "left_table", None)
                right_name = getattr(rel, "target_object", None) or getattr(rel, "right_table", None)
                if not left_name or not right_name:
                    continue
                left_fqn = tables.get(str(left_name).lower())
                right_fqn = tables.get(str(right_name).lower())
                if not left_fqn or not right_fqn:
                    continue

                source_key = getattr(rel, "source_key", None)
                target_key = getattr(rel, "target_key", None)
                if not source_key:
                    left_column = getattr(rel, "left_column", None)
                    source_key = [left_column] if left_column else []
                if not target_key:
                    right_column = getattr(rel, "right_column", None)
                    target_key = [right_column] if right_column else []
                # Normalize strings and tuple/list-valued keys to a common shape.
                source_key = [source_key] if isinstance(source_key, str) else list(source_key or [])
                target_key = [target_key] if isinstance(target_key, str) else list(target_key or [])
                if len(source_key) != 1 or len(target_key) != 1:
                    continue

                rel_type = str(
                    getattr(rel, "relationship_type", None)
                    or getattr(rel, "cardinality", "")
                ).lower().replace("-", "_").replace(" ", "_")
                if rel_type in {"many_to_one", "many_to_one.value"}:
                    child_fqn, child_col, parent_fqn, parent_col = left_fqn, source_key[0], right_fqn, target_key[0]
                elif rel_type in {"one_to_many", "one_to_many.value"}:
                    child_fqn, child_col, parent_fqn, parent_col = right_fqn, target_key[0], left_fqn, source_key[0]
                else:
                    child_fqn, child_col, parent_fqn, parent_col = left_fqn, source_key[0], right_fqn, target_key[0]
                results.append(self._referential_integrity(child_fqn=child_fqn, child_column=child_col, parent_fqn=parent_fqn, parent_column=parent_col))
        return results

    def assess(self, state, database: str, schema: str) -> list[dict]:
        if self.connection is None or state.mart_plan is None:
            return []
        tables = {
            obj.name.lower(): f'{self._quote(database)}.{self._quote(schema)}.{self._quote(obj.physical_name or obj.name)}'
            for obj in state.mart_plan.objects
        }
        primary_keys = {obj.name.lower(): obj.primary_keys for obj in state.mart_plan.objects}
        # Build a curated-only profile from MartPlan metadata when source
        # profiling names do not match logical mart names. This keeps DMF
        # coverage attached to the actual persisted columns.
        base_tables = list(state.source_profile.tables) if state.source_profile is not None else []
        known = {t.name.lower() for t in base_tables}
        missing = [obj for obj in state.mart_plan.objects if obj.name.lower() not in known]
        if missing:
            try:
                extra_tables = []
                for obj in missing:
                    extra_tables.append(type("MartProfile", (), {"name": obj.name, "columns": list(getattr(obj, "columns", []) or [])})())
                profile = type("Profile", (), {"tables": base_tables + extra_tables})()
            except Exception:
                profile = state.source_profile
        else:
            profile = state.source_profile
        return self.assess_tables(
            tables,
            source_profile=profile,
            primary_keys=primary_keys,
            relationships=state.mart_plan.relationships,
        )
