from __future__ import annotations

from dataclasses import dataclass
import logging
import time
import os
import inspect
import re
from pathlib import Path

from app.services.security.sql_guard import SQLGuard, _norm_table
from app.services.observability.metrics import get_metrics_registry


@dataclass
class SQLExecutionResult:
    query_id: str | None
    rows: list[tuple]
    columns: list[str]
    rowcount: int | None = None
    duration_ms: float = 0.0


logger = logging.getLogger(__name__)


class SnowflakeExecutionGateway:
    """Single policy-enforced execution boundary for Snowflake SQL."""

    def __init__(self, connection, *, allowed_tables: set[str] | None = None, require_allowlist: bool | None = None):
        self.connection = connection
        self.guard = SQLGuard()
        # Central policy is loaded once at the execution boundary. A per-call
        # allowlist can further narrow this set, but cannot expand it.
        configured = os.getenv("SNOWFLAKE_ALLOWED_TABLES", "")
        env_policy = {_norm_table(x.strip()) for x in configured.split(",") if x.strip()}
        constructor_policy = {_norm_table(str(x).strip()) for x in allowed_tables} if allowed_tables is not None else None
        self.central_policy_configured = bool(env_policy) or constructor_policy is not None
        if env_policy and constructor_policy is not None:
            self.policy_allowed_tables = env_policy & constructor_policy
        elif env_policy:
            self.policy_allowed_tables = env_policy
        else:
            self.policy_allowed_tables = constructor_policy or set()
        self.require_allowlist = (os.getenv("SNOWFLAKE_SQL_REQUIRE_ALLOWLIST", "1") == "1") if require_allowlist is None else bool(require_allowlist)
        self.require_column_catalog = os.getenv("SNOWFLAKE_SQL_REQUIRE_COLUMN_CATALOG", "1") == "1"

    def drop_project_owned_object(
        self,
        *,
        database: str,
        schema: str,
        name: str,
        kind: str,
        project_id: str,
    ) -> SQLExecutionResult:
        """Drop one explicitly scoped, generated project artifact.

        This method exists for the opt-in retention worker. It does not accept
        arbitrary SQL; it validates identifiers, object type and project prefix,
        constructs the DROP statement, and passes it through the common gateway.
        """
        identifier = re.compile(r"^[A-Z_][A-Z0-9_$]*$")
        database, schema, name = (str(value).upper() for value in (database, schema, name))
        project_id = str(project_id).upper()
        kind = " ".join(str(kind).upper().split())
        allowed_kinds = {"TABLE", "VIEW", "DYNAMIC TABLE", "MATERIALIZED VIEW"}
        if any(not identifier.fullmatch(value) for value in (database, schema, name, project_id)):
            raise ValueError("Unsafe identifier in project-scoped cleanup request")
        if not name.startswith(project_id + "_"):
            raise PermissionError("Refusing to delete an object outside its canonical project prefix")
        if kind not in allowed_kinds:
            raise ValueError(f"Unsupported project-owned object kind: {kind}")
        qualified = f"{database}.{schema}.{name}"
        sql = f'DROP {kind} IF EXISTS "{database}"."{schema}"."{name}"'
        return self.execute(
            sql,
            allowed_tables={qualified},
            database=database,
            schema=schema,
            allowed_statement_types={"DROP"},
            _project_owned_ddl_project_id=project_id,
        )

    def execute(
        self,
        sql: str,
        *,
        params=None,
        allowed_tables: set[str] | None = None,
        table_columns: dict[str, set[str]] | None = None,
        database: str | None = None,
        schema: str | None = None,
        allowed_statement_types: set[str] | None = None,
        strict_columns: bool = False,
        max_sql_length: int | None = None,
        max_rows: int | None = None,
        _project_owned_ddl_project_id: str | None = None,
    ) -> SQLExecutionResult:
        if self.connection is None:
            raise RuntimeError("Snowflake connection is not configured")
        sql_limit = int(max_sql_length or os.getenv("SNOWFLAKE_MAX_SQL_LENGTH", "200000"))
        if len(sql) > sql_limit:
            raise ValueError(f"SQL exceeds configured maximum length of {sql_limit} characters")
        # Analyze once at the boundary so allowlist policy is mandatory for every
        # query that touches a relation. Table-free metadata/Cortex statements can run
        # without a table allowlist, but no table read can.
        analysis = self.guard.analyze(sql)
        requested = {_norm_table(str(x).strip()) for x in (allowed_tables or set()) if str(x).strip()}

        # Retention cleanup is allowed to drop one exact, generated artifact when
        # its canonical project prefix and fully qualified name are all validated.
        # This is a separate maintenance authorization, not a relaxation of read
        # access or of ordinary generated SQL. The helper below is the only caller.
        project_scoped_drop = False
        if _project_owned_ddl_project_id is not None:
            project_id = str(_project_owned_ddl_project_id).upper()
            project_id_pattern = r"^[A-Z_][A-Z0-9_$]*$"
            if (
                analysis.statement_type != "DROP"
                or not re.fullmatch(project_id_pattern, project_id)
                or len(analysis.tables) != 1
                or not database
                or not schema
                or len(requested) != 1
            ):
                raise PermissionError("Project-scoped cleanup permits only one exactly scoped DROP of a project-owned artifact")
            requested_name = next(iter(requested))
            parts = requested_name.split(".")
            expected_prefix = _norm_table(f"{database}.{schema}.")
            if (
                len(parts) != 3
                or requested_name != _norm_table(f"{database}.{schema}.{parts[-1]}")
                or not requested_name.startswith(expected_prefix)
                or not parts[-1].upper().startswith(project_id + "_")
                or _norm_table(analysis.tables[0]) != requested_name
            ):
                raise PermissionError("Project-scoped cleanup target does not match its exact qualified identifier and project prefix")
            project_scoped_drop = True

        # CREATE SCHEMA references a namespace in SQLGlot's AST, but that target
        # is not a data table and must not be compared with SNOWFLAKE_ALLOWED_TABLES.
        # Treat it as a distinct, narrowly scoped DDL operation: the caller must
        # explicitly permit CREATE, supply database + schema, and allow exactly
        # the namespace named by the statement. This does not broaden table access.
        is_create_schema = bool(
            analysis.statement_type == "CREATE"
            and re.match(
                r"^\s*CREATE\s+(?:(?:OR\s+REPLACE)\s+)?(?:(?:TRANSIENT|TEMPORARY)\s+)?SCHEMA\b",
                sql,
                re.IGNORECASE,
            )
        )
        if is_create_schema:
            expected_namespace = _norm_table(f"{database}.{schema}") if database and schema else ""
            allowed_types = {str(t).upper() for t in (allowed_statement_types or set())}

            # SQLGlot versions differ in whether CREATE SCHEMA's namespace is
            # surfaced through analysis.tables. Parse this restricted DDL form
            # directly from its identifiers; do not mistake an empty AST table
            # list for proof that the requested namespace matches the SQL.
            identifier = r'(?:"(?:[^"]|"")+"|[A-Za-z_][A-Za-z0-9_$]*)'
            target_match = re.match(
                rf'^\s*CREATE\s+(?:(?:OR\s+REPLACE)\s+)?'
                rf'(?:(?:TRANSIENT|TEMPORARY)\s+)?SCHEMA'
                rf'(?:\s+IF\s+NOT\s+EXISTS)?\s+'
                rf'(?P<database>{identifier})\s*\.\s*'
                rf'(?P<schema>{identifier})\s*;?\s*$',
                sql,
                re.IGNORECASE,
            )

            def unquote_identifier(value: str) -> str:
                value = value.strip()
                if value.startswith('"') and value.endswith('"'):
                    return value[1:-1].replace('""', '"')
                return value

            parsed_targets = set()
            if target_match:
                sql_namespace = (
                    f"{unquote_identifier(target_match.group('database'))}."
                    f"{unquote_identifier(target_match.group('schema'))}"
                )
                parsed_targets.add(_norm_table(sql_namespace))

            if (
                not expected_namespace
                or "CREATE" not in allowed_types
                or requested != {expected_namespace}
                or parsed_targets != {expected_namespace}
            ):
                raise PermissionError(
                    "SQL execution denied: CREATE SCHEMA requires an explicit exact namespace scope "
                    "and CREATE statement permission; "
                    f"database={database!r}; schema={schema!r}; "
                    f"requested_allowlist={sorted(requested)}; parsed_targets={sorted(parsed_targets)}"
                )
            # Exact namespace validation below uses this per-call namespace scope.
            # Do not intersect it with the table-only central policy.
            effective_allowed = requested
        elif project_scoped_drop:
            # Ownership + exact relation scope is the maintenance authorization.
            # No SELECT/INSERT/UPDATE/DELETE or cross-object DDL can enter this path.
            effective_allowed = requested
        elif self.policy_allowed_tables:
            effective_allowed = requested & self.policy_allowed_tables if requested else set(self.policy_allowed_tables)
        elif self.central_policy_configured:
            effective_allowed = set()  # empty intersection means deny, not broaden
        else:
            effective_allowed = requested
        if analysis.tables and self.require_allowlist and not effective_allowed:
            # Do not log SQL text or bind values. The caller location and the
            # relation names are enough to identify a missing policy handoff.
            caller = inspect.currentframe().f_back
            call_site = "unknown"
            if caller is not None:
                call_site = f"{Path(caller.f_code.co_filename).name}:{caller.f_code.co_name}:{caller.f_lineno}"
            reason = (
                "central_policy_intersection_empty"
                if requested or self.central_policy_configured
                else "missing_per_call_allowlist"
            )
            logger.error(
                "snowflake_sql_policy_denied",
                extra={
                    "policy_reason": reason,
                    "call_site": call_site,
                    "statement_type": analysis.statement_type,
                    "referenced_tables": analysis.tables,
                    "requested_allowlist_count": len(requested),
                    "central_policy_configured": self.central_policy_configured,
                },
            )
            if reason == "central_policy_intersection_empty":
                raise ValueError(
                    "SQL references table outside approved catalog or central policy intersection is empty; "
                    f"call_site={call_site}; statement_type={analysis.statement_type}; "
                    f"referenced_tables={analysis.tables}"
                )
            raise PermissionError(
                "SQL execution denied: table-referencing SQL requires an effective "
                "central/per-call allowlist; "
                f"call_site={call_site}; statement_type={analysis.statement_type}; "
                f"referenced_tables={analysis.tables}"
            )
        if (
            self.require_column_catalog
            and analysis.statement_type == "SELECT"
            and analysis.tables
            and analysis.columns
            and table_columns is None
        ):
            raise PermissionError(
                "SQL execution denied: SELECT references columns but no physical column catalog was supplied"
            )
        self.guard.validate(
            sql,
            allowed_tables=effective_allowed if (effective_allowed or analysis.tables) else None,
            table_columns=table_columns,
            database=database,
            schema=schema,
            allowed_statement_types=allowed_statement_types,
            # Supplying a catalog means column validation is mandatory, irrespective
            # of a caller accidentally passing strict_columns=False.
            strict_columns=bool(strict_columns or table_columns is not None),
        )
        started = time.perf_counter()
        cursor = self.connection.cursor()
        execution_status = "failed"
        execution_result = None
        run_id = None
        run_stage = "unassigned"
        query_id = None
        control = None
        cost_ledger = None
        try:
            from app.services.observability.run_control import (
                RUN_CONTROL, current_run_id, current_stage,
            )
            control = RUN_CONTROL
            run_id = current_run_id()
            run_stage = current_stage()
            if run_id:
                control.check_cancelled(run_id)
                control.register_cursor(run_id, cursor)
                control.record(run_id, status="query_running", stage=run_stage)
            if os.getenv("ANALYTIXOS_COST_ACCOUNTING_ENABLED", "1").strip().lower() not in {"0", "false", "off", "no"}:
                from app.services.observability.cost_accounting import CostLedger
                cost_ledger = CostLedger()
            try:
                # The connector supports a per-query timeout; apply it when the
                # active cursor exposes that argument. Lightweight test doubles
                # and alternate DB-API cursors retain the compatible fallback.
                try:
                    timeout_seconds = max(1, int(os.getenv("SNOWFLAKE_QUERY_TIMEOUT_SECONDS", "120")))
                except ValueError:
                    timeout_seconds = 120
                supports_timeout = False
                try:
                    parameters = inspect.signature(cursor.execute).parameters
                    supports_timeout = "timeout" in parameters or any(
                        parameter.kind == inspect.Parameter.VAR_KEYWORD
                        for parameter in parameters.values()
                    )
                except (TypeError, ValueError):
                    supports_timeout = False
                if supports_timeout:
                    if params is not None:
                        cursor.execute(sql, params, timeout=timeout_seconds)
                    else:
                        cursor.execute(sql, timeout=timeout_seconds)
                else:
                    cursor.execute(sql, params) if params is not None else cursor.execute(sql)
            except Exception:
                elapsed = round((time.perf_counter() - started) * 1000, 3)
                try:
                    get_metrics_registry().observe_component("snowflake_query", "error", elapsed)
                except Exception:
                    pass
                raise
            # SELECTs are result-producing even when the cursor metadata is
            # incomplete (for example, with lightweight DB-API test doubles).
            # DDL/DML statements without a result description must not be
            # treated as failed merely because they do not return rows.
            raw_description = getattr(cursor, "description", None)
            try:
                description = list(raw_description) if raw_description is not None else []
            except (TypeError, ValueError):
                # MagicMock and non-DB-API cursor objects can expose a truthy
                # placeholder attribute without actually describing columns.
                description = []
            has_description = bool(description)
            has_result_set = analysis.statement_type == "SELECT" or has_description
            rows = []
            if has_result_set:
                fetchall = getattr(cursor, "fetchall", None)
                if callable(fetchall):
                    try:
                        fetched = fetchall()
                    except Exception as exc:
                        elapsed = round((time.perf_counter() - started) * 1000, 3)
                        query_id = getattr(cursor, "sfqid", None)
                        logger.exception(
                            "snowflake_sql_fetch_failed",
                            extra={"query_id": query_id, "duration_ms": elapsed},
                        )
                        try:
                            get_metrics_registry().observe_component("snowflake_query", "error", elapsed)
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"Snowflake statement executed, but result retrieval failed (query_id={query_id})"
                        ) from exc
                    if isinstance(fetched, (list, tuple)):
                        rows = list(fetched)
                    elif has_description:
                        exc = TypeError("non-tabular fetchall result")
                        elapsed = round((time.perf_counter() - started) * 1000, 3)
                        query_id = getattr(cursor, "sfqid", None)
                        logger.error(
                            "snowflake_sql_fetch_failed",
                            extra={"query_id": query_id, "duration_ms": elapsed},
                            exc_info=(type(exc), exc, exc.__traceback__),
                        )
                        try:
                            get_metrics_registry().observe_component("snowflake_query", "error", elapsed)
                        except Exception:
                            pass
                        raise RuntimeError(
                            f"Snowflake statement returned an unsupported result format (query_id={query_id})"
                        ) from exc
                    # Without result metadata, a lightweight adapter may expose
                    # fetchall() but not implement it. Leave rows empty so the
                    # compatibility fetchone fallback below can be used. A real
                    # result-fetch exception above is never swallowed.

                    # Preserve compatibility with DB-API cursors/adapters that
                    # provide the first row through fetchone() even after an
                    # empty fetchall(). A conforming cursor has been exhausted
                    # by fetchall(), so this returns None for a genuinely empty
                    # result set. Crucially, an exception from fetchall above is
                    # never replaced with a fallback result.
                    if not rows:
                        fetchone = getattr(cursor, "fetchone", None)
                        if callable(fetchone):
                            try:
                                row = fetchone()
                                rows = [row] if row is not None else []
                            except Exception as exc:
                                elapsed = round((time.perf_counter() - started) * 1000, 3)
                                logger.exception(
                                    "snowflake_sql_fetch_failed",
                                    extra={"query_id": getattr(cursor, "sfqid", None), "duration_ms": elapsed},
                                )
                                try:
                                    get_metrics_registry().observe_component("snowflake_query", "error", elapsed)
                                except Exception:
                                    pass
                                query_id = getattr(cursor, "sfqid", None)
                                raise RuntimeError(
                                    f"Snowflake statement executed, but result retrieval failed (query_id={query_id})"
                                ) from exc
                else:
                    fetchone = getattr(cursor, "fetchone", None)
                    if not callable(fetchone):
                        raise RuntimeError("Result-producing Snowflake statement has no supported fetch method")
                    try:
                        row = fetchone()
                        rows = [row] if row is not None else []
                    except Exception as exc:
                        elapsed = round((time.perf_counter() - started) * 1000, 3)
                        logger.exception(
                            "snowflake_sql_fetch_failed",
                            extra={"query_id": getattr(cursor, "sfqid", None), "duration_ms": elapsed},
                        )
                        try:
                            get_metrics_registry().observe_component("snowflake_query", "error", elapsed)
                        except Exception:
                            pass
                        query_id = getattr(cursor, "sfqid", None)
                        raise RuntimeError(
                            f"Snowflake statement executed, but result retrieval failed (query_id={query_id})"
                        ) from exc
            elif analysis.statement_type == "MERGE":
                # Some Snowflake/DB-API cursors expose MERGE row statistics via
                # fetchone() without setting cursor.description. These counts
                # are optional telemetry: a stats-fetch failure must not turn a
                # successfully executed write into an apparent failed write.
                fetchone = getattr(cursor, "fetchone", None)
                if callable(fetchone):
                    try:
                        row = fetchone()
                        rows = [row] if row is not None else []
                    except Exception:
                        logger.warning(
                            "snowflake_merge_statistics_unavailable",
                            extra={"query_id": getattr(cursor, "sfqid", None)},
                            exc_info=True,
                        )
                        rows = []

            row_limit = int(max_rows or os.getenv("SNOWFLAKE_MAX_RESULT_ROWS", "10000"))
            if len(rows) > row_limit:
                raise ValueError(f"Query result exceeds configured maximum of {row_limit} rows")
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            logger.info("snowflake_sql_execute", extra={"query_id": getattr(cursor, "sfqid", None), "duration_ms": duration_ms, "rowcount": getattr(cursor, "rowcount", None)})
            try:
                get_metrics_registry().observe_component("snowflake_query", "success", duration_ms)
            except Exception:
                pass
            execution_result = SQLExecutionResult(
                query_id=getattr(cursor, "sfqid", None),
                rows=rows,
                columns=[d[0] for d in description if isinstance(d, (tuple, list)) and d],
                rowcount=getattr(cursor, "rowcount", None),
                duration_ms=duration_ms,
            )
            execution_status = "success"
            return execution_result
        finally:
            query_id = getattr(cursor, "sfqid", None) or query_id
            try:
                close = getattr(cursor, "close", None)
                if callable(close):
                    close()
            finally:
                elapsed = round((time.perf_counter() - started) * 1000, 3)
                if control is not None and run_id:
                    try:
                        control.unregister_cursor(run_id, cursor)
                        control.record(
                            run_id,
                            status="query_completed" if execution_status == "success" else "query_failed",
                            stage=run_stage,
                            query_id=str(query_id) if query_id else None,
                            duration_ms=elapsed,
                            error_type=None if execution_status == "success" else "query_execution_error",
                        )
                    except Exception:
                        logger.debug("run_progress_record_failed", exc_info=True)
                if cost_ledger is not None:
                    try:
                        statement_match = re.search(r"^\s*(?:/\*.*?\*/\s*)*(SELECT|WITH|INSERT|UPDATE|DELETE|MERGE|COPY|CREATE|ALTER|DROP|CALL|SHOW|DESCRIBE|DESC|USE|TRUNCATE)\b", str(sql or ""), re.IGNORECASE | re.DOTALL)
                        statement_type = statement_match.group(1).upper() if statement_match else "OTHER"
                        operation = "cortex_ai" if re.search(r"\b(?:AI_COMPLETE|AI_CLASSIFY|AI_SENTIMENT|AI_TRANSLATE|AI_SUMMARIZE|AI_EXTRACT|AI_EMBED|AI_FILTER|AI_AGG)\s*\(", str(sql or ""), re.IGNORECASE) else "sql"
                        cost_ledger.record(
                            "query_observed", run_id=run_id or "unassigned",
                            stage=run_stage or "unassigned", query_id=str(query_id) if query_id else None,
                            operation=operation, statement_type=statement_type,
                            status=execution_status,
                            duration_ms=getattr(execution_result, "duration_ms", elapsed) if execution_result is not None else elapsed,
                            rowcount=getattr(execution_result, "rowcount", None) if execution_result is not None else None,
                        )
                    except Exception:
                        logger.debug("cost_usage_record_failed", exc_info=True)
