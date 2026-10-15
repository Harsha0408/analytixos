from __future__ import annotations

import re
import os
from dataclasses import dataclass, field


_WRITE_TYPES = {
    "INSERT", "UPDATE", "DELETE", "MERGE", "DROP", "ALTER", "TRUNCATE",
    "CREATE", "REPLACE", "GRANT", "REVOKE", "CALL", "COPY", "PUT", "GET",
    "REMOVE", "USE",
}
_TABLE_AFTER = re.compile(
    r"\b(?:FROM|JOIN|USING|INTO|MERGE\s+INTO|TABLE(?:\s+IF\s+NOT\s+EXISTS)?)\s+((?:\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\.\s*(?:\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)){0,2})",
    re.IGNORECASE,
)
_ALIAS = re.compile(
    r"\b(?:FROM|JOIN)\s+((?:\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)(?:\s*\.\s*(?:\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)){0,2})\s+(?:AS\s+)?(\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)",
    re.IGNORECASE,
)
_QUALIFIED_COLUMN = re.compile(r"(\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)\s*\.\s*(\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)")


def _unquote(value: str) -> str:
    value = value.strip()
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1].replace('""', '"')
    return value


def _norm_table(value: str) -> str:
    parts = [_unquote(p.strip()) for p in value.split(".")]
    return ".".join(p.lower() for p in parts)


@dataclass(frozen=True)
class SQLReference:
    table: str
    column: str
    # True only when an unqualified identifier in ORDER BY refers to an
    # explicit SELECT-list alias in the same query scope. Such references are
    # query output names, not physical source columns, and must not be checked
    # against the source table catalog.
    is_select_output_alias: bool = False


@dataclass
class SQLAnalysis:
    statement_type: str
    tables: list[str] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)
    columns: list[SQLReference] = field(default_factory=list)
    parser: str = "lexical"


def _sqlglot_table_name_without_alias(table) -> str:
    """Render only a table's qualified identifier, never its FROM/JOIN alias.

    SQLGlot attaches aliases to ``exp.Table`` nodes. Calling ``table.sql()``
    directly can therefore produce values such as ``DB.SCHEMA.TABLE AS C``;
    those are expressions, not catalog identifiers, and cannot match an exact
    approved-table entry. Copying the node and removing its alias preserves
    Snowflake quoting while isolating the actual object name.
    """
    table_ref = table.copy()
    table_ref.set("alias", None)
    return table_ref.sql(dialect="snowflake", identify=False)


def _normalize_bind_placeholders_for_parser(sql: str) -> str:
    """Convert driver %s placeholders to SQLGlot-compatible ? markers.

    Only replace placeholders outside single-quoted strings and
    double-quoted identifiers. The returned SQL is for parsing only;
    execution must use the original SQL and bound parameters.
    """
    result = []
    i = 0
    quote = None

    while i < len(sql):
        char = sql[i]

        if quote is not None:
            result.append(char)

            # SQL escapes quotes by doubling them.
            if char == quote:
                if i + 1 < len(sql) and sql[i + 1] == quote:
                    result.append(sql[i + 1])
                    i += 2
                    continue
                quote = None

            i += 1
            continue

        if char in ("'", '"'):
            quote = char
            result.append(char)
            i += 1
            continue

        if sql.startswith("%s", i):
            result.append("?")
            i += 2
            continue

        result.append(char)
        i += 1

    return "".join(result)



class SQLGuard:
    """SQL policy gate. AST parsing is mandatory unless fallback is explicitly enabled.

    The lexical parser is intentionally opt-in for constrained tests/offline development;
    production must install the declared sqlglot dependency.
    """

    def __init__(self, *, allow_lexical_fallback: bool | None = None):
        if allow_lexical_fallback is None:
            allow_lexical_fallback = os.getenv("SNOWFLAKE_SQL_ALLOW_LEXICAL_FALLBACK", "0") == "1"
        self.allow_lexical_fallback = bool(allow_lexical_fallback)

    def analyze(self, sql: str) -> SQLAnalysis:
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError("SQL must be a non-empty string")
        text = sql.strip()
        if text.endswith(";"):
            text = text[:-1].rstrip()
        if ";" in text or "--" in text or "/*" in text or "*/" in text:
            raise ValueError("SQL comments and multi-statement syntax are not permitted")

        try:
            from sqlglot import exp, parse_one

            parser_text = _normalize_bind_placeholders_for_parser(text)
            tree = parse_one(parser_text, read="snowflake")
            node_name = tree.__class__.__name__.upper()
            statement_type = "SELECT" if node_name in {"SELECT", "WITH", "UNION", "INTERSECT", "EXCEPT"} else node_name
            tables: list[str] = []
            cte_names = set()
            for cte in tree.find_all(exp.CTE):
                alias = cte.alias_or_name
                if alias:
                    cte_names.add(alias.lower())
            for table in tree.find_all(exp.Table):
                name = _sqlglot_table_name_without_alias(table)
                norm = _norm_table(name)
                if norm.split(".")[-1] in cte_names:
                    continue
                if norm not in tables:
                    tables.append(norm)
            aliases: dict[str, str] = {}
            for table in tree.find_all(exp.Table):
                alias = table.alias_or_name
                if not alias:
                    continue
                table_name = _norm_table(_sqlglot_table_name_without_alias(table))
                if table_name.split(".")[-1] in cte_names:
                    continue
                aliases[alias.lower()] = table_name
            columns: list[SQLReference] = []

            def identifier_key(identifier) -> tuple[str, str] | None:
                if identifier is None:
                    return None
                name = getattr(identifier, "name", None)
                if not name:
                    return None
                quoted = bool(getattr(identifier, "args", {}).get("quoted", False))
                # Snowflake folds unquoted identifiers to uppercase, but keeps
                # quoted identifiers case-sensitive. Keeping the two namespaces
                # separate prevents a quoted alias from authorizing a different
                # unquoted identifier with the same spelling.
                return ("quoted", str(name)) if quoted else ("unquoted", str(name).upper())

            def select_output_aliases(select_node) -> set[tuple[str, str]]:
                output = set()
                for projection in getattr(select_node, "expressions", []) or []:
                    alias_identifier = getattr(projection, "args", {}).get("alias")
                    key = identifier_key(alias_identifier)
                    if key is not None:
                        output.add(key)
                return output

            for col in tree.find_all(exp.Column):
                name = col.name
                table = col.table or ""
                if not name or name == "*":
                    continue
                is_select_output_alias = False
                # A selected expression alias is valid in ORDER BY. Resolve it
                # against the nearest SELECT scope; never globally whitelist an
                # alias or allow it to masquerade as a physical column in WHERE,
                # JOIN, or another query scope.
                if not table and col.find_ancestor(exp.Order) is not None:
                    select_node = col.find_ancestor(exp.Select)
                    if select_node is not None:
                        is_select_output_alias = identifier_key(col.this) in select_output_aliases(select_node)
                columns.append(SQLReference(
                    table=aliases.get(table.lower(), table.lower()),
                    column=name,
                    is_select_output_alias=is_select_output_alias,
                ))
            return SQLAnalysis(
                statement_type=statement_type,
                tables=tables,
                aliases=aliases,
                columns=columns,
                parser="sqlglot",
            )
        except ImportError as exc:
            if not self.allow_lexical_fallback:
                raise RuntimeError(
                    "sqlglot is required for governed SQL execution. Install the declared dependency; "
                    "set SNOWFLAKE_SQL_ALLOW_LEXICAL_FALLBACK=1 only for explicitly constrained offline tests."
                ) from exc
            return self._lexical_analyze(text)
        except Exception as exc:
            raise ValueError(f"SQL parsing failed: {exc}") from exc

    def _lexical_analyze(self, text: str) -> SQLAnalysis:
        if not re.match(r"^(SELECT|WITH|CREATE|ALTER|INSERT|UPDATE|DELETE|MERGE)\b", text, re.I):
            raise ValueError("Unsupported SQL statement")
        first = re.match(r"^([A-Z]+)", text, re.I)
        statement_type = first.group(1).upper() if first else "UNKNOWN"
        if statement_type == "WITH":
            statement_type = "SELECT"
        if statement_type == "SELECT" and re.search(
            r"\b(?:INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|CALL|COPY|PUT|GET|REMOVE|USE)\b",
            text,
            re.I,
        ):
            raise ValueError("Generated SQL contains a write or administrative operation")
        tables = []
        # Lexical fallback must treat CTE names as query-local relations, not
        # physical catalog tables. Keep the detection narrow: a candidate must
        # be declared by WITH/leading CTE comma and followed by AS (.
        cte_names = {
            _unquote(match.group(1)).lower()
            for match in re.finditer(
                r"(?:\bWITH\s+|,\s*)(\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_$]*)\s+AS\s*\(",
                text,
                flags=re.IGNORECASE,
            )
        }
        table_matches = list(_TABLE_AFTER.finditer(text))
        masked = list(text)
        for match in table_matches:
            norm = _norm_table(match.group(1))
            if norm.split(".")[-1] in cte_names:
                continue
            if norm not in tables:
                tables.append(norm)
            # Fully-qualified table identifiers contain dots that resemble
            # qualified-column syntax to a lexical fallback. Mask only the
            # table token before extracting column references.
            for index in range(match.start(1), match.end(1)):
                masked[index] = " "
        aliases: dict[str, str] = {}
        for match in _ALIAS.finditer(text):
            table = _norm_table(match.group(1))
            alias = _unquote(match.group(2)).lower()
            if alias not in {"where", "group", "order", "limit", "left", "right", "inner", "outer", "on", "join", "cross", "full", "natural"}:
                aliases[alias] = table
        columns: list[SQLReference] = []
        # A schema-qualified Snowflake function such as SNOWFLAKE.CORE.NULL_PERCENT(...)
        # is not a table.column reference. Mask that callable token before the
        # conservative lexical column scan to avoid false catalog violations.
        masked_text = "".join(masked)
        masked_text = re.sub(
            r"\b(?:[A-Za-z_][A-Za-z0-9_$]*\s*\.\s*){2}[A-Za-z_][A-Za-z0-9_$]*\s*\(",
            "FUNCTION(",
            masked_text,
            flags=re.IGNORECASE,
        )
        for match in _QUALIFIED_COLUMN.finditer(masked_text):
            left, right = _unquote(match.group(1)), _unquote(match.group(2))
            if left.lower() in {"select", "from", "join", "group", "order", "by", "where", "and", "or", "on"}:
                continue
            columns.append(SQLReference(table=aliases.get(left.lower(), left.lower()), column=right))
        return SQLAnalysis(statement_type=statement_type, tables=tables, aliases=aliases, columns=columns)

    @staticmethod
    def _table_allowed(table: str, allowed: set[str]) -> bool:
        # Exact catalog matching only. Basename/suffix matching can let a table
        # from another database or schema masquerade as an approved relation.
        return _norm_table(table) in {_norm_table(item) for item in allowed}

    def validate(
        self,
        sql: str,
        *,
        allowed_tables: set[str] | None = None,
        table_columns: dict[str, set[str]] | None = None,
        database: str | None = None,
        schema: str | None = None,
        allowed_statement_types: set[str] | None = None,
        strict_columns: bool = False,
    ) -> SQLAnalysis:
        analysis = self.analyze(sql)
        allowed_statement_types = allowed_statement_types or {"SELECT"}
        allowed_statement_types = {str(t).upper() for t in allowed_statement_types}
        if analysis.statement_type not in allowed_statement_types:
            raise ValueError(f"Only SELECT-style read-only SQL is permitted; statement type {analysis.statement_type} is not permitted")

        allowed_norm = {_norm_table(t) for t in (allowed_tables or set())}
        for table in analysis.tables:
            parts = table.split(".")
            if database and len(parts) >= 3 and parts[-3] != database.lower():
                raise ValueError(f"SQL references database outside project scope: {table}")
            table_is_approved = self._table_allowed(table, allowed_norm)
            # The execution schema scopes the output/default namespace. A governed
            # CTAS may legitimately read a different schema (for example BRONZE)
            # while writing CURATED. Such cross-schema access is allowed only when
            # the exact physical source table is explicitly catalog-approved.
            if schema and len(parts) >= 2 and parts[-2] != schema.lower() and not table_is_approved:
                raise ValueError(f"SQL references schema outside project scope: {table}")
            if allowed_tables is not None and not table_is_approved:
                raise ValueError(f"SQL references table outside approved catalog: {table}")

        if strict_columns and table_columns is not None:
            normalized_columns = {_norm_table(k): {str(c).lower() for c in v} for k, v in table_columns.items()}
            table_union = set().union(*normalized_columns.values()) if normalized_columns else set()
            referenced_tables = set(analysis.tables)
            for ref in analysis.columns:
                if ref.is_select_output_alias:
                    # The selected alias was proven to exist in this SELECT
                    # scope. SQL execution still validates its actual meaning;
                    # this merely avoids misclassifying it as a catalog column.
                    continue
                if not ref.table:
                    # With one referenced table, unqualified columns can be validated safely.
                    if len(referenced_tables) == 1:
                        only_table = next(iter(referenced_tables))
                        cols = normalized_columns.get(only_table, normalized_columns.get(only_table.split(".")[-1], set()))
                        if ref.column.lower() not in cols:
                            raise ValueError(f"SQL references unknown column: {ref.column}")
                    elif ref.column.lower() not in table_union:
                        raise ValueError(f"SQL references unknown column: {ref.column}")
                    continue
                table = _norm_table(ref.table)
                cols = normalized_columns.get(table, normalized_columns.get(table.split(".")[-1]))
                if cols is None:
                    # A qualified physical reference must resolve to a catalog
                    # entry; never fall back to a same-named table in another scope.
                    raise ValueError(f"SQL column reference cannot be resolved against the supplied catalog: {ref.table}.{ref.column}")
                if ref.column.lower() not in cols:
                    raise ValueError(f"SQL references unknown column: {ref.table}.{ref.column}")
        return analysis
