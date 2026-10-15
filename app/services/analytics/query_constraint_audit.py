"""Cost-efficient, schema-grounded guard for constraints explicitly stated by a user.

The audit does not generate SQL. It extracts only constraints that can be resolved
unambiguously from the question and discovered catalog/profile, then checks that
the generated SQL enforces them before it can reach the execution gateway.
"""
from __future__ import annotations

import re
from typing import Any

_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_NUMBER = r"(?:\$|€|£|₹)?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)"
_COMPARATORS = [
    (re.compile(r"\b(at least|no less than|greater than or equal to|greater than or equal|more than or equal to)\b|>=", re.I), "GTE"),
    (re.compile(r"\b(at most|no more than|less than or equal to|less than or equal)\b|<=", re.I), "LTE"),
    (re.compile(r"\b(greater than|more than|above|over|exceeds|exceeding)\b|(?<![<>=])>(?!=)", re.I), "GT"),
    (re.compile(r"\b(less than|fewer than|below|under)\b|(?<![<>=])<(?!=)", re.I), "LT"),
    (re.compile(r"\b(equal to|equals?|exactly)\b|(?<![<>=])=(?!=)", re.I), "EQ"),
]
_NUMERIC_TYPES = ("NUMBER", "DECIMAL", "NUMERIC", "INT", "FLOAT", "DOUBLE", "REAL", "FIXED")
_FILTER_CUE = re.compile(r"\b(where|with|through|via|using|from|only|include|including|for|is|equals?|matching|having|greater|less|above|below|under|over|exceeds?)\b", re.I)
_STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "in", "on", "by", "for"}


def _words(value: Any) -> list[str]:
    return [word.casefold() for word in _WORD.findall(str(value or ""))]


def _stem_word(word: str) -> str:
    """Small lexical normalizer for common inflections; no domain vocabulary."""
    token = str(word or "").casefold()
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            token = token[:-len(suffix)]
            break
    if len(token) > 5 and token.endswith("e"):
        token = token[:-1]
    return token


def _column_numeric(column: dict) -> bool:
    dtype = str(column.get("type", "")).upper()
    return any(token in dtype for token in _NUMERIC_TYPES)


def _catalog_columns(catalog: dict) -> list[tuple[dict, dict]]:
    return [
        (obj, column)
        for obj in (catalog.get("objects", []) or [])
        for column in (obj.get("columns", []) or [])
        if column.get("name")
    ]


def _best_measure_column(context: str, catalog: dict) -> dict | None:
    context_words = {_stem_word(word) for word in _words(context)}
    candidates = []
    for obj, column in _catalog_columns(catalog):
        if not _column_numeric(column):
            continue
        column_words = {_stem_word(word) for word in _words(column.get("name"))} - {"total", "sum", "number", "count", "value"}
        if not column_words:
            continue
        overlap = len(context_words & column_words)
        if overlap == 0:
            continue
        exact = 2 if " ".join(_words(column.get("name"))) in " ".join(_words(context)) else 0
        candidates.append((overlap + exact, overlap / max(1, len(column_words)), obj, column))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not candidates:
        return None
    top = candidates[0]
    if len(candidates) > 1 and (top[0], round(top[1], 4)) == (candidates[1][0], round(candidates[1][1], 4)):
        return None
    return {"table": top[2].get("physical_name") or top[2].get("logical_name"), "column": top[3].get("name")}


def _extract_numeric_constraints(question: str, catalog: dict) -> list[dict]:
    out = []
    for pattern, operator in _COMPARATORS:
        for match in pattern.finditer(question):
            tail = question[match.end():]
            value_match = re.match(rf"\s*(?:of\s+)?{_NUMBER}", tail, re.I)
            if not value_match:
                continue
            raw_number = value_match.group(1).replace(",", "")
            try:
                number = float(raw_number)
            except ValueError:
                continue
            # The measure is resolved from words immediately before the operator.
            prefix = question[max(0, match.start() - 72):match.start()]
            prefix = re.sub(r"\b(?:is|are|was|were|the|a|an|and|or|where|with|for|of|than|be)\b", " ", prefix, flags=re.I)
            resolved = _best_measure_column(prefix, catalog)
            if not resolved:
                continue
            item = {"kind": "numeric", **resolved, "operator": operator, "value": number}
            if item not in out:
                out.append(item)
    return out


def _match_value_tokens(value: Any, question_words: set[str]) -> set[str]:
    tokens = set(_words(value)) - _STOPWORDS
    return tokens & question_words


def _extract_category_constraints(question: str, catalog: dict) -> list[dict]:
    """Resolve observed categories from explicit filter-style user wording.

    The observed-value lookup is built from profiles/metadata. Column names and
    category literals are not tied to any specific dataset or business domain.
    """
    if not _FILTER_CUE.search(question):
        return []
    question_words = set(_words(question))
    matched_by_column: dict[tuple[str, str], dict] = {}
    for obj, column in _catalog_columns(catalog):
        values = column.get("observed_values") or column.get("sample_values") or []
        if not values or len(values) > 30:
            continue
        # Unique values are allowed only for non-numeric categorical columns.
        if _column_numeric(column):
            continue
        key = (str(obj.get("physical_name") or obj.get("logical_name") or ""), str(column.get("name")))
        matches = []
        for value in values:
            value_words = _match_value_tokens(value, question_words)
            if not value_words:
                continue
            # Each matched value must have a meaningful lexical token, not just a stopword.
            matched = sorted(value_words)
            for token in matched:
                matches.append((str(value), token))
        if matches:
            matched_by_column[key] = {
                "kind": "category", "table": key[0], "column": key[1],
                "values": sorted({v for v, _ in matches}),
                "tokens": sorted({t for _, t in matches}),
            }

    if not matched_by_column:
        return []

    # If identical requested category tokens map to multiple columns, prefer a
    # column explicitly named in nearby context. When it cannot be distinguished,
    # skip that category constraint rather than inventing the target dimension.
    question_phrase = " ".join(_words(question))
    scored = []
    for constraint in matched_by_column.values():
        column_words = set(_words(constraint["column"])) - {"id", "key", "code"}
        score = len(column_words & question_words)
        if " ".join(_words(constraint["column"])) in question_phrase:
            score += 2
        scored.append((score, constraint))
    positive = [entry for entry in scored if entry[0] > 0]
    if positive:
        max_score = max(score for score, _ in positive)
        selected = [item for score, item in positive if score == max_score]
    else:
        selected = [item for _, item in scored]
    token_to_columns: dict[str, set[tuple[str, str]]] = {}
    for constraint in selected:
        key = (constraint["table"], constraint["column"])
        for token in constraint["tokens"]:
            token_to_columns.setdefault(token, set()).add(key)
    ambiguous_tokens = {token for token, cols in token_to_columns.items() if len(cols) > 1}
    result = []
    for constraint in selected:
        tokens = [token for token in constraint["tokens"] if token not in ambiguous_tokens]
        if not tokens:
            continue
        # Keep only observed values explained by at least one unambiguous token.
        values = [value for value in constraint["values"] if set(_words(value)) & set(tokens)]
        if values:
            item = dict(constraint)
            item["tokens"] = tokens
            item["values"] = sorted(set(values))
            result.append(item)
    return result


def detect_required_constraints(question: str, catalog: dict) -> list[dict]:
    """Extract high-confidence, checkable constraints from wording + observed schema."""
    if not question or not catalog:
        return []
    constraints = _extract_numeric_constraints(question, catalog) + _extract_category_constraints(question, catalog)
    unique = []
    seen = set()
    for constraint in constraints:
        key = (constraint.get("kind"), constraint.get("table"), constraint.get("column"), constraint.get("operator"), constraint.get("value"), tuple(constraint.get("tokens", [])))
        if key not in seen:
            seen.add(key)
            unique.append(constraint)
    return unique


def _constraint_description(item: dict) -> str:
    if item["kind"] == "numeric":
        phrase = {"GT": ">", "GTE": ">=", "LT": "<", "LTE": "<=", "EQ": "="}.get(item["operator"], item["operator"])
        return f'{item["column"]} {phrase} {item["value"]:g}'
    return f'{item["column"]} includes requested observed value(s): ' + ", ".join(item.get("tokens", []))


def _ast_predicate_matches(tree, constraint: dict) -> bool:
    from sqlglot import exp

    where_nodes = [node.this for node in tree.find_all(exp.Where)]
    where_nodes += [node.this for node in tree.find_all(exp.Having)]
    target_col = str(constraint.get("column", "")).casefold()
    if not target_col:
        return True
    if constraint["kind"] == "numeric":
        classes = {"GT": exp.GT, "GTE": exp.GTE, "LT": exp.LT, "LTE": exp.LTE, "EQ": exp.EQ}
        target_class = classes[constraint["operator"]]
        wanted = float(constraint["value"])
        for clause in where_nodes:
            for node in clause.walk():
                if not isinstance(node, target_class):
                    continue
                cols = [c for c in node.find_all(exp.Column) if c.name.casefold() == target_col]
                nums = []
                for lit in node.find_all(exp.Literal):
                    if not lit.is_string:
                        try:
                            nums.append(float(str(lit.this).replace(",", "")))
                        except (TypeError, ValueError):
                            pass
                if cols and any(abs(num - wanted) <= max(1e-9, abs(wanted) * 1e-9) for num in nums):
                    return True
        return False

    wanted_tokens = set(constraint.get("tokens", []))
    if not wanted_tokens:
        return True

    def column_tokens(node) -> set[str]:
        columns = [node] if isinstance(node, exp.Column) else list(node.find_all(exp.Column))
        return {target_col for column in columns if column.name.casefold() == target_col}

    def literal_tokens(node) -> set[str]:
        found = set()
        literals = [node] if isinstance(node, exp.Literal) else list(node.find_all(exp.Literal))
        for literal in literals:
            if literal.is_string:
                found.update(set(_words(str(literal.this))) & wanted_tokens)
        return found

    def atom_tokens(node) -> set[str]:
        # Only positive membership predicates can preserve a requested category.
        # A mention inside NOT / != / <> must never satisfy the audit.
        if isinstance(node, exp.In):
            if node.args.get("not") or not column_tokens(node.this):
                return set()
            return literal_tokens(node)
        if isinstance(node, (exp.EQ, exp.Like, exp.ILike)):
            left, right = node.args.get("this"), node.args.get("expression")
            if left is None or right is None:
                return set()
            if column_tokens(left):
                return literal_tokens(right)
            if isinstance(node, exp.EQ) and column_tokens(right):
                return literal_tokens(left)
        return set()

    def positive_groups(node) -> list[set[str]]:
        # AND creates independent requirements; OR combines alternatives only
        # when each branch positively constrains the same target dimension.
        if isinstance(node, exp.Not):
            return []
        if isinstance(node, exp.Paren):
            return positive_groups(node.this)
        if isinstance(node, exp.And):
            return positive_groups(node.this) + positive_groups(node.expression)
        if isinstance(node, exp.Or):
            left = positive_groups(node.this)
            right = positive_groups(node.expression)
            if not left or not right:
                return []
            return [set().union(*left, *right)]
        tokens = atom_tokens(node)
        return [tokens] if tokens else []

    groups = []
    for clause in where_nodes:
        groups.extend(positive_groups(clause))
    return any(wanted_tokens.issubset(group) for group in groups)


def _fallback_where_segments(sql: str) -> list[str]:
    # Constrained offline fallback. Production uses the SQLGlot AST, like the
    # shared SQL gateway. Keep only predicate regions, never SELECT projections.
    starts = list(re.finditer(r"\b(?:WHERE|HAVING)\b", sql, re.I))
    segments = []
    terminator = re.compile(r"\b(?:GROUP\s+BY|ORDER\s+BY|HAVING|QUALIFY|LIMIT|FETCH|UNION|WINDOW)\b", re.I)
    for start in starts:
        end = terminator.search(sql, start.end())
        segments.append(sql[start.end():end.start() if end else len(sql)])
    return segments


def _fallback_col_pattern(column: str) -> str:
    quoted = '"' + re.escape(column) + '"'
    bare = re.escape(column)
    return rf"(?<![A-Za-z0-9_$])(?:{quoted}|{bare})(?![A-Za-z0-9_$])"


def _fallback_predicate_matches(sql: str, constraint: dict) -> bool:
    segments = _fallback_where_segments(sql)
    column = _fallback_col_pattern(str(constraint.get("column", "")))
    if not segments or not constraint.get("column"):
        return False
    if constraint["kind"] == "numeric":
        operator_text = {"GT": ">", "GTE": ">=", "LT": "<", "LTE": "<=", "EQ": "="}[constraint["operator"]]
        reverse_text = {"GT": "<", "GTE": "<=", "LT": ">", "LTE": ">=", "EQ": "="}[constraint["operator"]]
        number_pattern = r"(-?\d+(?:,\d{3})*(?:\.\d+)?)"
        for segment in segments:
            pattern = re.compile(rf"{column}\s*({re.escape(operator_text)})\s*{number_pattern}(?![0-9])", re.I)
            reverse = re.compile(rf"{number_pattern}\s*({re.escape(reverse_text)})\s*{column}", re.I)
            for regex, reversed_side in ((pattern, False), (reverse, True)):
                for found in regex.finditer(segment):
                    raw = found.group(2 if not reversed_side else 1).replace(",", "")
                    try:
                        if abs(float(raw) - float(constraint["value"])) <= max(1e-9, abs(float(constraint["value"])) * 1e-9):
                            return True
                    except ValueError:
                        pass
        return False
    tokens = set(constraint.get("tokens", []))
    if not tokens:
        return True
    for segment in segments:
        # Only positive IN / equality / LIKE predicates count. Negated predicates
        # are excluded, and values joined by AND are not treated as alternatives.
        pattern = re.compile(
            rf"{column}(?:\s*\))?\s*(?:IN\s*\([^)]*\)|(?:=|LIKE|ILIKE)\s*'[^']*')",
            re.I,
        )
        predicates = []
        for match in pattern.finditer(segment):
            prefix = segment[max(0, match.start() - 32):match.start()]
            if re.search(r"\bNOT\s*\(?\s*$", prefix, re.I):
                continue
            matched = {
                token for token in tokens
                if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", match.group(0), re.I)
            }
            if matched:
                predicates.append((match.start(), match.end(), matched))
            # An IN predicate is a single positive membership set; it can
            # preserve several requested values without separate equality tests.
            if matched == tokens and re.search(r"\bIN\s*\(", match.group(0), re.I):
                return True
        for i, (_start, end, first_tokens) in enumerate(predicates):
            combined = set(first_tokens)
            previous_end = end
            for start, next_end, next_tokens in predicates[i + 1:]:
                between = segment[previous_end:start]
                if not re.fullmatch(r"[\s()]*OR[\s()]*", between, re.I):
                    break
                combined.update(next_tokens)
                previous_end = next_end
                if tokens.issubset(combined):
                    return True
    return False


def missing_required_constraints(sql: str, constraints: list[dict]) -> list[dict]:
    """Return user-stated filters not represented in SQL WHERE/HAVING predicates.

    SQLGlot AST evaluation is the production path. A narrow predicate-region
    fallback supports offline unit testing without weakening the SQL gateway.
    """
    if not constraints:
        return []
    try:
        from sqlglot import parse_one
        tree = parse_one(sql, read="snowflake")
        return [item for item in constraints if not _ast_predicate_matches(tree, item)]
    except ImportError:
        return [item for item in constraints if not _fallback_predicate_matches(sql, item)]
    except Exception as exc:
        raise ValueError(f"Cannot audit requested filters because SQL parsing failed: {exc}") from exc


def assert_constraints_preserved(sql: str, constraints: list[dict]) -> None:
    missing = missing_required_constraints(sql, constraints)
    if missing:
        descriptions = "; ".join(_constraint_description(item) for item in missing)
        raise ValueError(
            "Generated SQL omitted or changed an explicit user filter: " + descriptions +
            ". Rebuild the query while preserving every requested filter; do not execute a query that silently drops conditions."
        )
