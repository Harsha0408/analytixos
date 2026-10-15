from __future__ import annotations


class SchemaDriftDetector:
    """Compare observed table schemas without imposing industry-specific rules."""

    @staticmethod
    def compare(previous_columns: list[str], current_columns: list[str]) -> dict:
        previous = {str(c).lower() for c in previous_columns}
        current = {str(c).lower() for c in current_columns}
        added = sorted(current - previous)
        removed = sorted(previous - current)
        return {
            "changed": bool(added or removed),
            "added_columns": added,
            "removed_columns": removed,
        }
