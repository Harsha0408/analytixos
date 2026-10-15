from enum import Enum


class KPICapability(str, Enum):
    COUNT = "count"
    COUNT_DISTINCT = "count_distinct"

    SUM = "sum"
    AVG = "avg"
    MIN = "min"
    MAX = "max"

    CONDITIONAL_COUNT = "conditional_count"
    CONDITIONAL_SUM = "conditional_sum"
    CONDITIONAL_RATIO = "conditional_ratio"

    RATIO = "ratio"

    TEXT_AI = "text_ai"

    DERIVED = "derived"

    GROUPED_AGGREGATION = "grouped_aggregation"
    # These are first-class plan capabilities. Their inputs remain typed
    # metadata; the compiler never accepts arbitrary user-provided SQL.
    WINDOW = "window"
    NESTED_AGGREGATION = "nested_aggregation"
