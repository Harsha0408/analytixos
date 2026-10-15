"""Central capability contract for deterministic KPI execution.

The registry documents which operations may be used as complete KPI plans and
which can be composed as intermediate steps. SQL generation remains in the
existing compiler/executor, but both boundaries consult this contract so an
operator cannot be advertised as supported while being absent from execution.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.artifacts.kpi_execution_plan import KPIExecutionOperation

# Bump when validation/compilation semantics for an operator contract change.
KPI_OPERATOR_REGISTRY_VERSION = "1.1.0"


@dataclass(frozen=True)
class KPIOperatorSpec:
    operation: KPIExecutionOperation
    plan_supported: bool
    step_supported: bool
    requires_condition: bool = False
    description: str = ""


_PLAN_AND_STEP = {
    KPIExecutionOperation.COUNT,
    KPIExecutionOperation.COUNT_DISTINCT,
    KPIExecutionOperation.SUM,
    KPIExecutionOperation.AVG,
    KPIExecutionOperation.MIN,
    KPIExecutionOperation.MAX,
    KPIExecutionOperation.CONDITIONAL_COUNT,
    KPIExecutionOperation.CONDITIONAL_SUM,
    KPIExecutionOperation.WINDOW,
}
_CONDITION_REQUIRED = {
    KPIExecutionOperation.CONDITIONAL_COUNT,
    KPIExecutionOperation.CONDITIONAL_SUM,
}

OPERATOR_REGISTRY: dict[KPIExecutionOperation, KPIOperatorSpec] = {
    operation: KPIOperatorSpec(
        operation=operation,
        plan_supported=True,
        step_supported=operation in _PLAN_AND_STEP,
        requires_condition=operation in _CONDITION_REQUIRED,
        description={
            KPIExecutionOperation.COUNT: "Count non-null values.",
            KPIExecutionOperation.COUNT_DISTINCT: "Count unique values.",
            KPIExecutionOperation.SUM: "Sum a numeric measure.",
            KPIExecutionOperation.AVG: "Average a numeric measure.",
            KPIExecutionOperation.MIN: "Return the minimum value.",
            KPIExecutionOperation.MAX: "Return the maximum value.",
            KPIExecutionOperation.CONDITIONAL_COUNT: "Count rows satisfying a validated predicate.",
            KPIExecutionOperation.CONDITIONAL_SUM: "Sum a measure for rows satisfying a validated predicate.",
            KPIExecutionOperation.CONDITIONAL_RATIO: "Calculate a conditional numerator divided by a denominator.",
            KPIExecutionOperation.RATIO: "Calculate a ratio of two aggregate steps.",
            KPIExecutionOperation.TEXT_AI: "Execute a typed text-AI plan through the approved adapter.",
            KPIExecutionOperation.DERIVED: "Calculate a validated derived expression.",
            KPIExecutionOperation.GROUPED_AGGREGATION: "Aggregate a measure by a validated dimension.",
            KPIExecutionOperation.WINDOW: "Calculate a supported window function over validated fields.",
            KPIExecutionOperation.NESTED_AGGREGATION: "Calculate a two-stage aggregate through a controlled CTE.",
        }[operation],
    )
    for operation in KPIExecutionOperation
}


def get_operator_spec(operation: KPIExecutionOperation | str) -> KPIOperatorSpec:
    try:
        normalized = operation if isinstance(operation, KPIExecutionOperation) else KPIExecutionOperation(str(operation))
    except ValueError as exc:
        raise ValueError(f"Unsupported KPI execution operation: {operation!r}") from exc
    spec = OPERATOR_REGISTRY.get(normalized)
    if spec is None:
        raise ValueError(f"KPI execution operation is not registered: {normalized.value}")
    return spec


def assert_plan_operator_supported(operation: KPIExecutionOperation | str) -> KPIOperatorSpec:
    spec = get_operator_spec(operation)
    if not spec.plan_supported:
        raise ValueError(f"KPI execution operation is not supported as a complete plan: {spec.operation.value}")
    return spec


def assert_step_operator_supported(operation: KPIExecutionOperation | str) -> KPIOperatorSpec:
    spec = get_operator_spec(operation)
    if not spec.step_supported:
        raise ValueError(f"KPI execution operation is not supported as an intermediate step: {spec.operation.value}")
    return spec
