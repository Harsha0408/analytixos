"""Pure routing decision for the product-release evaluation gate."""
from __future__ import annotations


def evaluation_route(state) -> str:
    """Route to product only if a concrete evaluation report passed."""
    report = getattr(state, "evaluation_report", None)
    status = getattr(
        getattr(report, "evaluation_status", None),
        "value",
        getattr(report, "evaluation_status", None),
    )
    return "product" if str(status).lower() == "passed" else "__end__"
