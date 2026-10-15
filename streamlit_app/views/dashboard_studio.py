from __future__ import annotations


def render_dashboard_studio(state, runtime, render_studio):
    """Delegate to the full Studio renderer, which owns its customer-facing header."""
    render_studio(state, runtime=runtime)
