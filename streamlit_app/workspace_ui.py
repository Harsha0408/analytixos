from __future__ import annotations

import streamlit as st

from streamlit_app.views.ask_data import render_ask_data
from streamlit_app.views.dashboard_studio import render_dashboard_studio
from streamlit_app.views.overview import render_overview

# Customer-facing navigation only. Engineering/operations views remain in the
# codebase for maintainers but are deliberately not routed from the product UI.
WORKSPACES = ["Overview", "Ask your data", "Dashboard Studio"]
BUSINESS_WORKSPACES = set(WORKSPACES)
ENGINEERING_WORKSPACES: set[str] = set()


def render_workspace(workspace, state, runtime, frames, workflow_view, callbacks):
    """Render a customer workspace; unknown/legacy routes return to Overview."""
    if workspace == "Overview":
        render_overview(
            state, runtime, frames, callbacks["render_dashboard"],
            render_kpi_preferences=callbacks.get("render_kpi_preferences"),
        )
    elif workspace == "Ask your data":
        render_ask_data(state, runtime, callbacks["render_nlp"])
    elif workspace == "Dashboard Studio":
        render_dashboard_studio(state, runtime, callbacks["render_dashboard_studio"])
    else:
        # Former AI Insights and engineering page selections are intentionally
        # migrated to the unified business Overview rather than exposed directly.
        render_overview(state, runtime, frames, callbacks["render_dashboard"])
