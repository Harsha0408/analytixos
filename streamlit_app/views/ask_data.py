from __future__ import annotations

import streamlit as st

from app.services.analytics.suggested_questions import suggest_schema_questions


def _suggestions(state):
    """Compatibility wrapper for the schema-grounded suggestion service."""
    return suggest_schema_questions(state)


def render_ask_data(state, runtime, render_nlp):
    st.subheader("Ask your data")
    st.caption("Ask questions in everyday language and explore answers based on your data.")
    examples = _suggestions(state)
    if examples:
        st.markdown("**Try asking**")
        columns = st.columns(min(3, len(examples)))
        for index, example in enumerate(examples):
            with columns[index % len(columns)]:
                if st.button(example, key=f"nl_suggestion_{state.project_name}_{index}", width="stretch"):
                    st.session_state[f"pending_nl_question_{state.project_name}"] = example
                    st.rerun()
    else:
        st.caption("Suggested questions will appear once a usable schema is available.")
    render_nlp(state, runtime)
