from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_analytixos_brand_and_central_landing_upload_are_present():
    source = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert 'page_title="AnalytixOS · AI Analytics Workspace"' in source
    assert 'key="landing_uploaded_files"' in source
    assert 'Drop your files here' in source
    assert 'Analyse my data' in source
    assert 'if not st.session_state.runs:' in source


def test_initial_landing_does_not_put_upload_controls_in_sidebar():
    source = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    sidebar_start = source.index("with st.sidebar:")
    landing_start = source.index("# Initial experience: central upload-first AnalytixOS landing page.")
    sidebar_source = source[sidebar_start:landing_start]
    assert 'key="sidebar_uploaded_files"' in sidebar_source
    assert 'key="landing_uploaded_files"' not in sidebar_source


def test_black_blue_theme_is_configured():
    config = (ROOT / ".streamlit" / "config.toml").read_text()
    source = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert 'base = "dark"' in config
    assert 'backgroundColor = "#070B14"' in config
    assert "--axo-blue: #4388FF" in source
    assert "--axo-cyan: #43C9F5" in source


def test_no_cleaning_override_control_is_rendered():
    source = (ROOT / "streamlit_app" / "pilot_app.py").read_text()
    assert "cleaning_overrides={}" in source  # internal evidence-driven defaults remain
    assert "Cleaning Overrides" not in source
