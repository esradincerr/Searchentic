"""Searchentic Streamlit dashboard.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import configure_logging, get_settings
from database.database import init_db
from ui.state import credential_status, get_preferences
from ui.theme import is_dark, theme_sync

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "ui" / "assets"

st.set_page_config(
    page_title="Searchentic",
    page_icon=str(ASSETS / "favicon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)
# The logo has a navy version for the light theme and a white version for the dark theme
theme_name = "dark" if is_dark() else "light"
st.logo(
    str(ASSETS / f"logo_{theme_name}.png"),
    icon_image=str(ASSETS / f"icon_{theme_name}.png"),
    size="large",
)

# Step 1: one-time setup (logging, database tables, custom CSS)
settings = get_settings()
configure_logging(settings.log_level)
init_db()
# The question card has an opaque background, which depends on the theme
st.html(f"<style>:root {{ --ask-bg: {'#141a2e' if theme_name == 'dark' else '#ffffff'}; }}</style>")
st.html(f"<style>{(APP_DIR / 'ui' / 'styles' / 'theme.css').read_text(encoding='utf-8')}</style>")

# Step 2: sidebar brand and active configuration
pages = {
    "Research": [
        st.Page("ui/pages/guide.py", title="Overview", icon=":material/home:", default=True),
        st.Page("ui/pages/research.py", title="New research", icon=":material/travel_explore:"),
        st.Page("ui/pages/results.py", title="Results", icon=":material/article:"),
    ],
    "Library": [
        st.Page("ui/pages/history.py", title="History", icon=":material/history:"),
        st.Page("ui/pages/analytics.py", title="Analytics", icon=":material/monitoring:"),
    ],
    "Evaluation": [
        st.Page("ui/pages/benchmark.py", title="Benchmark", icon=":material/query_stats:"),
    ],
    "Configuration": [
        st.Page("ui/pages/settings.py", title="Settings", icon=":material/tune:"),
    ],
}
navigation = st.navigation(pages)

with st.sidebar:
    prefs = get_preferences()
    creds = credential_status(settings)
    st.divider()
    st.caption("Active configuration")
    st.markdown(f"**LLM:** `{prefs.llm_provider}` / `{prefs.llm_model}`")
    demo_mode = prefs.llm_provider == "mock" or prefs.offline_search
    if not demo_mode and settings.llm_fallback_provider and settings.llm_fallback_provider != prefs.llm_provider:
        st.caption(f"Backup LLM: `{settings.llm_fallback_provider}` / `{settings.llm_fallback_model or 'default'}`")
    if demo_mode:
        st.badge("Demo mode: no API calls", icon=":material/science:", color="orange")
    elif not creds["tavily"]:
        st.badge("TAVILY_API_KEY missing", icon=":material/warning:", color="red")
    else:
        st.badge("Live providers", icon=":material/cloud_done:", color="green")

# Step 3: keep the light/dark choice in sync, then run the selected page
theme_sync()
navigation.run()
