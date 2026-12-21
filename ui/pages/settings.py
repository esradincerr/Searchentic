"""Settings: LLM provider/model, research defaults, academic preferences, credential status."""

from __future__ import annotations

import streamlit as st

from config import DEFAULT_MODELS_BY_PROVIDER, DEFAULT_RESEARCH_MODES, get_settings
from ui.components.layout import page_header
from ui.state import (
    PREFERENCES_PATH,
    PROVIDERS,
    UIPreferences,
    credential_status,
    default_preferences,
    get_preferences,
    save_preferences,
    set_preferences,
)
from ui.theme import theme_picker

settings = get_settings()
prefs = get_preferences()
creds = credential_status(settings)

page_header("Configuration", "Settings")
st.caption(
    "These preferences apply to new research runs. API keys are never entered or shown here: "
    "set them as environment variables or in the `.env` file (see `.env.example`)."
)

# Step 0: appearance (switches in the browser at once; the app opens in light mode by default)
with st.container(border=True):
    st.markdown("#### Appearance")
    st.caption("Light is the default and reads best on a projector. Your choice is remembered in this browser.")
    theme_picker()

# Step 1: credential status (configured or not; values are never displayed)
with st.container(border=True):
    st.markdown("#### Credentials")
    cols = st.columns(5)
    for column, (name, label) in zip(
        cols,
        [("gemini", "Gemini"), ("openai", "OpenAI"), ("groq", "Groq"), ("tavily", "Tavily search"), ("ollama", "Ollama (local)")],
        strict=True,
    ):
        ok = creds[name]
        with column:
            st.markdown(f"**{label}**")
            if name == "ollama":
                # Local server: no key needed, but we cannot claim it is running
                st.badge("No key needed", icon=":material/dns:", color="gray")
            else:
                st.badge("Configured" if ok else "Missing", icon=":material/check:" if ok else ":material/close:",
                         color="green" if ok else "gray")
    st.caption(f"Ollama URL: `{settings.ollama_base_url}` · arXiv and OpenAlex do not need keys.")

# Step 2: editable preferences
with st.form("preferences"):
    st.markdown("#### Language model")
    c1, c2 = st.columns(2)
    provider = c1.selectbox(
        "LLM provider",
        PROVIDERS,
        index=PROVIDERS.index(prefs.llm_provider),
        format_func=lambda p: f"{p}{'' if creds.get(p, False) else ' (no key)'}",
    )
    model = c2.text_input(
        "Model identifier",
        value=prefs.llm_model,
        help=f"Defaults: {DEFAULT_MODELS_BY_PROVIDER}. Leave empty to use the provider default.",
    )

    st.markdown("#### Research defaults")
    c1, c2, c3 = st.columns(3)
    depth = c1.selectbox("Default depth", ["quick", "standard", "deep"],
                         index=["quick", "standard", "deep"].index(prefs.default_depth))
    language = c2.selectbox("Preferred report language", ["en", "tr"], index=["en", "tr"].index(prefs.default_language),
                            format_func=lambda v: "English" if v == "en" else "Türkçe")
    override = c3.checkbox("Override max refinements", value=prefs.max_retries_override is not None)
    max_retries = c3.number_input("Max refinements", 0, 10, prefs.max_retries_override or settings.default_max_retries)

    st.markdown("#### Academic research")
    c1, c2, c3 = st.columns(3)
    include_academic = c1.toggle("Search arXiv", value=prefs.include_academic)
    include_openalex = c2.toggle("Also search OpenAlex", value=prefs.include_openalex,
                                 help="Adds peer-reviewed metadata from OpenAlex alongside arXiv preprints.")
    offline = c3.toggle("Offline demo search", value=prefs.offline_search,
                        help="New research starts in demo mode: sample sources and sample AI answers, no API calls.")

    saved = st.form_submit_button("Save preferences", type="primary", icon=":material/save:")

if saved:
    new_provider = provider
    new_model = model.strip()
    # Switching provider without changing the model: use that provider's default model
    if not new_model or (new_provider != prefs.llm_provider and new_model == prefs.llm_model):
        new_model = DEFAULT_MODELS_BY_PROVIDER[new_provider]
    updated = UIPreferences(
        llm_provider=new_provider,
        llm_model=new_model,
        default_depth=depth,
        default_language=language,
        max_retries_override=int(max_retries) if override else None,
        include_academic=include_academic,
        include_openalex=include_openalex,
        offline_search=offline,
    )
    set_preferences(updated)
    path = save_preferences(updated)
    st.success(f"Preferences saved to `{path.relative_to(path.parents[1])}`.", icon=":material/check_circle:")
    if not creds.get(new_provider, False):
        st.warning(f"`{new_provider}` has no API key configured; research runs will be blocked until it is set.")
    st.rerun()

if st.button("Reset to defaults from .env", icon=":material/restart_alt:", type="tertiary"):
    defaults = default_preferences(settings)
    set_preferences(defaults)
    PREFERENCES_PATH.unlink(missing_ok=True)
    st.rerun()

# Step 3: check that the saved provider/model actually works (one tiny request)
st.markdown("#### Connection check")
st.caption(
    f"Checks `{prefs.llm_provider}/{prefs.llm_model}` with one very small request. "
    "Model availability depends on your API key; providers retire old models over time."
)
c1, c2 = st.columns(2)
if c1.button("Test connection", icon=":material/network_check:", disabled=prefs.llm_provider == "mock"):
    from services.research_service import build_research_components

    try:
        llm = build_research_components(settings, provider=prefs.llm_provider, model=prefs.llm_model,
                                        use_mock_search=True).llm_provider
        with st.spinner("Contacting the provider..."):
            response = llm.generate("Reply with the single word OK.")
        st.success(f"Connected to `{prefs.llm_provider}/{prefs.llm_model}` in {response.latency_seconds:.1f}s.",
                   icon=":material/check_circle:")
    except Exception as exc:
        st.error(f"Connection failed: {settings.redact(str(exc))[:600]}", icon=":material/error:")
if c2.button("List available Gemini models", icon=":material/list:", disabled=not creds["gemini"]):
    from providers.gemini_provider import list_gemini_models

    try:
        models = list_gemini_models(settings.get_google_api_key() or "")
        useful = [m for m in models if ("flash" in m or "pro" in m)
                  and not any(x in m for x in ("tts", "image", "audio", "live", "embedding"))]
        st.write("Models your key can use for text generation:")
        st.code("\n".join(useful or models))
        st.caption("Copy one into *Model identifier* above and save. Note: a listed model can still be "
                   "restricted for new users - use *Test connection* to be sure.")
    except Exception as exc:
        st.error(f"Could not list models: {settings.redact(str(exc))[:400]}")

# Step 4: read-only view of the research mode profiles
st.markdown("#### Research mode profiles")
st.caption("Per-run values can be adjusted under *Advanced configuration* on the research page. "
           "Global budget caps come from `MAX_API_CALLS_PER_RUN` and `MAX_TOKENS_PER_RUN`.")
st.dataframe(
    [
        {
            "mode": name,
            "max subtopics": p.max_initial_subtopics,
            "max web queries": p.max_initial_web_queries,
            "max academic queries": p.max_initial_academic_queries,
            "target sources": p.target_total_sources,
            "max refinements": p.max_refinement_attempts,
            "API call budget": settings.get_mode_profile(name).max_api_calls,
            "token budget": settings.get_mode_profile(name).max_tokens,
        }
        for name, p in DEFAULT_RESEARCH_MODES.items()
    ],
    hide_index=True,
)
