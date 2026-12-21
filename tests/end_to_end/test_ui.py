"""Headless Streamlit UI tests (streamlit.testing AppTest) in offline mock mode."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from database.database import get_session
from database.repositories import ResearchRepository
from ui.state import UIPreferences

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("isolated_db")]

APP_PATH = str(Path(__file__).resolve().parents[2] / "app.py")
MOCK_PREFS = UIPreferences(llm_provider="mock", llm_model="mock-research-model", default_depth="quick")


def _app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["ui_preferences"] = MOCK_PREFS
    return at


def _start_and_finish(at: AppTest) -> None:
    """Click Start; the research runs in a background thread, so wait for it and redraw."""
    next(b for b in at.button if b.label == "Start research").click().run()
    if "research_job" in at.session_state:
        assert at.session_state["research_job"].wait(60)
        at.run()


def _no_exceptions(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def test_every_page_renders_on_an_empty_database() -> None:
    at = _app().run()
    _no_exceptions(at)
    for page in ("ui/pages/guide.py", "ui/pages/results.py", "ui/pages/history.py", "ui/pages/analytics.py", "ui/pages/settings.py"):
        at.switch_page(page).run()
        _no_exceptions(at)


def test_research_run_from_ui_persists_and_shows_results(snapshot_factory) -> None:
    at = _app().run()
    at.switch_page("ui/pages/research.py").run()
    at.text_area(key="research_query").input("Robotic grasping with tactile sensors").run()
    _start_and_finish(at)
    _no_exceptions(at)

    assert [t.label for t in at.tabs] == ["Report", "Findings", "Sources", "Quality", "Agents", "Export"]
    assert any("Robotic grasping" in s.value for s in at.subheader)
    research_id = at.session_state["current_research_id"]
    with get_session() as db:
        stored = ResearchRepository(db).get_snapshot(research_id)
    assert stored is not None and stored.report is not None and stored.is_demo

    at.switch_page("ui/pages/history.py").run()
    _no_exceptions(at)
    assert any(b.label == "Open" for b in at.button)

    at.switch_page("ui/pages/analytics.py").run()
    _no_exceptions(at)
    assert next(m for m in at.metric if m.label == "Research sessions").value == "1"


def test_start_is_blocked_without_credentials_for_live_provider(monkeypatch) -> None:
    from config import reload_settings

    # Empty environment variables take priority over a developer's real .env file
    for var in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(var, "")
    reload_settings()
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["ui_preferences"] = UIPreferences(llm_provider="gemini", llm_model="gemini-3.5-flash")
    at.run()
    at.switch_page("ui/pages/research.py").run()
    at.text_area(key="research_query").input("Any research question").run()
    _no_exceptions(at)
    start = next(b for b in at.button if b.label == "Start research")
    assert start.disabled
    assert any("No API key configured for `gemini`" in w.value for w in at.warning)


def test_offline_demo_switch_never_uses_the_live_llm(monkeypatch) -> None:
    """The switch alone must give a full demo run, even when Gemini is selected in Settings."""

    def no_live_llm(*args, **kwargs):
        raise AssertionError("a live LLM provider was created in demo mode")

    monkeypatch.setattr("services.research_service.create_llm_provider", no_live_llm)
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["ui_preferences"] = UIPreferences(
        llm_provider="gemini", llm_model="gemini-3-flash-preview", default_depth="quick"
    )
    at.run()
    at.switch_page("ui/pages/research.py").run()
    at.text_area(key="research_query").input("Robotic grasping with tactile sensors").run()
    at.toggle(key="research_offline").set_value(True).run()
    assert any("no API calls" in i.value for i in at.info)
    _start_and_finish(at)
    _no_exceptions(at)

    with get_session() as db:
        stored = ResearchRepository(db).get_snapshot(at.session_state["current_research_id"])
    assert stored is not None and stored.report is not None and stored.is_demo
    assert stored.config["llm_provider"] == "mock"


def test_benchmark_page_empty_and_with_demo_run(isolated_settings, tmp_path) -> None:
    at = _app().run()
    at.switch_page("ui/pages/benchmark.py").run()
    _no_exceptions(at)
    assert any("No benchmark runs stored yet." in i.value for i in at.info)

    from evaluation.benchmark_runner import BenchmarkRunner
    from evaluation.metrics import load_questions

    BenchmarkRunner(isolated_settings, provider="mock", output_root=tmp_path / "bench").run(load_questions()[:2])
    at.switch_page("ui/pages/benchmark.py").run()
    _no_exceptions(at)
    assert [t.label for t in at.tabs] == ["Comparison", "Per question", "Blind human review"]
    assert any("pipeline verification only" in w.value for w in at.warning)
    assert any(m.label == "Questions" and m.value == "2" for m in at.metric)
    assert sum(1 for b in at.button if b.label == "Save review") == 2


def test_history_and_results_pages_show_stored_session(snapshot_factory) -> None:
    with get_session() as db:
        ResearchRepository(db).save_snapshot(snapshot_factory("R-UI-1"))
    at = _app()
    at.session_state["current_research_id"] = "R-UI-1"
    at.run()
    at.switch_page("ui/pages/results.py").run()
    _no_exceptions(at)
    html = " ".join(el.proto.body for el in at.get("html"))
    assert 'Web sources</div><div class="s-value">2</div>' in html

    at.switch_page("ui/pages/history.py").run()
    at.text_input[0].input("solid-state").run()
    _no_exceptions(at)
    assert any(b.label == "Open" for b in at.button)


def test_app_opens_on_overview_and_its_button_opens_new_research() -> None:
    at = _app().run()
    _no_exceptions(at)
    html = " ".join(el.proto.body for el in at.get("html"))
    assert "Why not just ask a chatbot?" in html and "Connection to SENG 481" not in html
    assert "<svg" not in html  # inline SVG is stripped by Streamlit's sanitizer, so icons are data-URI images
    assert "app/static/hero.webp" in html and "app/static/team.webp" in html
    next(b for b in at.button if b.key == "hero_start").click().run()
    _no_exceptions(at)
    assert any(b.label == "Start research" for b in at.button)


def test_settings_page_has_light_dark_picker_with_light_as_default() -> None:
    at = _app().run()
    at.switch_page("ui/pages/settings.py").run()
    _no_exceptions(at)
    html = " ".join(el.proto.body for el in at.get("html"))
    assert 'id="rai-theme-light" class="on"' in html and 'id="rai-theme-dark" class=""' in html


def test_turkish_run_shows_every_result_tab_in_turkish() -> None:
    at = _app().run()
    at.switch_page("ui/pages/research.py").run()
    at.text_area(key="research_query").input("Katı hal pilleri").run()
    at.segmented_control(key="research_language").set_value("tr").run()
    _start_and_finish(at)
    _no_exceptions(at)

    assert [tab.label for tab in at.tabs] == ["Rapor", "Bulgular", "Kaynaklar", "Kalite", "Ajanlar", "Dışa aktar"]
    shown = " ".join(
        [el.value for tab in at.tabs for kind in (tab.markdown, tab.caption, tab.info, tab.warning, tab.success) for el in kind]
        + [f"{m.label} {m.value}" for m in at.metric]
        + [el.proto.body for el in at.get("html") if "rai-hero" not in el.proto.body and "<script" not in el.proto.body
           and "rai-flow" not in el.proto.body and "<style" not in el.proto.body]
    )
    for english in ("Why this?", "Executive summary", "Key findings", "Topic coverage", "relevance", "confidence",
                    "unknown", "Planned ", "Executed ", "Heuristic", "Completed", "iteration", "Evidence excerpts",
                    "Citations are", "API usage"):
        assert english not in shown, english


def test_stop_button_ends_a_running_research(monkeypatch) -> None:
    import threading

    from providers.alternative_providers import MockLLMProvider

    release = threading.Event()
    original = MockLLMProvider.generate_structured

    def slow(self, prompt, schema, system_prompt=None):
        if schema.__name__ == "AnalysisResult":
            release.wait(60)
        return original(self, prompt, schema, system_prompt)

    monkeypatch.setattr(MockLLMProvider, "generate_structured", slow)
    at = _app().run()
    at.switch_page("ui/pages/research.py").run()
    at.text_area(key="research_query").input("Robotic grasping with tactile sensors").run()
    at.button(key="start_research").click().run()
    _no_exceptions(at)
    assert at.button(key="start_research").disabled
    at.button(key="stop_research").click().run()
    release.set()
    _no_exceptions(at)

    assert "research_job" not in at.session_state
    assert any("You stopped this research" in i.value for i in at.info)
    assert not at.button(key="start_research").disabled
    research_id = at.session_state["current_research_id"]
    at.switch_page("ui/pages/history.py").run()
    _no_exceptions(at)
    assert not at.button(key=f"resume_{research_id}").disabled

    at.switch_page("ui/pages/research.py").run()
    at.button(key=f"resume_{research_id}").click().run()
    _no_exceptions(at)
    if "research_job" in at.session_state:
        assert at.session_state["research_job"].wait(60)
        at.run()
    _no_exceptions(at)
    assert at.session_state["current_research_id"] == research_id
    assert not any("You stopped this research" in i.value for i in at.info)
    assert not any(b.key == f"resume_{research_id}" for b in at.button)
