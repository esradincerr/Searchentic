"""End-to-end test of the CLI: run -> persist -> history -> export -> delete (offline mock mode)."""

from __future__ import annotations

import pytest

import main
from config import reload_settings

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("isolated_db")]


@pytest.fixture
def reports_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    for var in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    reload_settings()
    yield tmp_path / "reports"
    monkeypatch.undo()
    reload_settings()


def test_cli_research_history_export_and_delete(reports_dir, capsys) -> None:
    exit_code = main.main([
        "--query", "Robotic grasping with tactile sensing",
        "--provider", "mock", "--depth", "quick", "--export", "md", "pdf",
    ])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "========== Iteration 1 ==========" in output
    assert "[web_research_agent] started" in output
    assert "demo mode" in output

    exports = sorted(p.suffix for p in reports_dir.iterdir())
    assert exports == [".md", ".pdf"]
    research_id = next(reports_dir.iterdir()).stem.removeprefix("report_")

    assert main.main(["--history", "tactile"]) == 0
    assert research_id in capsys.readouterr().out

    assert main.main(["--export-id", research_id, "--export", "json"]) == 0
    assert (reports_dir / f"report_{research_id}.json").exists()

    assert main.main(["--delete", research_id]) == 0
    assert not any(reports_dir.iterdir())
    assert main.main(["--show", research_id]) == 1
