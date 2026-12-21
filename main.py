"""Command-line interface for Searchentic.

Examples:
    python main.py --check                                  # redacted configuration summary
    python main.py --check-llm                              # verify the configured LLM
    python main.py --query "..." --provider mock            # offline demo run
    python main.py --query "..." --depth quick --export pdf md
    python main.py --history                                # list stored sessions
    python main.py --show <research_id>                     # print a stored report
    python main.py --export-id <research_id> --export pdf   # export a stored report
    python main.py --delete <research_id>
"""

from __future__ import annotations

import argparse
import json
import sys

from config import configure_logging, get_settings
from models.session import ResearchSnapshot
from services.export_service import ExportError, ExportFormat, ExportService
from services.report_service import ReportService
from services.research_service import (
    ResearchService,
    WorkflowEvent,
    WorkflowEventType,
    build_research_components,
    build_research_config,
)
from workflows.research_graph import build_mvp_research_graph


def run_diagnostics(check_llm: bool = False, provider_override: str | None = None) -> int:
    """Print a safe configuration summary and optionally verify LLM connectivity."""
    settings = get_settings()
    configure_logging(settings.log_level)

    print("=== Searchentic Configuration Summary ===")
    print(json.dumps(settings.safe_summary(), indent=2))

    if not check_llm:
        return 0
    try:
        components = build_research_components(settings, provider=provider_override)
        ok = components.llm_provider.health_check()
        print(f"LLM health check ({components.provider_name}/{components.model_name}): {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1
    except Exception as exc:
        print(f"LLM health check failed: {exc}", file=sys.stderr)
        return 1


class ProgressPrinter:
    """Prints workflow events like the training-loop output in the course notebooks."""

    def __init__(self) -> None:
        self.current_iteration: int | None = None

    def __call__(self, event: WorkflowEvent) -> None:
        # Print a header whenever the research loop enters a new iteration ("epoch")
        if event.iteration is not None and event.iteration != self.current_iteration:
            self.current_iteration = event.iteration
            print(f"\n========== Iteration {event.iteration} ==========")

        agent = event.agent.value if event.agent else event.node
        if event.type == WorkflowEventType.NODE_STARTED:
            print(f"[{agent}] started")
        elif event.type in (WorkflowEventType.NODE_COMPLETED, WorkflowEventType.NODE_FAILED):
            label = "FAILED" if event.type == WorkflowEventType.NODE_FAILED else "done"
            duration = sum(rec.duration_seconds for rec in event.executions)
            print(f"[{agent}] {label} in {duration:.2f}s - {event.message}")
        else:
            print(f"\n{event.message}")


def print_summary(snapshot: ResearchSnapshot) -> None:
    """Print the final report and a short run summary."""
    if snapshot.report is not None:
        print("\n" + snapshot.report.markdown_content)
    print("========== Summary ==========")
    print(f"Research ID : {snapshot.research_id}")
    print(f"Status      : {snapshot.status.value}")
    print(f"Sources     : {len(snapshot.web_sources)} web, {len(snapshot.academic_sources)} academic")
    print(f"Refinements : {snapshot.retry_count}")
    print(f"Duration    : {snapshot.total_duration_sec or 0:.2f}s")
    print(f"Tokens      : {snapshot.api_usage.total_tokens or 'not reported'}")
    feedback = snapshot.final_critic_feedback
    if feedback is not None:
        print(f"Critic score: {feedback.overall_quality_score:.0f}/100 (heuristic), approved={feedback.approved}")
    if snapshot.report and snapshot.report.citation_validation:
        print(f"Citations   : structurally valid = {snapshot.report.citation_validation.is_valid}")
    if snapshot.is_demo:
        print("NOTE: demo mode (mock providers) - results are synthetic.")
    for err in snapshot.error_logs:
        print(f"WARNING: {err}", file=sys.stderr)


def export_snapshot(snapshot: ResearchSnapshot, formats: list[str]) -> int:
    exporter = ExportService()
    for fmt in formats:
        try:
            print(f"Exported {fmt}: {exporter.save(snapshot, ExportFormat(fmt))}")
        except ExportError as exc:
            print(f"Export failed: {exc}", file=sys.stderr)
            return 1
    return 0


def run_cli_research(args: argparse.Namespace) -> int:
    """Run one research session from the command line."""
    settings = get_settings()
    configure_logging(settings.log_level)

    # Step 1: build the external clients (LLM + search) and the run configuration
    components = build_research_components(
        settings, provider=args.provider, model=args.model, use_mock_search=args.mock_search
    )
    config = build_research_config(
        settings,
        query=args.query,
        depth=args.depth,
        language=args.language,
        include_academic=False if args.no_academic else None,
        llm_provider=components.provider_name,
        llm_model=components.model_name,
        max_retries=args.max_retries,
    )
    print(f"Research question: {config.query}")
    print(f"Mode: {config.depth.value} | LLM: {components.provider_name}/{components.model_name} | "
          f"academic search: {config.include_academic}")

    # Step 2: run the multi-agent workflow (or the Phase 2 MVP graph) and stream progress
    graph_builder = None
    if args.mode == "mvp":
        graph_builder = lambda llm, web, _academic: build_mvp_research_graph(llm, web)  # noqa: E731
    service = ResearchService(components, persist=not args.no_save, settings=settings, graph_builder=graph_builder)
    snapshot = service.run(config, on_event=ProgressPrinter())

    # Step 3: print the report and export it if requested
    print_summary(snapshot)
    if args.export and snapshot.report is not None:
        if export_snapshot(snapshot, args.export) != 0:
            return 1
    return 0 if snapshot.report is not None else 1


def run_history_command(args: argparse.Namespace) -> int:
    """List, show, export or delete stored research sessions."""
    configure_logging(get_settings().log_level)
    history = ReportService()

    if args.history is not None:
        sessions = history.list_history(search=args.history or None, limit=args.limit)
        if not sessions:
            print("No research sessions found.")
        for s in sessions:
            print(f"{s.created_at:%Y-%m-%d %H:%M}  {s.status.value:<9}  {s.research_id}  "
                  f"[{s.web_source_count}w/{s.academic_source_count}a]  {s.query[:70]}")
        return 0

    research_id = args.show or args.export_id or args.delete
    if args.delete:
        deleted = history.delete_session(args.delete)
        print("Deleted." if deleted else f"Unknown research ID: {args.delete}")
        return 0 if deleted else 1

    snapshot = history.get_snapshot(research_id)
    if snapshot is None:
        print(f"Unknown research ID: {research_id}", file=sys.stderr)
        return 1
    if args.show:
        print_summary(snapshot)
        return 0
    return export_snapshot(snapshot, args.export or ["md"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Searchentic Multi-Agent Research Assistant CLI")
    parser.add_argument("--check", action="store_true", help="Display redacted configuration summary.")
    parser.add_argument("--check-llm", action="store_true", help="Verify connectivity to the configured LLM.")

    run = parser.add_argument_group("research run")
    run.add_argument("--query", type=str, help="Research question to investigate.")
    run.add_argument("--mode", choices=["multi", "mvp"], default="multi", help="Six-agent graph or Phase 2 MVP graph.")
    run.add_argument("--depth", choices=["quick", "standard", "deep"], default=None, help="Research depth mode.")
    run.add_argument("--language", choices=["en", "tr"], default=None, help="Report language.")
    run.add_argument("--provider", choices=["gemini", "openai", "groq", "ollama", "mock"], default=None)
    run.add_argument("--model", type=str, default=None, help="Override the model identifier.")
    run.add_argument("--max-retries", type=int, default=None, help="Override refinement attempts.")
    run.add_argument("--no-academic", action="store_true", help="Disable academic search.")
    run.add_argument("--mock-search", action="store_true", help="Use offline mock web/academic search.")
    run.add_argument("--no-save", action="store_true", help="Do not store the session in the database.")
    run.add_argument("--export", nargs="+", choices=[f.value for f in ExportFormat], help="Export formats.")

    hist = parser.add_argument_group("history")
    hist.add_argument("--history", nargs="?", const="", default=None, metavar="SEARCH", help="List stored sessions.")
    hist.add_argument("--limit", type=int, default=20, help="Maximum sessions to list.")
    hist.add_argument("--show", metavar="RESEARCH_ID", help="Print a stored report.")
    hist.add_argument("--export-id", metavar="RESEARCH_ID", help="Export a stored report (use with --export).")
    hist.add_argument("--delete", metavar="RESEARCH_ID", help="Delete a stored session and its exports.")
    args = parser.parse_args(argv)

    if args.check or args.check_llm:
        return run_diagnostics(check_llm=args.check_llm, provider_override=args.provider)
    if args.history is not None or args.show or args.export_id or args.delete:
        return run_history_command(args)
    if args.query:
        return run_cli_research(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
