"""Continue an unfinished research: rebuild the shared state from its stored session.

    Step 1: find the research pass (iteration) that was running when the session ended
    Step 2: find which agents of that pass still have to run
    Step 3: rebuild the state, so finished agents are not run (or paid for) again
"""

from __future__ import annotations

import re

from models.research import AgentName, AgentStatus, ResearchConfig
from models.session import STOPPED_MESSAGE, ResearchSnapshot
from workflows.state import ResearchState, create_initial_state

# Messages that describe how the previous attempt ended; they are no longer true after resuming
_OLD_ENDING = re.compile(r"^(Workflow execution failed|Workflow finished without|\w+Agent error)")


def _finished(snapshot: ResearchSnapshot, agent: AgentName, iteration: int) -> bool:
    for rec in snapshot.agent_executions:
        if rec.agent_name != agent or rec.iteration != iteration:
            continue
        if rec.status == AgentStatus.SKIPPED:
            return True
        # A search that only produced errors (e.g. no connection) is worth repeating
        found_nothing = (
            agent in (AgentName.WEB_RESEARCH, AgentName.ACADEMIC_RESEARCH)
            and rec.sources_collected == 0
            and bool(rec.error_message)
        )
        if rec.status == AgentStatus.COMPLETED and not found_nothing:
            return True
    return False


def build_resume_state(config: ResearchConfig, snapshot: ResearchSnapshot) -> ResearchState:
    """State from which the workflow continues; ``resume_at`` names the next agent(s)."""
    if not snapshot.can_resume:
        raise ValueError("This research session cannot be continued.")
    state = create_initial_state(config)
    state["started_at"] = snapshot.created_at
    state["api_usage"] = snapshot.api_usage.model_dump()
    state["agent_executions"] = list(snapshot.agent_executions)
    state["error_logs"] = [
        e for e in snapshot.error_logs if e != STOPPED_MESSAGE and not _OLD_ENDING.match(e)
    ]
    plan = snapshot.plan
    if plan is None:
        state["resume_at"] = ["planner"]
        return state

    # Step 1: every Critic review that asked for more research started a new pass
    reviews = {it.iteration: it.feedback for it in snapshot.iterations if it.feedback is not None}
    iteration = 1
    while (
        _finished(snapshot, AgentName.CRITIC, iteration)
        and reviews.get(iteration) is not None
        and reviews[iteration].requires_additional_research
    ):
        iteration += 1
    previous = reviews.get(iteration - 1)

    # Step 2: the first unfinished agent(s) of this pass
    searches = [
        node
        for node, agent in (
            ("web_research", AgentName.WEB_RESEARCH),
            ("academic_research", AgentName.ACADEMIC_RESEARCH),
        )
        if not _finished(snapshot, agent, iteration)
    ]
    review_done = _finished(snapshot, AgentName.CRITIC, iteration) and reviews.get(iteration) is not None
    if searches:
        resume_at = searches
    elif snapshot.analysis is None or not _finished(snapshot, AgentName.ANALYSIS, iteration):
        resume_at = ["analysis"]
    elif not review_done:
        resume_at = ["critic"]
    else:
        resume_at = ["writer"]

    # Step 3: everything the finished agents had already produced
    state.update(
        research_objective=plan.research_objective,
        subtopics=plan.subtopics,
        research_plan=plan,
        web_search_queries=previous.additional_web_queries if previous else plan.web_search_queries,
        academic_search_queries=previous.additional_academic_queries if previous else plan.academic_search_queries,
        web_sources=list(snapshot.web_sources),
        academic_sources=list(snapshot.academic_sources),
        extracted_evidence=list(snapshot.evidence),
        analysis_result=snapshot.analysis,
        critic_feedback=reviews[iteration] if review_done else previous,
        quality_assessment=dict(snapshot.quality_assessment),
        iteration_history=[it.model_dump(mode="json") for it in snapshot.iterations],
        retry_count=iteration - 1,
        iteration=iteration,
        resume_at=resume_at,
    )
    return state
