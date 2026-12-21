"""Specialized AI agents for Searchentic."""

from agents.academic_agent import AcademicResearchAgent
from agents.analysis_agent import AnalysisAgent
from agents.base_agent import BaseAgent
from agents.critic_agent import CriticAgent
from agents.planner_agent import PlannerAgent
from agents.web_research_agent import WebResearchAgent
from agents.writer_agent import WriterAgent

__all__ = [
    "AcademicResearchAgent",
    "AnalysisAgent",
    "BaseAgent",
    "CriticAgent",
    "PlannerAgent",
    "WebResearchAgent",
    "WriterAgent",
]
