"""Database package: ORM models, session management, and repositories."""

from database.database import (
    configure_database,
    dispose_engine,
    get_engine,
    get_session,
    health_check,
    init_db,
)
from database.models import (
    AcademicPublication,
    AgentExecution,
    Base,
    EvaluationResult,
    Evidence,
    ResearchIteration,
    ResearchReport,
    ResearchSession,
    Source,
)

__all__ = [
    "AcademicPublication",
    "AgentExecution",
    "Base",
    "EvaluationResult",
    "Evidence",
    "ResearchIteration",
    "ResearchReport",
    "ResearchSession",
    "Source",
    "configure_database",
    "dispose_engine",
    "get_engine",
    "get_session",
    "health_check",
    "init_db",
]
