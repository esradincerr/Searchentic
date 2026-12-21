"""SQLAlchemy engine, session management, and database initialisation helpers.

Usage:
    from database.database import init_db, get_session

    init_db()  # creates all tables (idempotent)

    with get_session() as session:
        session.add(some_model)

The engine is created lazily from ``Settings.database_url``. Tests (or the
benchmark runner) can point the module at another database with
``configure_database(url)``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from config import get_settings
from database.models import Base

logger = logging.getLogger("researchai.database")

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _is_sqlite(url: str) -> bool:
    return make_url(url).get_backend_name() == "sqlite"


def _ensure_sqlite_parent_dir(url: str) -> None:
    database = make_url(url).database
    if database and database != ":memory:":
        Path(database).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def _register_sqlite_pragmas(engine: Engine) -> None:
    """Enable FK enforcement (required for ON DELETE CASCADE) and WAL on every connection."""

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def _build_engine(url: str) -> Engine:
    if _is_sqlite(url):
        _ensure_sqlite_parent_dir(url)
        engine = create_engine(
            url,
            connect_args={"check_same_thread": False, "timeout": 30},
            echo=False,
        )
        _register_sqlite_pragmas(engine)
        return engine
    return create_engine(url, echo=False, pool_pre_ping=True)


def configure_database(url: str | None = None, *, create_tables: bool = True) -> Engine:
    """(Re)point the module-level engine and session factory to ``url``.

    ``url`` defaults to ``Settings.database_url``. Any previously created engine
    is disposed so its file handles are released.
    """
    global _engine, _session_factory  # noqa: PLW0603
    resolved_url = url or get_settings().database_url
    if _engine is not None:
        _engine.dispose()
    _engine = _build_engine(resolved_url)
    # expire_on_commit=False keeps loaded attributes readable after commit; services
    # still convert rows into Pydantic snapshots before returning them.
    _session_factory = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    if create_tables:
        Base.metadata.create_all(bind=_engine)
        add_missing_nullable_columns(_engine)
    logger.debug("Database configured (backend=%s)", make_url(resolved_url).get_backend_name())
    return _engine


def get_engine() -> Engine:
    """Return the active engine, creating it from settings on first use."""
    if _engine is None:
        configure_database()
    assert _engine is not None
    return _engine


def dispose_engine() -> None:
    """Dispose the active engine (releases SQLite file handles)."""
    global _engine, _session_factory  # noqa: PLW0603
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


@contextmanager
def get_session() -> Iterator[Session]:
    """Yield a Session that commits on success and rolls back on any exception."""
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def add_missing_nullable_columns(engine: Engine) -> list[str]:
    """Minimal forward migration: add new *nullable* columns to existing tables.

    ``create_all`` never alters existing tables, so a database created by an older
    version would miss newly added optional columns. Only nullable columns without
    constraints are added automatically; anything else is reported, never guessed.
    """
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    added: list[str] = []
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            present = {col["name"] for col in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in present:
                    continue
                if not column.nullable:
                    logger.warning(
                        "Column %s.%s is missing and NOT NULL; recreate the database to upgrade.",
                        table.name, column.name,
                    )
                    continue
                column_type = column.type.compile(dialect=engine.dialect)
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {column_type}'))
                added.append(f"{table.name}.{column.name}")
    if added:
        logger.info("Database upgraded: added columns %s", added)
    return added


def init_db() -> None:
    """Create missing tables and add missing nullable columns (idempotent)."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    add_missing_nullable_columns(engine)


def drop_all_tables() -> None:
    """Drop every table. Intended for tests only."""
    Base.metadata.drop_all(bind=get_engine())
    logger.warning("All database tables dropped.")


def health_check() -> bool:
    """Return True if the database connection is alive."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return False
