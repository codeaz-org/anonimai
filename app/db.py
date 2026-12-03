"""Database engine, session factory and declarative base.

PostgreSQL in production (docker-compose); SQLite fallback keeps local tests
dependency-free. Migrations are deferred to Phase 8 - startup runs
``Base.metadata.create_all`` which is sufficient while the schema is young.
"""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def make_engine(db_url: str | None = None):
    url = db_url or get_settings().db_url
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


engine = None  # initialized lazily via init_engine()/get_engine()
SessionLocal: sessionmaker[Session] | None = None


def init_engine(db_url: str | None = None) -> sessionmaker[Session]:
    global engine, SessionLocal
    engine = make_engine(db_url)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return SessionLocal


def get_session_factory() -> sessionmaker[Session]:
    global SessionLocal
    if SessionLocal is None:
        init_engine()
    assert SessionLocal is not None
    return SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped session."""
    db = get_session_factory()()
    try:
        yield db
    finally:
        db.close()
