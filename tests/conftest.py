"""Shared fixtures: fully isolated per-test environment.

Each test gets its own SQLite DB, temp /data directory, seeded API keys and
inline job processing - no Docker, Redis or Postgres required.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

TEST_KEYS = [
    {"key": "test-operator-key", "role": "operator", "name": "op"},
    {"key": "test-admin-key", "role": "admin", "name": "adm"},
    {"key": "test-auditor-key", "role": "auditor", "name": "aud"},
]


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    import app.db as appdb
    from app.core.config import get_settings, load_yaml_config

    monkeypatch.setenv("ANONIMAI_DB_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("ANONIMAI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ANONIMAI_INLINE_JOBS", "true")
    monkeypatch.setenv("ANONIMAI_API_KEYS", json.dumps(TEST_KEYS))
    monkeypatch.setenv("ANONIMAI_CONFIG", str(REPO_ROOT / "config.yaml"))
    monkeypatch.setenv("ANONIMAI_RATE_LIMIT_PER_MIN", "10000")

    get_settings.cache_clear()
    load_yaml_config.cache_clear()
    appdb.engine = None
    appdb.SessionLocal = None
    yield
    get_settings.cache_clear()
    load_yaml_config.cache_clear()
    appdb.engine = None
    appdb.SessionLocal = None


@pytest.fixture(autouse=True)
def _create_tables(isolated_settings):
    """Ensure schema exists even in tests that bypass the FastAPI lifespan
    (pipeline integration tests run the orchestrator directly).
    Depends on isolated_settings so the engine points at this test's DB."""
    from app.db import Base, get_session_factory

    Base.metadata.create_all(bind=get_session_factory().kw["bind"])
    yield


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def operator_headers():
    return {"X-API-Key": "test-operator-key"}


@pytest.fixture()
def admin_headers():
    return {"X-API-Key": "test-admin-key"}


@pytest.fixture()
def auditor_headers():
    return {"X-API-Key": "test-auditor-key"}
