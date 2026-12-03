"""Application settings.

Operational settings come from environment variables prefixed ``ANONIMAI_``
(pydantic-settings). Pipeline logic and policy profiles live in ``config.yaml``
(loaded separately so operators can tune policies without touching env).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiKeyDef(BaseModel):
    """A seeded API key. Roles: operator | admin | auditor."""

    key: str
    role: str = "operator"
    name: str = "unnamed"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ANONIMAI_", env_file=".env", extra="ignore")

    # Storage
    db_url: str = "sqlite:///./anonimai.db"
    redis_url: str = "redis://localhost:6379/0"
    data_dir: Path = Path("./data")

    # Auth
    api_keys: list[ApiKeyDef] = Field(default_factory=list)
    rate_limit_per_min: int = 120

    # Runtime
    inline_jobs: bool = False  # process jobs synchronously in the API process
    log_level: str = "INFO"
    log_strict: bool = False  # raise instead of redact when PII appears in logs

    # Pipeline
    config_path: Path = Path("config.yaml")
    ner_dir: Path = Path("models/ner")  # exported ONNX model (ml/train.py export)

    # Vault: base64 of 32 random bytes; encrypts the token -> value mapping of
    # /api/v1/pseudonymize. Empty = reversible pseudonymization disabled.
    vault_key: str = ""

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def outbox_dir(self) -> Path:
        return self.data_dir / "outbox"

    @property
    def feedback_dir(self) -> Path:
        return self.data_dir / "feedback"

    @property
    def vault_dir(self) -> Path:
        return self.data_dir / "vault"

    def ensure_dirs(self) -> None:
        for d in (self.inbox_dir, self.outbox_dir, self.feedback_dir, self.vault_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def load_yaml_config(path: str | Path | None = None) -> dict:
    """Load config.yaml (pipeline engines, risk weights, policy profiles)."""
    settings = get_settings()
    p = Path(path) if path else settings.config_path
    if not p.exists():
        # Sensible defaults if the file is missing; never crash startup on it.
        return {
            "pipeline": {"engines": {"deterministic": True, "ner": False, "llm_verifier": False},
                         "namespace_scope": "document"},
            "validate": {
                "risk_weights": {"leak_high": 3.0, "leak_medium": 1.0,
                                 "low_confidence_span": 0.5, "quasi_identifier_combo": 1.0},
                "bands": {"ok_below": 1.0, "review_below": 5.0},
            },
            "policies": {},
        }
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
