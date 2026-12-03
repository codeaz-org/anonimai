"""Pseudonymize stage - stable tokens + identity resolution (Phase 1 scope).

Token numbering is per-vault-namespace with three scopes:
  * ``document`` - fresh counters per job (default)
  * ``case`` / ``global`` - shared in-process registry keyed by namespace, so
    the same normalized value maps to the same token across jobs.

Identity resolution: deterministic types carry a ``normalized`` meta value
(digits-only for CNP/IBAN/phone/CI/plate, lowercase for e-mail, ISO date);
mentions sharing (type, normalized) resolve to one entity -> one token.
Phase 3 extends this to NER persons via lemma + fuzzy matching.

The token->original mapping exists ONLY in-memory for irreversible mode
(and will live in the encrypted vault for reversible mode, Phase 2).
"""

from __future__ import annotations

import threading
from collections import defaultdict

from app.pipeline.types import (
    TOKEN_PREFIX,
    Entity,
    PseudonymizedDoc,
    TokenAssignment,
)


def normalize_value(entity: Entity) -> str:
    """Canonical form used for identity resolution."""
    norm = entity.meta.get("normalized")
    if norm:
        return str(norm)
    # Fallback (NER types, Phase 3): whitespace-collapsed surface form
    return " ".join(entity.text.split()).casefold()


class TokenRegistry:
    """Thread-safe (namespace, type, normalized-value) -> token mapping."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens: dict[tuple[str, str], str] = {}
        self._counters: dict[tuple[str, str], int] = defaultdict(int)

    def get_or_create(self, namespace: str, etype: str, norm_value: str) -> str:
        key = (namespace, f"{etype}:{norm_value}")
        with self._lock:
            token = self._tokens.get(key)
            if token is None:
                counter_key = (namespace, etype)
                self._counters[counter_key] += 1
                n = self._counters[counter_key]
                prefix = TOKEN_PREFIX.get(etype, etype[:4].upper())
                token = f"[{prefix}_{n:02d}]"
                self._tokens[key] = token
            return token


# Shared registries for case/global scopes, keyed by namespace.
_SHARED_REGISTRIES: dict[str, TokenRegistry] = {}
_REGISTRY_LOCK = threading.Lock()


def get_registry(namespace: str, scope: str) -> TokenRegistry:
    """``document`` scope returns a throwaway registry; case/global share one
    per namespace for the lifetime of the process (DB-backed in Phase 2)."""
    if scope == "document":
        return TokenRegistry()
    with _REGISTRY_LOCK:
        reg = _SHARED_REGISTRIES.get(namespace)
        if reg is None:
            reg = _SHARED_REGISTRIES[namespace] = TokenRegistry()
        return reg


def resolve_identities(entities: list[Entity]) -> dict[int, int]:
    """Cluster mentions into unique entities.

    Returns {index_in_list -> cluster_id}. Phase 1 clusters on exact
    (type, normalized value); Phase 3 adds Romanian inflection handling
    (genitive/dative stripping + Levenshtein<=2 on lemmas).
    """
    cluster_of: dict[int, int] = {}
    seen: dict[tuple[str, str], int] = {}
    next_cluster = 0
    for i, e in enumerate(entities):
        key = (e.type, normalize_value(e))
        if key not in seen:
            seen[key] = next_cluster
            next_cluster += 1
        cluster_of[i] = seen[key]
    return cluster_of


def pseudonymize(
    text: str,
    entities: list[Entity],
    actions: dict[str, str],
    registry: TokenRegistry,
    namespace: str = "default",
) -> PseudonymizedDoc:
    """Apply policy actions. Replacements run right-to-left so earlier
    offsets stay valid while editing later spans."""
    assignments: list[TokenAssignment] = []
    result = text
    for entity in sorted(entities, key=lambda e: e.start, reverse=True):
        action = actions.get(entity.type, "tokenize")
        if action == "keep":
            assignments.append(TokenAssignment(entity=entity, token=None, action="keep"))
            continue
        if action == "mask":
            replacement = "*" * entity.width
            assignments.append(TokenAssignment(entity=entity, token=None, action="mask"))
        else:  # tokenize (default)
            replacement = registry.get_or_create(
                namespace, entity.type, normalize_value(entity)
            )
            assignments.append(TokenAssignment(entity=entity, token=replacement, action="tokenize"))
        result = result[: entity.start] + replacement + result[entity.end :]

    assignments.reverse()  # back to document order
    return PseudonymizedDoc(text=result, assignments=assignments)


def count_by_type(assignments: list[TokenAssignment]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for a in assignments:
        if a.action != "keep":
            counts[a.entity.type] += 1
    return dict(sorted(counts.items()))
