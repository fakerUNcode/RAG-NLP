"""ScopeRF-RAG: Scope-Preserving Unified Receptive Field for Normative & High-Constraint RAG."""

from .models import (
    CANONICAL_SCOPE_ROLES,
    AtomicUnit,
    Chunk,
    ConditionalScopeGraph,
    EvaluationReport,
    ReceptiveFieldMetadata,
    RetrievalQuery,
    ScopeEdge,
    UnitScopePrediction,
    normalize_scope_role,
    to_legacy_role,
)

__all__ = [
    "CANONICAL_SCOPE_ROLES",
    "AtomicUnit",
    "Chunk",
    "ConditionalScopeGraph",
    "ScopeEdge",
    "UnitScopePrediction",
    "ReceptiveFieldMetadata",
    "RetrievalQuery",
    "EvaluationReport",
    "normalize_scope_role",
    "to_legacy_role",
]
