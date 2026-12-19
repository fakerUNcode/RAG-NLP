"""Core data models for ScopeRF-RAG with Domain-Agnostic Conditional Scope Graphs.

Supports both:
  - Canonical domain-agnostic discourse roles & relations:
      Roles:     'scope_anchor_major' | 'scope_anchor_local' | 'operative' | 'qualifier' | 'continuation'
      Relations: 'parent' | 'qualifies' | 'cross_ref'
  - Legacy legal-prototype aliases ('h1', 'item_header', 'body', 'proviso', 'parent_of', 'proviso_of')
    for 100% backward compatibility with existing evaluation metrics and scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

CANONICAL_SCOPE_ROLES: tuple[str, ...] = (
    "scope_anchor_major",
    "scope_anchor_local",
    "operative",
    "qualifier",
    "continuation",
)

LEGACY_TO_CANONICAL_ROLE: dict[str, str] = {
    "h1": "scope_anchor_major",
    "h2": "scope_anchor_local",
    "item_header": "scope_anchor_local",
    "body": "operative",
    "rule": "operative",
    "proviso": "qualifier",
    "code_block": "continuation",
    # Identity mappings for canonical roles
    "scope_anchor_major": "scope_anchor_major",
    "scope_anchor_local": "scope_anchor_local",
    "operative": "operative",
    "qualifier": "qualifier",
    "continuation": "continuation",
}

CANONICAL_TO_LEGACY_ROLE: dict[str, str] = {
    "scope_anchor_major": "h1",
    "scope_anchor_local": "item_header",
    "operative": "body",
    "qualifier": "proviso",
    "continuation": "body",
}

RELATION_TO_CANONICAL: dict[str, str] = {
    "parent_of": "parent",
    "parent": "parent",
    "proviso_of": "qualifies",
    "qualifies": "qualifies",
    "refers_to": "cross_ref",
    "defined_in": "cross_ref",
    "cross_ref": "cross_ref",
}


def normalize_scope_role(role: str) -> str:
    """Maps either a canonical or legacy role label to its canonical domain-agnostic role."""
    return LEGACY_TO_CANONICAL_ROLE.get(role, "operative")


def to_legacy_role(role: str) -> str:
    """Maps a canonical role to its legacy role label for backward-compatible metrics/UI."""
    if role in ("h1", "h2", "item_header", "body", "proviso", "code_block", "rule"):
        return role
    return CANONICAL_TO_LEGACY_ROLE.get(role, "body")


@dataclass(frozen=True)
class ScopeEdge:
    """Directed structural or logical dependency between two atomic units in a document.

    relation values:
      - 'parent_of' (canonical: 'parent'): src (scope anchor) governs dst (operative/qualifier)
      - 'proviso_of' / 'qualifies' (canonical: 'qualifies'): dst (qualifier/exception/contraindication/caveat)
            modifies, restricts, or overrides src (main operative claim)
      - 'refers_to' / 'defined_in' (canonical: 'cross_ref'): src explicitly references dst across clauses/chunks
    """

    src_unit_index: int
    dst_unit_index: int
    relation: str  # "parent_of" | "proviso_of" | "qualifies" | "refers_to" | "defined_in"
    canonical_relation: str = ""
    confidence: float = 1.0
    is_cross_chunk: bool = False
    src_chunk_id: Optional[str] = None
    dst_chunk_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.canonical_relation:
            norm = RELATION_TO_CANONICAL.get(self.relation, self.relation)
            object.__setattr__(self, "canonical_relation", norm)

    @property
    def is_parent_edge(self) -> bool:
        return self.canonical_relation == "parent"

    @property
    def is_qualifier_edge(self) -> bool:
        return self.canonical_relation == "qualifies"

    @property
    def is_cross_ref_edge(self) -> bool:
        return self.canonical_relation == "cross_ref"


@dataclass
class UnitScopePrediction:
    """Probabilistic discourse-role and structural-signal prediction for a single atomic unit."""

    unit_index: int
    canonical_role: str  # one of CANONICAL_SCOPE_ROLES
    role_probs: dict[str, float] = field(default_factory=dict)
    onset_prob: float = 0.0
    bind_prob: float = 0.0
    qualifier_prob: float = 0.0
    section_keys: list[str] = field(default_factory=list)
    cross_ref_keys: list[str] = field(default_factory=list)

    @property
    def legacy_role(self) -> str:
        return to_legacy_role(self.canonical_role)


@dataclass
class AtomicUnit:
    """Minimal discourse unit (clause, sentence, heading, qualifier/proviso, or continuation)."""

    unit_id: str
    doc_id: str
    index: int
    text: str
    role: str = "body"  # legacy role kept for compatibility ("h1", "item_header", "body", "proviso", ...)
    parent_index: Optional[int] = None
    parent_text: str = ""
    is_gold_boundary: bool = False
    is_continuation: bool = False
    canonical_role: str = ""
    qualifier_prob: float = 0.0
    cross_ref_keys: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.canonical_role:
            self.canonical_role = normalize_scope_role(self.role)


@dataclass
class ConditionalScopeGraph:
    """Document-level Conditional Scope Graph unifying intra-chunk and cross-chunk dependencies.

    Captures three domain-agnostic dependency families:
      1. Hierarchical scope inheritance ('parent_of' / 'parent')
      2. Defeasible qualification / exception / contraindication ('proviso_of' / 'qualifies')
      3. Cross-chunk reference & definition binding ('refers_to' / 'defined_in' / 'cross_ref')
    """

    doc_id: str
    units: list[AtomicUnit] = field(default_factory=list)
    edges: list[ScopeEdge] = field(default_factory=list)
    section_registry: dict[str, int] = field(default_factory=dict)
    parser_name: str = "unknown"

    def intra_chunk_edges(self, unit_indices: set[int]) -> list[ScopeEdge]:
        return [
            e
            for e in self.edges
            if (not e.is_cross_chunk)
            and (e.src_unit_index in unit_indices)
            and (e.dst_unit_index in unit_indices)
        ]

    def cross_chunk_edges_for(self, unit_indices: set[int]) -> list[ScopeEdge]:
        return [
            e
            for e in self.edges
            if e.src_unit_index in unit_indices
            and (e.is_cross_chunk or e.dst_unit_index not in unit_indices)
        ]

    def outgoing_edges(
        self,
        unit_index: int,
        canonical_relations: Optional[Sequence[str]] = None,
    ) -> list[ScopeEdge]:
        rel_set = set(canonical_relations) if canonical_relations is not None else None
        return [
            e
            for e in self.edges
            if e.src_unit_index == unit_index
            and (rel_set is None or e.canonical_relation in rel_set)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "parser_name": self.parser_name,
            "num_units": len(self.units),
            "num_edges": len(self.edges),
            "num_parent_edges": sum(1 for e in self.edges if e.is_parent_edge),
            "num_qualifier_edges": sum(1 for e in self.edges if e.is_qualifier_edge),
            "num_cross_ref_edges": sum(1 for e in self.edges if e.is_cross_ref_edge),
            "section_registry": dict(self.section_registry),
            "edges": [
                {
                    "src": e.src_unit_index,
                    "dst": e.dst_unit_index,
                    "relation": e.relation,
                    "canonical_relation": e.canonical_relation,
                    "confidence": round(e.confidence, 4),
                    "is_cross_chunk": e.is_cross_chunk,
                    "src_chunk_id": e.src_chunk_id,
                    "dst_chunk_id": e.dst_chunk_id,
                }
                for e in self.edges
            ],
        }


@dataclass
class ReceptiveFieldMetadata:
    """Structural and scope-receptive-field context carried from chunking to compression."""

    doc_id: str
    section_path: list[str] = field(default_factory=list)
    parent_header: str = ""
    left_radius: int = 1
    right_radius: int = 1
    unit_roles: list[str] = field(default_factory=list)
    canonical_roles: list[str] = field(default_factory=list)
    boundary_energies: list[float] = field(default_factory=list)
    scope_edges: list[ScopeEdge] = field(default_factory=list)
    cross_chunk_edges: list[ScopeEdge] = field(default_factory=list)
    section_keys: list[str] = field(default_factory=list)
    scope_graph_backend: str = ""


@dataclass
class Chunk:
    """A document chunk produced by a chunker, carrying scope receptive-field metadata."""

    chunk_id: str
    doc_id: str
    text: str
    unit_indices: list[int]
    units: list[AtomicUnit] = field(default_factory=list)
    rf_meta: Optional[ReceptiveFieldMetadata] = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalQuery:
    """Fine-grained benchmark query supporting both retrieval and scope-safe compression."""

    query_id: str
    question: str
    category: str
    doc_id: Optional[str]
    gold_unit_ids: list[str] = field(default_factory=list)
    required_parent_texts: list[str] = field(default_factory=list)
    required_proviso_texts: list[str] = field(default_factory=list)
    required_constraints: list[str] = field(default_factory=list)
    expected_polarity: Optional[str] = None  # "allow" | "prohibit" | "conditional" | "ood"
    is_ood: bool = False


@dataclass
class EvaluationReport:
    """Aggregated evaluation report for chunking, retrieval, and compression."""

    experiment_name: str
    chunking_metrics: dict[str, float] = field(default_factory=dict)
    retrieval_metrics: dict[str, float] = field(default_factory=dict)
    compression_metrics: dict[str, float] = field(default_factory=dict)
