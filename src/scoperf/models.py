"""Core data models for ScopeRF-RAG with explicit Discourse/Legal Scope Graphs."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class ScopeEdge:
    """Directed structural or logical dependency between two atomic units in a chunk.

    relation types:
      - 'parent_of': src (section/article header) governs dst (clause body)
      - 'proviso_of': dst (exception/proviso clause, e.g. 'Provided, however' / '但……除外')
                      modifies or restricts src (main operative clause)
      - 'definition_of': src defines a legal term referenced by dst
    """

    src_unit_index: int
    dst_unit_index: int
    relation: str  # "parent_of" | "proviso_of" | "definition_of"


@dataclass
class ReceptiveFieldMetadata:
    """Structural and scope-receptive-field context carried from chunking to compression."""

    doc_id: str
    section_path: list[str] = field(default_factory=list)
    parent_header: str = ""
    left_radius: int = 1
    right_radius: int = 1
    unit_roles: list[str] = field(default_factory=list)
    boundary_energies: list[float] = field(default_factory=list)
    scope_edges: list[ScopeEdge] = field(default_factory=list)


@dataclass
class AtomicUnit:
    """Minimal discourse unit (clause, sentence, heading, proviso, rule line, or code block)."""

    unit_id: str
    doc_id: str
    index: int
    text: str
    role: str = "body"  # "h1", "h2", "item_header", "body", "proviso", "code_block", "rule"
    parent_index: Optional[int] = None
    parent_text: str = ""
    is_gold_boundary: bool = False
    is_continuation: bool = False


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
