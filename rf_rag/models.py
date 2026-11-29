"""Core data models for the Unified Local Receptive Field (ULRF) framework."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ReceptiveFieldMetadata:
    """Structural and receptive-field context attached to a chunk or atomic unit."""

    doc_id: str
    section_path: list[str] = field(default_factory=list)
    parent_header: str = ""
    left_radius: int = 1
    right_radius: int = 1
    unit_roles: list[str] = field(default_factory=list)
    boundary_energies: list[float] = field(default_factory=list)


@dataclass
class AtomicUnit:
    """A minimal discourse unit (sentence, rule line, heading, or code block)."""

    unit_id: str
    doc_id: str
    index: int
    text: str
    role: str = "body"  # "h1", "h2", "item_header", "body", "code_block"
    parent_index: Optional[int] = None
    parent_text: str = ""
    is_gold_boundary: bool = False
    is_continuation: bool = False


@dataclass
class Chunk:
    """A document chunk produced by a chunker, carrying receptive-field metadata."""

    chunk_id: str
    doc_id: str
    text: str
    unit_indices: list[int]
    units: list[AtomicUnit] = field(default_factory=list)
    rf_meta: Optional[ReceptiveFieldMetadata] = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalQuery:
    """A benchmark query with fine-grained retrieval and compression ground truth."""

    query_id: str
    question: str
    category: str  # single_fact, anaphora_parent, negation_constraint, numerical_boundary, multi_aspect, out_of_domain
    doc_id: Optional[str]
    gold_unit_ids: list[str] = field(default_factory=list)
    required_parent_texts: list[str] = field(default_factory=list)
    required_constraints: list[str] = field(default_factory=list)
    is_ood: bool = False


@dataclass
class EvaluationReport:
    """Aggregated metrics for chunking, retrieval, and compression."""

    experiment_name: str
    chunking_metrics: dict[str, float] = field(default_factory=dict)
    retrieval_metrics: dict[str, float] = field(default_factory=dict)
    compression_metrics: dict[str, float] = field(default_factory=dict)
