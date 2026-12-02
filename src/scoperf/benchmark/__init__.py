"""Benchmark loaders and metrics exports."""

from .legal_loader import (
    CorpusDocument,
    load_contractnli_polarity_set,
    load_legal_sandbox,
    load_legalbench_rag_subset,
)
from .legacy_rag_agent import build_legacy_queries, load_legacy_rag_agent_corpus
from .metrics import (
    compute_chunking_metrics,
    compute_compression_metrics,
    compute_pk_and_windowdiff,
    compute_retrieval_metrics,
)

__all__ = [
    "CorpusDocument",
    "load_legal_sandbox",
    "load_legalbench_rag_subset",
    "load_contractnli_polarity_set",
    "load_legacy_rag_agent_corpus",
    "build_legacy_queries",
    "compute_pk_and_windowdiff",
    "compute_chunking_metrics",
    "compute_retrieval_metrics",
    "compute_compression_metrics",
]
