"""Fine-grained evaluation benchmark for RAG chunking, retrieval, and compression."""

from .corpus_builder import CorpusDocument, load_rag_benchmark_corpus
from .metrics import (
    compute_chunking_metrics,
    compute_compression_metrics,
    compute_retrieval_metrics,
)
from .queries import build_benchmark_queries

__all__ = [
    "CorpusDocument",
    "load_rag_benchmark_corpus",
    "build_benchmark_queries",
    "compute_chunking_metrics",
    "compute_retrieval_metrics",
    "compute_compression_metrics",
]
