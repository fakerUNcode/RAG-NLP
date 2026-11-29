"""Hybrid Dense + BM25 + RRF Retriever for evaluating chunk quality end-to-end."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from rf_rag.backends import BM25Retriever, Embedder
from rf_rag.models import Chunk


class HybridRRFRetriever:
    """Dual-path Dense + BM25 retriever fused via Reciprocal Rank Fusion (k=60)."""

    def __init__(self, embedder: Embedder, k_rrf: int = 60, mode: str = "hybrid"):
        if mode not in ("dense", "sparse", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        self.embedder = embedder
        self.k_rrf = k_rrf
        self.mode = mode
        self.chunks: list[Chunk] = []
        self.chunk_vecs: np.ndarray | None = None
        self.bm25 = BM25Retriever()

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        texts = [self._indexable_text(c) for c in self.chunks]
        if self.mode in ("dense", "hybrid"):
            self.chunk_vecs = self.embedder.embed_documents(texts)
        if self.mode in ("sparse", "hybrid"):
            self.bm25.fit(texts)

    @staticmethod
    def _indexable_text(chunk: Chunk) -> str:
        # If chunk carries receptive-field parent metadata, prepend parent header
        # when not already present in chunk text (hierarchical contextual indexing).
        if chunk.rf_meta and chunk.rf_meta.parent_header:
            p = chunk.rf_meta.parent_header.strip()
            if p and p not in chunk.text:
                return f"{p}\n{chunk.text}"
        return chunk.text

    def retrieve(self, query: str, top_k: int = 5, recall_k: int = 20) -> list[Chunk]:
        n = len(self.chunks)
        if n == 0:
            return []

        if self.mode == "dense":
            assert self.chunk_vecs is not None
            q_vec = self.embedder.embed_query(query)
            scores = self.chunk_vecs @ q_vec
            order = np.argsort(-scores)[:top_k]
            return [self.chunks[int(i)] for i in order]

        if self.mode == "sparse":
            scores = self.bm25.score_all(query)
            order = np.argsort(-scores)[:top_k]
            return [self.chunks[int(i)] for i in order]

        # Hybrid RRF
        assert self.chunk_vecs is not None
        q_vec = self.embedder.embed_query(query)
        dense_scores = self.chunk_vecs @ q_vec
        sparse_scores = self.bm25.score_all(query)

        dense_order = np.argsort(-dense_scores)[:recall_k]
        sparse_order = np.argsort(-sparse_scores)[:recall_k]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_order, start=1):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.k_rrf + rank)
        for rank, idx in enumerate(sparse_order, start=1):
            if sparse_scores[int(idx)] > 0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.k_rrf + rank)

        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: (-rrf_scores[i], -dense_scores[i]))[:top_k]
        return [self.chunks[i] for i in ranked_indices]
