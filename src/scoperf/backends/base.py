"""Abstract interfaces for embeddings, conditional entropy scoring, pruners, and scope graph parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

import numpy as np

from scoperf.models import ConditionalScopeGraph, UnitScopePrediction


class Embedder(ABC):
    """Abstract dense text embedding interface."""

    embed_call_count: int = 0
    embedded_char_count: int = 0

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized embedding matrix of shape (N, D)."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def reset_stats(self) -> None:
        self.embed_call_count = 0
        self.embedded_char_count = 0


class ConditionalEntropyScorer(ABC):
    """Abstract SLM / LM conditional entropy and mutual information estimator."""

    @abstractmethod
    def entropy_bits(self, text: str) -> float:
        """Estimate per-token self-information H(X) in bits."""

    @abstractmethod
    def conditional_entropy_bits(self, target: str, condition: str) -> float:
        """Estimate H(target | condition) in bits."""

    def mutual_information(self, query: str, candidate: str) -> float:
        """I(Q; C) = max(0, H(Q) - H(Q | C))."""
        h_q = self.entropy_bits(query)
        h_q_given_c = self.conditional_entropy_bits(query, candidate)
        return max(0.0, h_q - h_q_given_c)


class SentencePrunerScorer(ABC):
    """Abstract external sentence-level pruner interface (e.g., Provence ICLR 2025, EXIT).

    Allows ScopeRF to act as an orthogonal, training-free scope-closure wrapper
    on top of any neural context pruner!
    """

    @abstractmethod
    def score_sentences(self, query: str, sentences: Sequence[str]) -> list[float]:
        """Return a relevance/keep probability score for each sentence in [0, 1]."""


class ScopeGraphParser(ABC):
    """Abstract domain-agnostic Conditional Scope Graph parser.

    Replaces brittle domain-specific regexes with pluggable probabilistic unit role
    classification (scope_anchor_major / scope_anchor_local / operative / qualifier / continuation)
    and intra-chunk + cross-chunk dependency edge prediction (parent_of / qualifies / refers_to).
    """

    name: str = "base_scope_parser"

    @abstractmethod
    def predict_units(self, unit_texts: Sequence[str]) -> list[UnitScopePrediction]:
        """Predicts canonical discourse roles, onset/bind probabilities, and cross-ref keys."""

    @abstractmethod
    def build_scope_graph(
        self,
        doc_id: str,
        unit_texts: Sequence[str],
        predictions: Optional[Sequence[UnitScopePrediction]] = None,
        unit_chunk_ids: Optional[dict[int, str]] = None,
    ) -> ConditionalScopeGraph:
        """Constructs a document-level ConditionalScopeGraph (parent, qualifier, and cross-ref edges)."""

    def unload(self) -> None:
        """Optional hook to release GPU/accelerator memory for neural parsers."""
        return None
