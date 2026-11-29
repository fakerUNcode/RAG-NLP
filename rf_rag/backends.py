"""Pluggable embedding, sparse retrieval, and conditional entropy scoring backends.

Provides zero-dependency local implementations (NumPy/SciPy) for deterministic
reproducible research experiments, plus optional adapters for DashScope / HuggingFace.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from typing import Iterable, Sequence

import numpy as np


def tokenize_zh_en(text: str) -> list[str]:
    """Mixed Chinese-English tokenizer preserving numbers, units, and operators.

    Produces unigrams + Chinese character bigrams for strong semantic/lexical
    discrimination on domain constraints (e.g., '25℃', '130-150斤', '禁止', '!=')
    without requiring external tokenizer binaries.
    """
    if not text:
        return []
    tokens: list[str] = []
    # Extract alphanumeric/operator spans and CJK spans separately
    segments = re.findall(r"[A-Za-z0-9_]+(?:[.\-≤≥<>!=]+[A-Za-z0-9_℃%]+)*|[\u4e00-\u9fff]+", text)
    for seg in segments:
        if re.match(r"^[\u4e00-\u9fff]+$", seg):
            chars = list(seg)
            tokens.extend(chars)
            for i in range(len(chars) - 1):
                tokens.append(chars[i] + chars[i + 1])
            if len(chars) >= 3:
                for i in range(len(chars) - 2):
                    tokens.append(chars[i] + chars[i + 1] + chars[i + 2])
        else:
            low = seg.lower()
            tokens.append(low)
            # Also split hyphenated numeric ranges like 130-150
            sub_nums = re.findall(r"\d+(?:\.\d+)?|[a-z_]+", low)
            if len(sub_nums) > 1:
                tokens.extend(sub_nums)
    return tokens


def char_ngram_tokens(text: str) -> list[str]:
    """Token stream suitable for language-model perplexity / conditional entropy."""
    if not text:
        return []
    return re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[≤≥<>!=℃%+\-*/]", text.lower())


class Embedder(ABC):
    """Abstract text embedding interface."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized embedding matrix of shape (N, D)."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LocalTfidfSvdEmbedder(Embedder):
    """Deterministic local dense embedder built on TF-IDF + SVD latent semantic projection.

    Fits on the corpus to map sparse n-gram co-occurrences into a dense continuous
    manifold space, making all cosine similarity and SVD-manifold experiments
    reproducible offline without API keys.
    """

    def __init__(self, max_dim: int = 256, min_df: int = 1):
        self.max_dim = max_dim
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.projection: np.ndarray | None = None
        self.embed_call_count: int = 0
        self.embedded_char_count: int = 0

    def fit(self, corpus: Sequence[str]) -> "LocalTfidfSvdEmbedder":
        doc_freq: Counter[str] = Counter()
        tokenized = [tokenize_zh_en(t) for t in corpus]
        n_docs = max(len(tokenized), 1)
        for toks in tokenized:
            doc_freq.update(set(toks))

        terms = [t for t, df in sorted(doc_freq.items()) if df >= self.min_df]
        self.vocab = {t: idx for idx, t in enumerate(terms)}
        vocab_size = len(self.vocab)
        if vocab_size == 0:
            self.idf = np.ones(1, dtype=np.float64)
            self.projection = np.eye(1, dtype=np.float64)
            return self

        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + doc_freq[t])) + 1.0 for t in terms],
            dtype=np.float64,
        )
        tfidf = self._build_tfidf_matrix(tokenized)
        # Compact SVD via truncated eigendecomposition on Gram or covariance matrix
        dim = min(self.max_dim, tfidf.shape[0], tfidf.shape[1])
        if dim < 1:
            self.projection = np.eye(vocab_size, 1, dtype=np.float64)
            return self
        _, _, vt = np.linalg.svd(tfidf, full_matrices=False)
        self.projection = vt[:dim].T  # (V, dim)
        return self

    def _build_tfidf_matrix(self, tokenized: Sequence[list[str]]) -> np.ndarray:
        v_size = max(len(self.vocab), 1)
        mat = np.zeros((len(tokenized), v_size), dtype=np.float64)
        for row_idx, toks in enumerate(tokenized):
            if not toks:
                continue
            counts = Counter(toks)
            for tok, cnt in counts.items():
                col_idx = self.vocab.get(tok)
                if col_idx is not None:
                    mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * self.idf[col_idx]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return mat / norms

    def reset_stats(self) -> None:
        self.embed_call_count = 0
        self.embedded_char_count = 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if self.projection is None or self.idf is None:
            raise RuntimeError("LocalTfidfSvdEmbedder must be fit() before calling embed_documents().")
        self.embed_call_count += len(texts)
        self.embedded_char_count += sum(len(t) for t in texts)
        tokenized = [tokenize_zh_en(t) for t in texts]
        tfidf = self._build_tfidf_matrix(tokenized)
        dense = tfidf @ self.projection
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return dense / norms


class DashScopeEmbedderAdapter(Embedder):
    """Optional adapter wrapping langchain_community.embeddings.DashScopeEmbeddings."""

    def __init__(self, model: str = "text-embedding-v4"):
        from langchain_community.embeddings import DashScopeEmbeddings  # type: ignore

        self._client = DashScopeEmbeddings(model=model)
        self.embed_call_count = 0
        self.embedded_char_count = 0

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.embed_call_count += len(texts)
        self.embedded_char_count += sum(len(t) for t in texts)
        vecs = np.asarray(self._client.embed_documents(list(texts)), dtype=np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return vecs / norms

    def embed_query(self, text: str) -> np.ndarray:
        self.embed_call_count += 1
        self.embedded_char_count += len(text)
        vec = np.asarray(self._client.embed_query(text), dtype=np.float64)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-12 else vec


class BM25Retriever:
    """Okapi BM25 sparse retriever for hybrid search."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 1.0
        self.idf: dict[str, float] = {}

    def fit(self, documents: Sequence[str]) -> "BM25Retriever":
        self.doc_tokens = []
        self.doc_lens = []
        df: Counter[str] = Counter()
        for doc in documents:
            toks = tokenize_zh_en(doc)
            cnt = Counter(toks)
            self.doc_tokens.append(cnt)
            self.doc_lens.append(len(toks))
            df.update(cnt.keys())
        n_docs = max(len(documents), 1)
        self.avgdl = sum(self.doc_lens) / n_docs if n_docs > 0 else 1.0
        self.idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        return self

    def score_all(self, query: str) -> np.ndarray:
        q_toks = tokenize_zh_en(query)
        scores = np.zeros(len(self.doc_tokens), dtype=np.float64)
        for idx, (cnt, dl) in enumerate(zip(self.doc_tokens, self.doc_lens)):
            s = 0.0
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-9)))
            for qt in q_toks:
                tf = cnt.get(qt, 0)
                if tf > 0:
                    idf = self.idf.get(qt, 0.0)
                    s += idf * (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            scores[idx] = s
        return scores


class ConditionalEntropyScorer(ABC):
    """Abstract SLM / LM conditional entropy and mutual information estimator."""

    @abstractmethod
    def entropy_bits(self, text: str) -> float:
        """Estimate per-token self-information H(X) in bits."""

    @abstractmethod
    def conditional_entropy_bits(self, target: str, condition: str) -> float:
        """Estimate H(target | condition) in bits."""

    def mutual_information(self, query: str, candidate: str) -> float:
        """I(Q; C) = H(Q) - H(Q | C)."""
        h_q = self.entropy_bits(query)
        h_q_given_c = self.conditional_entropy_bits(query, candidate)
        return max(0.0, h_q - h_q_given_c)


class InterpolatedNgramEntropyScorer(ConditionalEntropyScorer):
    """Interpolated bigram/unigram language model + conditional copy/semantic mixture.

    Models a lightweight SLM (e.g., 0.5B parameter proxy) deterministically offline:
    - Unconditional token probabilities P_LM(w_t | w_{t-1}) are learned from the domain corpus.
    - Conditioning on context C mixes P_LM with context-induced token & bigram boost
      P(w_t | C, w_{t-1}), naturally reducing H(Q | C) when C explains Q's content
      tokens, constraints, or numerical conditions, while leaving H(Q | C) high for
      high-entropy irrelevant noise!
    """

    def __init__(self, smoothing: float = 0.35, context_mix: float = 0.68):
        self.smoothing = smoothing
        self.context_mix = context_mix
        self.unigram_counts: Counter[str] = Counter()
        self.bigram_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.total_tokens: int = 0
        self.vocab_size: int = 1

    def fit(self, corpus: Iterable[str]) -> "InterpolatedNgramEntropyScorer":
        self.unigram_counts.clear()
        self.bigram_counts.clear()
        for doc in corpus:
            toks = ["<bos>"] + char_ngram_tokens(doc) + ["<eos>"]
            for i in range(1, len(toks)):
                prev_t, cur_t = toks[i - 1], toks[i]
                self.unigram_counts[cur_t] += 1
                self.bigram_counts[prev_t][cur_t] += 1
        self.total_tokens = max(sum(self.unigram_counts.values()), 1)
        self.vocab_size = max(len(self.unigram_counts), 1)
        return self

    def _base_prob(self, prev_tok: str, tok: str) -> float:
        p_uni = (self.unigram_counts[tok] + self.smoothing) / (
            self.total_tokens + self.smoothing * (self.vocab_size + 1)
        )
        prev_total = sum(self.bigram_counts[prev_tok].values())
        if prev_total == 0:
            return p_uni
        p_bi = (self.bigram_counts[prev_tok][tok] + 0.1) / (prev_total + 0.1 * (self.vocab_size + 1))
        return 0.65 * p_bi + 0.35 * p_uni

    def entropy_bits(self, text: str) -> float:
        toks = ["<bos>"] + char_ngram_tokens(text)
        if len(toks) <= 1:
            return 0.0
        nll = 0.0
        for i in range(1, len(toks)):
            p = max(self._base_prob(toks[i - 1], toks[i]), 1e-12)
            nll -= math.log2(p)
        return nll / (len(toks) - 1)

    def conditional_entropy_bits(self, target: str, condition: str) -> float:
        q_toks = ["<bos>"] + char_ngram_tokens(target)
        if len(q_toks) <= 1:
            return 0.0
        c_toks = char_ngram_tokens(condition)
        if not c_toks:
            return self.entropy_bits(target)

        c_uni = Counter(c_toks)
        c_bi: dict[str, Counter[str]] = defaultdict(Counter)
        for i in range(1, len(c_toks)):
            c_bi[c_toks[i - 1]][c_toks[i]] += 1
        c_len = max(len(c_toks), 1)

        # Also extract semantic/numerical tokens from condition to capture range/concept overlap
        c_sem = set(tokenize_zh_en(condition))

        nll = 0.0
        for i in range(1, len(q_toks)):
            prev_t, cur_t = q_toks[i - 1], q_toks[i]
            p_base = self._base_prob(prev_t, cur_t)

            # Context-induced predictive distribution (simulates KV-cache attention copy/explanation)
            p_ctx_uni = (c_uni[cur_t] + 0.02) / (c_len + 0.02 * (self.vocab_size + 1))
            bi_denom = sum(c_bi[prev_t].values())
            p_ctx_bi = (c_bi[prev_t][cur_t] / bi_denom) if bi_denom > 0 else 0.0
            p_ctx = 0.55 * p_ctx_uni + 0.45 * p_ctx_bi

            # Boost when multi-char semantic token or numeric anchor is matched
            if cur_t in c_sem:
                p_ctx = max(p_ctx, 0.25)

            p_cond = (1.0 - self.context_mix) * p_base + self.context_mix * max(p_ctx, p_base)
            nll -= math.log2(max(p_cond, 1e-12))

        return nll / (len(q_toks) - 1)
