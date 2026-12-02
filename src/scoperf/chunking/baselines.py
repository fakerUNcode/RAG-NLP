"""Baseline chunkers: FixedCharChunker and SymmetricSemanticChunker."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from scoperf.backends.base import Embedder
from scoperf.models import AtomicUnit, Chunk


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class BaseChunker(ABC):
    """Abstract base class for text chunkers operating strictly on unlabeled unit strings."""

    name: str = "base"

    @abstractmethod
    def chunk(self, doc_id: str, unit_texts: Sequence[str]) -> list[Chunk]:
        """Splits a sequence of raw unit strings into Chunks."""


class FixedCharChunker(BaseChunker):
    """Baseline 1: Mechanical fixed-length character chunker (mirrors RecursiveCharacterTextSplitter)."""

    def __init__(self, chunk_size: int = 260, chunk_overlap_units: int = 1):
        self.name = f"FixedChar({chunk_size})"
        self.chunk_size = chunk_size
        self.chunk_overlap_units = chunk_overlap_units

    def chunk(self, doc_id: str, unit_texts: Sequence[str]) -> list[Chunk]:
        if not unit_texts:
            return []
        chunks: list[Chunk] = []
        n = len(unit_texts)
        start = 0
        c_idx = 0
        while start < n:
            cur_len = 0
            indices: list[int] = []
            i = start
            while i < n:
                t = unit_texts[i]
                add_len = len(t) + (1 if indices else 0)
                if indices and cur_len + add_len > self.chunk_size:
                    break
                indices.append(i)
                cur_len += add_len
                i += 1
            text = "\n".join(unit_texts[j] for j in indices)
            units = [
                AtomicUnit(unit_id=f"{doc_id}::u{j:04d}", doc_id=doc_id, index=j, text=unit_texts[j].strip())
                for j in indices
            ]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{c_idx:04d}",
                    doc_id=doc_id,
                    text=text,
                    unit_indices=indices,
                    units=units,
                )
            )
            c_idx += 1
            if i >= n:
                break
            start = max(start + 1, i - self.chunk_overlap_units)
        return chunks


class SymmetricSemanticChunker(BaseChunker):
    """Baseline 2: Symmetric sliding-window (buffer=1, size=3) + percentile threshold chunker."""

    def __init__(
        self,
        embedder: Embedder,
        buffer_size: int = 1,
        percentile_threshold: float = 80.0,
        max_chunk_chars: int = 900,
    ):
        self.name = f"SymSemantic(buf={buffer_size},p={int(percentile_threshold)})"
        self.embedder = embedder
        self.buffer_size = buffer_size
        self.percentile_threshold = percentile_threshold
        self.max_chunk_chars = max_chunk_chars

    def chunk(self, doc_id: str, unit_texts: Sequence[str]) -> list[Chunk]:
        n = len(unit_texts)
        if n == 0:
            return []
        if n == 1:
            return [self._make_chunk(doc_id, 0, [0], unit_texts)]

        windows: list[str] = []
        for i in range(n):
            lo = max(0, i - self.buffer_size)
            hi = min(n, i + self.buffer_size + 1)
            windows.append(" ".join(unit_texts[j].strip() for j in range(lo, hi)))

        vecs = self.embedder.embed_documents(windows)
        distances = np.array([1.0 - cosine_sim(vecs[i], vecs[i + 1]) for i in range(n - 1)], dtype=np.float64)
        tau = float(np.percentile(distances, self.percentile_threshold))

        breakpoints = [i for i, d in enumerate(distances) if d > tau]
        chunks: list[Chunk] = []
        start = 0
        c_idx = 0
        for bp in breakpoints + [n - 1]:
            end = bp + 1
            sub_start = start
            while sub_start < end:
                cur_len = 0
                sub_indices: list[int] = []
                k = sub_start
                while k < end:
                    add_len = len(unit_texts[k]) + (1 if sub_indices else 0)
                    if sub_indices and cur_len + add_len > self.max_chunk_chars:
                        break
                    sub_indices.append(k)
                    cur_len += add_len
                    k += 1
                chunks.append(self._make_chunk(doc_id, c_idx, sub_indices, unit_texts))
                c_idx += 1
                sub_start = k
            start = end
        return chunks

    @staticmethod
    def _make_chunk(doc_id: str, c_idx: int, indices: list[int], unit_texts: Sequence[str]) -> Chunk:
        text = "\n".join(unit_texts[j] for j in indices)
        units = [
            AtomicUnit(unit_id=f"{doc_id}::u{j:04d}", doc_id=doc_id, index=j, text=unit_texts[j].strip())
            for j in indices
        ]
        return Chunk(
            chunk_id=f"{doc_id}::c{c_idx:04d}",
            doc_id=doc_id,
            text=text,
            unit_indices=indices,
            units=units,
        )
