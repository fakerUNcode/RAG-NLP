"""Baseline context compressors: NoCompression, AbsoluteEntropy, IsolatedMI, and ExternalPrunerBaseline."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Sequence

from scoperf.backends.base import ConditionalEntropyScorer, SentencePrunerScorer
from scoperf.backends.local_offline import tokenize_zh_en
from scoperf.chunking.amrf_chunker import is_proviso_text
from scoperf.models import Chunk

CONSTRAINT_PATTERN = re.compile(
    r"(?:禁止|避免|严禁|切勿|勿|不可|不能|不要|无需|必须|不得|除外|但书|不推荐|"
    r"shall\s+not|must\s+not|may\s+not|prohibited|forbidden|unless|except|provided,?\s+however|notwithstanding|"
    r"within\s+\d+\s+(?:business\s+|calendar\s+)?(?:days?|months?|years?)|"
    r"≤|≥|<|>|℃|°c|分钟|日内|工作日|cm|斤|\$[\d,]+|\d+%)",
    re.IGNORECASE,
)


@dataclass
class CandidateUnit:
    global_idx: int
    chunk_idx: int
    unit_index: int  # original document unit index (-1 for virtual parent anchor)
    text: str
    role: str
    parent_text: str
    anchor_global_idx: int | None
    proviso_global_indices: list[int] = field(default_factory=list)
    governed_main_idx: int | None = None
    has_constraint: bool = False
    is_proviso: bool = False
    tokens: set[str] = field(default_factory=set)


def extract_candidate_units(chunks: Sequence[Chunk]) -> list[CandidateUnit]:
    """Flattens retrieved chunks into CandidateUnits preserving parent and proviso scope edges."""
    candidates: list[CandidateUnit] = []
    seen_anchor_text_to_idx: dict[tuple[str, str], int] = {}
    g_idx = 0

    for c_idx, chunk in enumerate(chunks):
        parent_header = chunk.rf_meta.parent_header if chunk.rf_meta else ""
        chunk_unit_texts = [u.text for u in chunk.units] if chunk.units else [
            ln.strip() for ln in chunk.text.splitlines() if ln.strip()
        ]
        chunk_roles = [u.role for u in chunk.units] if chunk.units else ["body"] * len(chunk_unit_texts)
        chunk_unit_indices = (
            [u.index for u in chunk.units]
            if chunk.units
            else list(range(len(chunk_unit_texts)))
        )

        # Inject external parent header as virtual anchor if missing inside chunk text
        if parent_header and all(parent_header not in t for t in chunk_unit_texts):
            key = (chunk.doc_id, parent_header)
            if key not in seen_anchor_text_to_idx:
                seen_anchor_text_to_idx[key] = g_idx
                candidates.append(
                    CandidateUnit(
                        global_idx=g_idx,
                        chunk_idx=c_idx,
                        unit_index=-1,
                        text=parent_header,
                        role="item_header",
                        parent_text="",
                        anchor_global_idx=None,
                        has_constraint=False,
                        is_proviso=False,
                        tokens=set(tokenize_zh_en(parent_header)),
                    )
                )
                g_idx += 1

        local_anchor_idx: int | None = seen_anchor_text_to_idx.get((chunk.doc_id, parent_header))
        doc_idx_to_global: dict[int, int] = {}
        last_main_global: int | None = None

        for l_idx, (u_idx, u_text, u_role) in enumerate(zip(chunk_unit_indices, chunk_unit_texts, chunk_roles)):
            is_header = u_role in ("h1", "item_header") or bool(
                re.match(
                    r"^(?:##?\s+\S+|[一二三四五六七八九十]+、|第[一二三四五六七八九十百千0-9]+[章条]|"
                    r"ARTICLE\s+[IVXLC0-9]+|Section\s+\d+|Clause\s+\d+|\d+(?:\.\d+)*\.?\s+\S+)",
                    u_text,
                    re.IGNORECASE,
                )
            )
            proviso_flag = (u_role == "proviso") or is_proviso_text(u_text)

            anchor_ref = None
            if is_header:
                seen_anchor_text_to_idx[(chunk.doc_id, u_text)] = g_idx
                local_anchor_idx = g_idx
                last_main_global = g_idx
            else:
                u_parent = (
                    chunk.units[l_idx].parent_text
                    if (chunk.units and l_idx < len(chunk.units))
                    else parent_header
                )
                if u_parent and (chunk.doc_id, u_parent) in seen_anchor_text_to_idx:
                    anchor_ref = seen_anchor_text_to_idx[(chunk.doc_id, u_parent)]
                else:
                    anchor_ref = local_anchor_idx

            cand = CandidateUnit(
                global_idx=g_idx,
                chunk_idx=c_idx,
                unit_index=u_idx,
                text=u_text,
                role="item_header" if is_header else ("proviso" if proviso_flag else u_role),
                parent_text=parent_header,
                anchor_global_idx=anchor_ref,
                governed_main_idx=last_main_global if (proviso_flag and last_main_global is not None) else None,
                has_constraint=bool(CONSTRAINT_PATTERN.search(u_text)),
                is_proviso=proviso_flag,
                tokens=set(tokenize_zh_en(u_text)),
            )
            candidates.append(cand)
            doc_idx_to_global[u_idx] = g_idx

            if proviso_flag and last_main_global is not None and last_main_global != g_idx:
                candidates[last_main_global].proviso_global_indices.append(g_idx)
            elif not is_header:
                last_main_global = g_idx

            g_idx += 1

        # Reconcile explicit ScopeEdges from chunk.rf_meta if present
        if chunk.rf_meta and chunk.rf_meta.scope_edges:
            for edge in chunk.rf_meta.scope_edges:
                src_g = doc_idx_to_global.get(edge.src_unit_index)
                dst_g = doc_idx_to_global.get(edge.dst_unit_index)
                if src_g is None or dst_g is None:
                    continue
                if edge.relation == "parent_of":
                    candidates[dst_g].anchor_global_idx = src_g
                elif edge.relation == "proviso_of":
                    if dst_g not in candidates[src_g].proviso_global_indices:
                        candidates[src_g].proviso_global_indices.append(dst_g)
                    candidates[dst_g].governed_main_idx = src_g

    return candidates


class BaseCompressor(ABC):
    name: str = "base"

    @abstractmethod
    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        """Compresses retrieved chunks into a purified context string."""


class NoCompression(BaseCompressor):
    def __init__(self) -> None:
        self.name = "NoCompression"

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        return "\n".join(c.text for c in chunks)


class AbsoluteEntropyCompressor(BaseCompressor):
    """Baseline 1: Naive absolute Shannon entropy H(u) filtering."""

    def __init__(self, scorer: ConditionalEntropyScorer, budget_ratio: float = 0.45):
        self.name = f"AbsEntropy(r={budget_ratio:.2f})"
        self.scorer = scorer
        self.budget_ratio = budget_ratio

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        budget_chars = max(40, int(len(raw_text) * self.budget_ratio))
        candidates = extract_candidate_units(chunks)
        scored = sorted(candidates, key=lambda u: self.scorer.entropy_bits(u.text), reverse=True)
        chosen: set[int] = set()
        used = 0
        for u in scored:
            add = len(u.text) + (1 if chosen else 0)
            if chosen and used + add > budget_chars:
                continue
            chosen.add(u.global_idx)
            used += add
        return "\n".join(u.text for u in candidates if u.global_idx in chosen)


class IsolatedMICompressor(BaseCompressor):
    """Baseline 2: Isolated sentence-level Mutual Information I(Q; u) without scope closure."""

    def __init__(self, scorer: ConditionalEntropyScorer, budget_ratio: float = 0.45):
        self.name = f"IsolatedMI(r={budget_ratio:.2f})"
        self.scorer = scorer
        self.budget_ratio = budget_ratio

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        budget_chars = max(40, int(len(raw_text) * self.budget_ratio))
        candidates = extract_candidate_units(chunks)
        scored = sorted(
            candidates,
            key=lambda u: self.scorer.mutual_information(query, u.text),
            reverse=True,
        )
        chosen: set[int] = set()
        used = 0
        for u in scored:
            add = len(u.text) + (1 if chosen else 0)
            if chosen and used + add > budget_chars:
                continue
            chosen.add(u.global_idx)
            used += add
        return "\n".join(u.text for u in candidates if u.global_idx in chosen)


class ExternalPrunerBaseline(BaseCompressor):
    """Baseline 3: Raw external neural pruner (e.g., Provence ICLR 2025) without ScopeRF closure."""

    def __init__(self, pruner: SentencePrunerScorer, budget_ratio: float = 0.45, label: str = "Provence"):
        self.name = f"{label}(r={budget_ratio:.2f})"
        self.pruner = pruner
        self.budget_ratio = budget_ratio

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        budget_chars = max(40, int(len(raw_text) * self.budget_ratio))
        candidates = extract_candidate_units(chunks)
        if not candidates:
            return raw_text
        scores = self.pruner.score_sentences(query, [u.text for u in candidates])
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        chosen: set[int] = set()
        used = 0
        for idx in order:
            u = candidates[idx]
            add = len(u.text) + (1 if chosen else 0)
            if chosen and used + add > budget_chars:
                continue
            chosen.add(u.global_idx)
            used += add
        return "\n".join(u.text for u in candidates if u.global_idx in chosen)
