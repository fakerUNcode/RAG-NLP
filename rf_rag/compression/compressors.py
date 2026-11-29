"""Context Compression algorithms: baselines and Receptive-Field Mutual Information Compressor."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from rf_rag.backends import ConditionalEntropyScorer, tokenize_zh_en
from rf_rag.models import Chunk


_CONSTRAINT_PATTERN = re.compile(
    r"(?:禁止|避免|严禁|切勿|勿|不可|不能|不要|无需|必须|不推荐|≤|≥|<|>|℃|°c|分钟|cm|斤)",
    re.IGNORECASE,
)


@dataclass
class _CandidateUnit:
    global_idx: int
    chunk_idx: int
    local_idx: int
    text: str
    role: str
    parent_text: str
    anchor_global_idx: int | None
    has_constraint: bool
    tokens: set[str]


def _extract_candidates(chunks: Sequence[Chunk]) -> list[_CandidateUnit]:
    """Flattens retrieved chunks into atomic candidate units with receptive-field anchor links."""
    candidates: list[_CandidateUnit] = []
    seen_anchor_text_to_idx: dict[tuple[str, str], int] = {}
    g_idx = 0

    for c_idx, chunk in enumerate(chunks):
        parent_header = chunk.rf_meta.parent_header if chunk.rf_meta else ""
        # Check if parent header already appears inside chunk units; if not, keep as virtual anchor prefix
        chunk_unit_texts = [u.text for u in chunk.units] if chunk.units else [
            ln.strip() for ln in chunk.text.splitlines() if ln.strip()
        ]
        chunk_roles = (
            [u.role for u in chunk.units]
            if chunk.units
            else ["body"] * len(chunk_unit_texts)
        )

        # If chunk carries an external parent_header from receptive-field metadata not inside chunk
        if parent_header and all(parent_header not in t for t in chunk_unit_texts):
            key = (chunk.doc_id, parent_header)
            if key not in seen_anchor_text_to_idx:
                seen_anchor_text_to_idx[key] = g_idx
                candidates.append(
                    _CandidateUnit(
                        global_idx=g_idx,
                        chunk_idx=c_idx,
                        local_idx=-1,
                        text=parent_header,
                        role="item_header",
                        parent_text="",
                        anchor_global_idx=None,
                        has_constraint=False,
                        tokens=set(tokenize_zh_en(parent_header)),
                    )
                )
                g_idx += 1

        local_anchor_idx: int | None = seen_anchor_text_to_idx.get((chunk.doc_id, parent_header))
        for l_idx, (u_text, u_role) in enumerate(zip(chunk_unit_texts, chunk_roles)):
            is_header = u_role in ("h1", "item_header") or bool(
                re.match(r"^(?:##?\s+\S+|[一二三四五六七八九十]+、|\d+\.\s+\S+)", u_text)
            )
            anchor_ref = None
            if is_header:
                seen_anchor_text_to_idx[(chunk.doc_id, u_text)] = g_idx
                local_anchor_idx = g_idx
            else:
                u_parent = chunk.units[l_idx].parent_text if (chunk.units and l_idx < len(chunk.units)) else parent_header
                if u_parent and (chunk.doc_id, u_parent) in seen_anchor_text_to_idx:
                    anchor_ref = seen_anchor_text_to_idx[(chunk.doc_id, u_parent)]
                else:
                    anchor_ref = local_anchor_idx

            candidates.append(
                _CandidateUnit(
                    global_idx=g_idx,
                    chunk_idx=c_idx,
                    local_idx=l_idx,
                    text=u_text,
                    role="item_header" if is_header else u_role,
                    parent_text=parent_header,
                    anchor_global_idx=anchor_ref,
                    has_constraint=bool(_CONSTRAINT_PATTERN.search(u_text)),
                    tokens=set(tokenize_zh_en(u_text)),
                )
            )
            g_idx += 1
    return candidates


class BaseCompressor(ABC):
    name: str = "base"

    @abstractmethod
    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        """Compresses retrieved chunks into a purified context string."""


class NoCompression(BaseCompressor):
    """Baseline 0: Uncompressed concatenation of retrieved chunks."""

    def __init__(self) -> None:
        self.name = "NoCompression"

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        return "\n".join(c.text for c in chunks)


class AbsoluteEntropyCompressor(BaseCompressor):
    """Baseline 1: Naive absolute Shannon entropy H(u) / PPL filtering.

    Empirically demonstrates the 'high-entropy irrelevant detail trap' discussed
    in RAG项目复盘.md (retaining surprising sentences unrelated to Query).
    """

    def __init__(self, scorer: ConditionalEntropyScorer, budget_ratio: float = 0.45):
        self.name = f"AbsEntropy(r={budget_ratio:.2f})"
        self.scorer = scorer
        self.budget_ratio = budget_ratio

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        budget_chars = max(40, int(len(raw_text) * self.budget_ratio))
        candidates = _extract_candidates(chunks)
        scored = sorted(
            candidates,
            key=lambda u: self.scorer.entropy_bits(u.text),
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


class IsolatedMICompressor(BaseCompressor):
    """Baseline 2: Isolated sentence-level Mutual Information I(Q; u) without receptive field.

    Demonstrates the 'orphan sentence / dropped parent header' failure mode when
    sentences are scored independently of their local receptive field.
    """

    def __init__(self, scorer: ConditionalEntropyScorer, budget_ratio: float = 0.45):
        self.name = f"IsolatedMI(r={budget_ratio:.2f})"
        self.scorer = scorer
        self.budget_ratio = budget_ratio

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        budget_chars = max(40, int(len(raw_text) * self.budget_ratio))
        candidates = _extract_candidates(chunks)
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


class ReceptiveFieldMICompressor(BaseCompressor):
    """Proposed Topic 2: Receptive-Field Constrained Mutual Information Compressor (RF-MIC).

    Unifies Topic 1's ReceptiveFieldMetadata with information-theoretic compression:
    1. Receptive-Field Conditioned MI:
       Scores unit u_i both individually and jointly with its receptive-field parent
       anchor I(Q; u_i U anchor(u_i)), rescuing disambiguating evidence like
       '洗涤：水温≤25℃' whose entity subject ('真丝材质') resides in its parent.
    2. Anchor-Closure Constraint:
       Selecting a high-MI unit atomically pulls its structural parent anchor into S
       to eliminate orphan-chunk ambiguity.
    3. Constraint & Negation Preservation + Submodular Redundancy Penalty:
       Boosts units carrying negation/numerical constraints within the active receptive
       field while penalizing token overlap with already-selected units.
    """

    def __init__(
        self,
        scorer: ConditionalEntropyScorer,
        budget_ratio: float = 0.45,
        rf_joint_weight: float = 0.55,
        constraint_bonus: float = 0.18,
        redundancy_penalty: float = 0.25,
        enforce_anchor_closure: bool = True,
    ):
        self.name = f"RF-MIC(r={budget_ratio:.2f},closure={enforce_anchor_closure})"
        self.scorer = scorer
        self.budget_ratio = budget_ratio
        self.rf_joint_weight = rf_joint_weight
        self.constraint_bonus = constraint_bonus
        self.redundancy_penalty = redundancy_penalty
        self.enforce_anchor_closure = enforce_anchor_closure

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        if not raw_text:
            return ""
        budget_chars = max(60, int(len(raw_text) * self.budget_ratio))
        candidates = _extract_candidates(chunks)
        if not candidates:
            return raw_text

        by_idx = {u.global_idx: u for u in candidates}

        # Precompute receptive-field conditioned MI score for each candidate unit
        base_gains: dict[int, float] = {}
        for u in candidates:
            mi_self = self.scorer.mutual_information(query, u.text)
            anchor_txt = ""
            if u.anchor_global_idx is not None and u.anchor_global_idx in by_idx:
                anchor_txt = by_idx[u.anchor_global_idx].text
            elif u.parent_text:
                anchor_txt = u.parent_text

            if anchor_txt and anchor_txt != u.text:
                mi_rf = self.scorer.mutual_information(query, f"{anchor_txt}\n{u.text}")
                score = (1.0 - self.rf_joint_weight) * mi_self + self.rf_joint_weight * mi_rf
            else:
                score = mi_self

            if u.has_constraint and mi_self > 0.02:
                score += self.constraint_bonus
            base_gains[u.global_idx] = score

        # Greedy submodular selection with atomic parent-anchor closure
        selected: set[int] = set()
        selected_tokens: set[str] = set()
        used_chars = 0

        remaining = set(by_idx.keys())
        while remaining:
            best_idx: int | None = None
            best_utility = -1e9

            for idx in remaining:
                u = by_idx[idx]
                # Determine atomic addition set: {u} + optional un-selected parent anchor
                bundle = [idx]
                if (
                    self.enforce_anchor_closure
                    and u.anchor_global_idx is not None
                    and u.anchor_global_idx not in selected
                    and u.anchor_global_idx in by_idx
                ):
                    bundle.append(u.anchor_global_idx)

                bundle_chars = sum(len(by_idx[b].text) + 1 for b in bundle)
                if selected and used_chars + bundle_chars > budget_chars:
                    continue

                # Submodular redundancy penalty (Jaccard overlap with already selected tokens)
                if selected_tokens and u.tokens:
                    overlap = len(u.tokens & selected_tokens) / max(len(u.tokens), 1)
                else:
                    overlap = 0.0

                gain = base_gains[idx]
                # Normalize slightly by length to favor high information density
                utility = (gain - self.redundancy_penalty * overlap) / max(len(u.text) ** 0.15, 1.0)
                if utility > best_utility:
                    best_utility = utility
                    best_idx = idx

            if best_idx is None:
                break

            u = by_idx[best_idx]
            bundle = [best_idx]
            if (
                self.enforce_anchor_closure
                and u.anchor_global_idx is not None
                and u.anchor_global_idx not in selected
                and u.anchor_global_idx in by_idx
            ):
                bundle.append(u.anchor_global_idx)

            for b in bundle:
                if b not in selected:
                    selected.add(b)
                    selected_tokens.update(by_idx[b].tokens)
                    used_chars += len(by_idx[b].text) + 1
                    remaining.discard(b)

        # Fallback if budget was tighter than single largest unit
        if not selected and candidates:
            top = max(candidates, key=lambda u: base_gains[u.global_idx])
            selected.add(top.global_idx)
            if self.enforce_anchor_closure and top.anchor_global_idx is not None:
                selected.add(top.anchor_global_idx)

        # Reconstruct in original document/chunk order (preserving natural discourse flow)
        ordered = [u.text for u in candidates if u.global_idx in selected]
        return "\n".join(ordered)
