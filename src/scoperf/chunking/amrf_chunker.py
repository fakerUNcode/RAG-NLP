"""Anisotropic Multi-Scale Local Receptive Field (AMRF) Chunker with Conditional Scope Graph extraction.

Domain-agnostic chunker supporting Legal, Clinical/Medical, Financial, and RFC/API normative documents.
All brittle domain-specific regex heuristics have been replaced by a pluggable `ScopeGraphParser`
(defaulting to `PrototypeScopeGraphParser`, or a lightweight neural `NeuralScopeGraphParser` backed
by DeBERTa-v3-small / ModernBERT) that produces continuous role probabilities and a document-level
`ConditionalScopeGraph` with both intra-chunk (`parent_of`, `qualifies`/`proviso_of`) and
cross-chunk (`refers_to`) scope edges.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from scoperf.backends.base import Embedder, ScopeGraphParser
from scoperf.models import (
    AtomicUnit,
    Chunk,
    ConditionalScopeGraph,
    ReceptiveFieldMetadata,
    UnitScopePrediction,
    to_legacy_role,
)
from scoperf.scope_graph.parser import PrototypeScopeGraphParser

from .baselines import BaseChunker, cosine_sim

_DEFAULT_SHARED_PARSER = PrototypeScopeGraphParser()


def infer_unsupervised_role(text: str) -> str:
    """Infers legacy discourse role via the domain-agnostic ScopeGraphParser (backward-compatible API)."""
    preds = _DEFAULT_SHARED_PARSER.predict_units([text])
    if not preds:
        return "body"
    return preds[0].legacy_role


def is_proviso_text(text: str) -> bool:
    """Checks whether a unit acts as a defeasible qualifier/proviso/exception/contraindication."""
    preds = _DEFAULT_SHARED_PARSER.predict_units([text])
    if not preds:
        return False
    p = preds[0]
    return (p.canonical_role == "qualifier") or (p.qualifier_prob >= 0.42 and p.onset_prob < 0.45)


class AMRFChunker(BaseChunker):
    """Topic 1: Anisotropic Multi-Scale Receptive Field Chunker with Conditional Scope Graph output.

    Produces chunks carrying explicit `ReceptiveFieldMetadata` (section_path, parent_header,
    intra-chunk `scope_edges`, and cross-chunk `cross_chunk_edges`) driven by any pluggable
    `ScopeGraphParser` (prototype-based or neural DeBERTa-v3-small / ModernBERT).
    """

    def __init__(
        self,
        embedder: Embedder,
        scope_parser: Optional[ScopeGraphParser] = None,
        fine_radius: int = 1,
        macro_radius: int = 3,
        decay: float = 0.65,
        lambda_fine: float = 0.60,
        gamma_struct: float = 0.45,
        eta_bind: float = 0.42,
        mad_k: float = 1.15,
        energy_floor: float = 0.38,
        max_chunk_chars: int = 900,
        anchor_gate_threshold: float = 0.55,
        qualifier_protect_threshold: float = 0.45,
        use_late_pooling: bool = True,
        use_anisotropic_gate: bool = True,
        use_multiscale: bool = True,
    ):
        mode_tag = "LP" if use_late_pooling else "ReEmb"
        self.name = f"AMRF({mode_tag},aniso={use_anisotropic_gate},ms={use_multiscale})"
        self.embedder = embedder
        self.scope_parser: ScopeGraphParser = (
            scope_parser if scope_parser is not None else PrototypeScopeGraphParser(embedder=embedder)
        )
        self.fine_radius = fine_radius
        self.macro_radius = macro_radius
        self.decay = decay
        self.lambda_fine = lambda_fine
        self.gamma_struct = gamma_struct
        self.eta_bind = eta_bind
        self.mad_k = mad_k
        self.energy_floor = energy_floor
        self.max_chunk_chars = max_chunk_chars
        self.anchor_gate_threshold = anchor_gate_threshold
        self.qualifier_protect_threshold = qualifier_protect_threshold
        self.use_late_pooling = use_late_pooling
        self.use_anisotropic_gate = use_anisotropic_gate
        self.use_multiscale = use_multiscale
        self.last_scope_graph: Optional[ConditionalScopeGraph] = None

    def _is_anchor(self, pred: UnitScopePrediction) -> bool:
        return (
            pred.canonical_role in ("scope_anchor_major", "scope_anchor_local")
            or pred.onset_prob >= self.anchor_gate_threshold
        )

    def _is_qualifier(self, pred: UnitScopePrediction) -> bool:
        return (
            pred.canonical_role == "qualifier"
            or (pred.qualifier_prob >= self.qualifier_protect_threshold and not self._is_anchor(pred))
        )

    def _compute_directional_rf_vector(
        self,
        unit_vecs: np.ndarray,
        unit_texts: Sequence[str],
        preds: Sequence[UnitScopePrediction],
        anchor_idx: int,
        direction: int,
        radius: int,
    ) -> np.ndarray:
        n = len(unit_texts)
        if not self.use_late_pooling:
            indices: list[int] = [anchor_idx]
            for step in range(1, radius + 1):
                j = anchor_idx + direction * step
                if not (0 <= j < n):
                    break
                if self.use_anisotropic_gate:
                    if direction == -1 and self._is_anchor(preds[j + 1]):
                        break
                    if direction == 1 and self._is_anchor(preds[j]):
                        break
                indices.append(j)
            indices.sort()
            joined = " ".join(unit_texts[j].strip() for j in indices)
            return self.embedder.embed_documents([joined])[0]

        vec = unit_vecs[anchor_idx].copy()
        for step in range(1, radius + 1):
            j = anchor_idx + direction * step
            if not (0 <= j < n):
                break
            if self.use_anisotropic_gate:
                if direction == -1 and self._is_anchor(preds[j + 1]):
                    break
                if direction == 1 and self._is_anchor(preds[j]):
                    break
            vec += (self.decay ** step) * unit_vecs[j]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def chunk_with_graph(
        self,
        doc_id: str,
        unit_texts: Sequence[str],
    ) -> tuple[list[Chunk], ConditionalScopeGraph]:
        """Chunks a document and returns both the chunks and its document-level ConditionalScopeGraph."""
        n = len(unit_texts)
        if n == 0:
            empty_graph = ConditionalScopeGraph(doc_id=doc_id, parser_name=self.scope_parser.name)
            self.last_scope_graph = empty_graph
            return [], empty_graph

        unit_vecs = self.embedder.embed_documents([t.strip() for t in unit_texts])
        if isinstance(self.scope_parser, PrototypeScopeGraphParser):
            preds = self.scope_parser.predict_units(unit_texts, unit_embeddings=unit_vecs)
        else:
            preds = self.scope_parser.predict_units(unit_texts)

        if n == 1:
            chunks, graph = self._finalize_chunks_and_graph(
                doc_id, unit_texts, preds, unit_vecs, [[0]], [0.0]
            )
            self.last_scope_graph = graph
            return chunks, graph

        energies = np.zeros(n - 1, dtype=np.float64)
        for i in range(n - 1):
            p_cur = preds[i]
            p_nxt = preds[i + 1]

            r_fine_l = (
                2
                if (
                    self.use_anisotropic_gate
                    and (self._is_qualifier(p_cur) or p_cur.canonical_role == "continuation")
                )
                else self.fine_radius
            )
            v_l_fine = self._compute_directional_rf_vector(unit_vecs, unit_texts, preds, i, -1, r_fine_l)
            v_r_fine = self._compute_directional_rf_vector(unit_vecs, unit_texts, preds, i + 1, +1, self.fine_radius)
            d_fine = 1.0 - cosine_sim(v_l_fine, v_r_fine)

            if self.use_multiscale:
                v_l_macro = self._compute_directional_rf_vector(
                    unit_vecs, unit_texts, preds, i, -1, self.macro_radius
                )
                v_r_macro = self._compute_directional_rf_vector(
                    unit_vecs, unit_texts, preds, i + 1, +1, self.macro_radius
                )
                d_macro = 1.0 - cosine_sim(v_l_macro, v_r_macro)
                sem_div = self.lambda_fine * d_fine + (1.0 - self.lambda_fine) * d_macro
            else:
                sem_div = d_fine

            onset_score = 0.0
            bind_score = 0.0
            if self.use_anisotropic_gate:
                # Continuous probabilistic onset score: keep a major heading attached to its first local heading
                if p_cur.canonical_role == "scope_anchor_major" and p_nxt.canonical_role == "scope_anchor_local":
                    onset_score = 0.15 * p_nxt.onset_prob
                else:
                    onset_score = p_nxt.onset_prob

                # Continuous probabilistic backward-binding score for qualifiers & continuations
                bind_score = p_nxt.bind_prob + 0.35 * p_nxt.qualifier_prob
                if p_cur.canonical_role == "continuation" and p_nxt.canonical_role == "continuation":
                    bind_score = max(bind_score, 1.0)

            energies[i] = sem_div + self.gamma_struct * onset_score - self.eta_bind * bind_score

        med = float(np.median(energies))
        mad = float(np.median(np.abs(energies - med)))
        robust_sigma = 1.4826 * mad
        tau = max(self.energy_floor, med + self.mad_k * robust_sigma)

        raw_splits: list[int] = []
        for i in range(n - 1):
            p_cur = preds[i]
            p_nxt = preds[i + 1]
            is_hard_section = self.use_anisotropic_gate and (
                (p_nxt.canonical_role == "scope_anchor_major")
                or (
                    p_nxt.canonical_role == "scope_anchor_local"
                    and p_cur.canonical_role != "scope_anchor_major"
                )
            )
            is_protected_pair = self.use_anisotropic_gate and (
                self._is_qualifier(p_nxt)
                or (p_cur.canonical_role == "continuation" and p_nxt.canonical_role == "continuation")
            )
            if is_hard_section or (energies[i] > tau and not is_protected_pair):
                raw_splits.append(i)

        grouped_spans: list[list[int]] = []
        start = 0
        for bp in raw_splits + [n - 1]:
            end = bp + 1
            sub_start = start
            while sub_start < end:
                cur_len = 0
                span: list[int] = []
                k = sub_start
                while k < end:
                    add_len = len(unit_texts[k]) + (1 if span else 0)
                    is_protected_cont = span and (
                        self._is_qualifier(preds[k])
                        or (
                            preds[k].canonical_role == "continuation"
                            and preds[k - 1].canonical_role == "continuation"
                        )
                    )
                    limit = int(self.max_chunk_chars * 1.6) if is_protected_cont else self.max_chunk_chars
                    if span and cur_len + add_len > limit:
                        break
                    span.append(k)
                    cur_len += add_len
                    k += 1
                grouped_spans.append(span)
                sub_start = k
            start = end

        chunks, graph = self._finalize_chunks_and_graph(
            doc_id, unit_texts, preds, unit_vecs, grouped_spans, energies.tolist()
        )
        self.last_scope_graph = graph
        return chunks, graph

    def chunk(self, doc_id: str, unit_texts: Sequence[str]) -> list[Chunk]:
        chunks, _ = self.chunk_with_graph(doc_id, unit_texts)
        return chunks

    def _finalize_chunks_and_graph(
        self,
        doc_id: str,
        unit_texts: Sequence[str],
        preds: Sequence[UnitScopePrediction],
        unit_vecs: np.ndarray,
        spans: list[list[int]],
        energies: list[float],
    ) -> tuple[list[Chunk], ConditionalScopeGraph]:
        unit_chunk_ids: dict[int, str] = {}
        for c_idx, indices in enumerate(spans):
            cid = f"{doc_id}::c{c_idx:04d}"
            for j in indices:
                unit_chunk_ids[j] = cid

        if isinstance(self.scope_parser, PrototypeScopeGraphParser):
            graph = self.scope_parser.build_scope_graph(
                doc_id=doc_id,
                unit_texts=unit_texts,
                predictions=preds,
                unit_chunk_ids=unit_chunk_ids,
                unit_embeddings=unit_vecs,
            )
        else:
            graph = self.scope_parser.build_scope_graph(
                doc_id=doc_id,
                unit_texts=unit_texts,
                predictions=preds,
                unit_chunk_ids=unit_chunk_ids,
            )

        # Build running section path lookup for each unit
        cur_major = ""
        cur_local = ""
        unit_to_major: dict[int, str] = {}
        unit_to_local: dict[int, str] = {}
        for idx, (txt, pred) in enumerate(zip(unit_texts, preds)):
            s = txt.strip()
            if pred.canonical_role == "scope_anchor_major":
                cur_major = s
                cur_local = ""
            elif pred.canonical_role == "scope_anchor_local":
                cur_local = s
            unit_to_major[idx] = cur_major
            unit_to_local[idx] = cur_local

        unit_map: dict[int, AtomicUnit] = {u.index: u for u in graph.units}
        chunks: list[Chunk] = []

        for c_idx, indices in enumerate(spans):
            cid = f"{doc_id}::c{c_idx:04d}"
            idx_set = set(indices)
            first_idx = indices[0]
            major_anchor = unit_to_major.get(first_idx, "")
            local_anchor = unit_to_local.get(first_idx, "")
            section_path = [p for p in (major_anchor, local_anchor) if p]
            parent_header = local_anchor or major_anchor

            chunk_units = [unit_map[j] for j in indices if j in unit_map]
            intra_edges = graph.intra_chunk_edges(idx_set)
            cross_edges = graph.cross_chunk_edges_for(idx_set)
            chunk_section_keys = list(
                dict.fromkeys(k for j in indices for k in preds[j].section_keys)
            )

            rf_meta = ReceptiveFieldMetadata(
                doc_id=doc_id,
                section_path=section_path,
                parent_header=parent_header,
                left_radius=self.fine_radius,
                right_radius=self.macro_radius,
                unit_roles=[to_legacy_role(u.canonical_role) for u in chunk_units],
                canonical_roles=[u.canonical_role for u in chunk_units],
                boundary_energies=[energies[j] for j in indices[:-1] if j < len(energies)],
                scope_edges=intra_edges,
                cross_chunk_edges=cross_edges,
                section_keys=chunk_section_keys,
                scope_graph_backend=self.scope_parser.name,
            )
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    text="\n".join(unit_texts[j] for j in indices),
                    unit_indices=indices,
                    units=chunk_units,
                    rf_meta=rf_meta,
                )
            )

        return chunks, graph
