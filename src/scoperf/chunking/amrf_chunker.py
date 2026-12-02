"""Anisotropic Multi-Scale Local Receptive Field (AMRF) Chunker with Scope Graph extraction.

Supports bilingual legal/normative documents (ARTICLE/Section/Clause/第X章/第X条/Provisos)
as well as technical manuals and SOPs without using any gold labels.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from scoperf.backends.base import Embedder
from scoperf.models import AtomicUnit, Chunk, ReceptiveFieldMetadata, ScopeEdge

from .baselines import BaseChunker, cosine_sim

# Unsupervised bilingual discourse & normative structure patterns
_MAJOR_HEADING_RE = re.compile(
    r"^(?:"
    r"##?\s+\S+"
    r"|[一二三四五六七八九十]+、\s*\S+"
    r"|第[一二三四五六七八九十百千0-9]+章\s*\S*"
    r"|ARTICLE\s+[IVXLC0-9]+[\.:]?\s*\S*"
    r"|[A-Z][A-Z0-9\s,&/\-]{3,55}$"
    r")"
)

_ITEM_HEADING_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)*\.?\s+(?:[A-Z\u4e00-\u9fff])"
    r"|Section\s+\d+(?:\.\d+)*[\.:]?\s*\S*"
    r"|Clause\s+\d+(?:\.\d+)*[\.:]?\s*\S*"
    r"|第[一二三四五六七八九十百千0-9]+条(?:之[一二三四五六七八九十])?\s*\S*"
    r")",
    re.IGNORECASE,
)

_PROVISO_EXCEPTION_RE = re.compile(
    r"^(?:"
    r"Provided,?\s+however\b"
    r"|Provided\s+that\b"
    r"|Except\s+(?:as|for|that|where|when)\b"
    r"|Unless\s+(?:otherwise|explicitly|prior)\b"
    r"|Notwithstanding\s+(?:anything|the\s+foregoing|Section)\b"
    r"|Subject\s+to\s+(?:Section|Clause|Article)\b"
    r"|但是[，,]|但书[：:]|但(?:以下|下列|出现|有下列|法律|经|在).*?(?:除外|不适用|不得|应当|须)"
    r"|除(?:非|另有约定|法律另有规定|本协议另有约定)"
    r"|例外情形[：:]"
    r")",
    re.IGNORECASE,
)

_CONTINUATION_RE = re.compile(
    r"^(?:洗涤：|养护：|-\s+|（[一二三四五六七八九十0-9]+）|\([a-z0-9]+\)\s+|示例\d*|（说明|注意|其中|此外|因此|所以|如果|否则)"
)

_CODE_SYNTAX_RE = re.compile(
    r"^(?:def\s+|class\s+|import\s+|from\s+|if\s+|elif\s+|else:|for\s+|while\s+|"
    r"try:|except|finally:|with\s+|return\b|print\(|@|\s{4,}\S|#\s*[^\u4e00-\u9fff]|"
    r"[a-zA-Z_][a-zA-Z0-9_]*\s*=|'''|\"\"\")"
)

_RULE_LINE_RE = re.compile(r"^身高[：:]\s*\d+")


def infer_unsupervised_role(text: str) -> str:
    """Infers discourse role purely from raw text patterns (zero gold-label access)."""
    s = text.strip()
    if _MAJOR_HEADING_RE.match(s):
        return "h1"
    if _ITEM_HEADING_RE.match(s):
        return "item_header"
    if _PROVISO_EXCEPTION_RE.match(s):
        return "proviso"
    if _CODE_SYNTAX_RE.match(text):
        return "code_block"
    if _RULE_LINE_RE.match(s):
        return "rule"
    return "body"


def is_proviso_text(text: str) -> bool:
    """Checks whether a sentence/unit acts as a legal proviso, exception, or negation qualifier."""
    s = text.strip()
    if _PROVISO_EXCEPTION_RE.match(s):
        return True
    # Mid-sentence strong legal proviso cues
    return bool(
        re.search(
            r"(?:\bprovided,?\s+however\b|\bexcept\s+as\s+(?:expressly\s+)?(?:set\s+forth|provided)\b|"
            r"\bunless\s+otherwise\b|\bnotwithstanding\s+anything\b|但是.*?除外|但书|以下情形除外|不适用本条)",
            s,
            re.IGNORECASE,
        )
    )


class AMRFChunker(BaseChunker):
    """Topic 1: Anisotropic Multi-Scale Receptive Field Chunker with Scope Graph output.

    Produces chunks carrying explicit ReceptiveFieldMetadata (section_path, parent_header,
    and ScopeEdges linking parent headers -> clauses and main clauses <-> provisos/exceptions).
    """

    def __init__(
        self,
        embedder: Embedder,
        fine_radius: int = 1,
        macro_radius: int = 3,
        decay: float = 0.65,
        lambda_fine: float = 0.60,
        gamma_struct: float = 0.45,
        eta_bind: float = 0.35,
        mad_k: float = 1.15,
        energy_floor: float = 0.38,
        max_chunk_chars: int = 900,
        use_late_pooling: bool = True,
        use_anisotropic_gate: bool = True,
        use_multiscale: bool = True,
    ):
        mode_tag = "LP" if use_late_pooling else "ReEmb"
        self.name = f"AMRF({mode_tag},aniso={use_anisotropic_gate},ms={use_multiscale})"
        self.embedder = embedder
        self.fine_radius = fine_radius
        self.macro_radius = macro_radius
        self.decay = decay
        self.lambda_fine = lambda_fine
        self.gamma_struct = gamma_struct
        self.eta_bind = eta_bind
        self.mad_k = mad_k
        self.energy_floor = energy_floor
        self.max_chunk_chars = max_chunk_chars
        self.use_late_pooling = use_late_pooling
        self.use_anisotropic_gate = use_anisotropic_gate
        self.use_multiscale = use_multiscale

    def _compute_directional_rf_vector(
        self,
        unit_vecs: np.ndarray,
        unit_texts: Sequence[str],
        roles: list[str],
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
                    if direction == -1 and roles[j + 1] in ("h1", "item_header"):
                        break
                    if direction == 1 and roles[j] in ("h1", "item_header"):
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
                if direction == -1 and roles[j + 1] in ("h1", "item_header"):
                    break
                if direction == 1 and roles[j] in ("h1", "item_header"):
                    break
            vec += (self.decay ** step) * unit_vecs[j]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def chunk(self, doc_id: str, unit_texts: Sequence[str]) -> list[Chunk]:
        n = len(unit_texts)
        if n == 0:
            return []

        roles = [infer_unsupervised_role(t) for t in unit_texts]
        if n == 1:
            return self._finalize_chunks(doc_id, unit_texts, roles, [[0]], [0.0])

        unit_vecs = self.embedder.embed_documents([t.strip() for t in unit_texts])
        energies = np.zeros(n - 1, dtype=np.float64)

        for i in range(n - 1):
            cur_s = unit_texts[i].strip()
            nxt_s = unit_texts[i + 1].strip()
            r_fine_l = (
                2
                if (self.use_anisotropic_gate and (roles[i] == "proviso" or _CONTINUATION_RE.match(cur_s)))
                else self.fine_radius
            )
            v_l_fine = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i, -1, r_fine_l)
            v_r_fine = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i + 1, +1, self.fine_radius)
            d_fine = 1.0 - cosine_sim(v_l_fine, v_r_fine)

            if self.use_multiscale:
                v_l_macro = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i, -1, self.macro_radius)
                v_r_macro = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i + 1, +1, self.macro_radius)
                d_macro = 1.0 - cosine_sim(v_l_macro, v_r_macro)
                sem_div = self.lambda_fine * d_fine + (1.0 - self.lambda_fine) * d_macro
            else:
                sem_div = d_fine

            onset_score = 0.0
            if self.use_anisotropic_gate:
                if roles[i + 1] == "h1":
                    onset_score = 1.0
                elif roles[i + 1] == "item_header":
                    onset_score = 0.9 if roles[i] != "h1" else 0.15

            bind_score = 0.0
            if self.use_anisotropic_gate:
                if roles[i + 1] == "proviso" or is_proviso_text(nxt_s):
                    # Strong forward-to-backward scope binding: NEVER split a proviso from its governing clause!
                    bind_score = 1.35
                elif roles[i] == "code_block" and roles[i + 1] == "code_block":
                    bind_score = 1.20
                elif roles[i] in ("item_header", "body") and roles[i + 1] == "code_block":
                    bind_score = 0.95
                elif _CONTINUATION_RE.match(nxt_s):
                    bind_score = 0.85
                elif roles[i] == "rule" and roles[i + 1] == "rule":
                    bind_score = 0.50

            energies[i] = sem_div + self.gamma_struct * onset_score - self.eta_bind * bind_score

        med = float(np.median(energies))
        mad = float(np.median(np.abs(energies - med)))
        robust_sigma = 1.4826 * mad
        tau = max(self.energy_floor, med + self.mad_k * robust_sigma)

        raw_splits: list[int] = []
        for i in range(n - 1):
            is_hard_section = self.use_anisotropic_gate and (
                (roles[i + 1] == "h1") or (roles[i + 1] == "item_header" and roles[i] != "h1")
            )
            is_protected_pair = self.use_anisotropic_gate and (
                (roles[i] == "code_block" and roles[i + 1] == "code_block")
                or roles[i + 1] == "proviso"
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
                        (roles[k] == "code_block" and roles[k - 1] == "code_block")
                        or roles[k] == "proviso"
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

        return self._finalize_chunks(doc_id, unit_texts, roles, grouped_spans, energies.tolist())

    def _finalize_chunks(
        self,
        doc_id: str,
        unit_texts: Sequence[str],
        roles: list[str],
        spans: list[list[int]],
        energies: list[float],
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        cur_h1 = ""
        cur_item = ""
        unit_to_h1: dict[int, str] = {}
        unit_to_item: dict[int, str] = {}

        for idx, text in enumerate(unit_texts):
            s = text.strip()
            if roles[idx] == "h1":
                cur_h1 = s
                cur_item = ""
            elif roles[idx] == "item_header":
                cur_item = s
            unit_to_h1[idx] = cur_h1
            unit_to_item[idx] = cur_item

        for c_idx, indices in enumerate(spans):
            first_idx = indices[0]
            h1_anchor = unit_to_h1.get(first_idx, "")
            item_anchor = unit_to_item.get(first_idx, "")
            section_path = [p for p in (h1_anchor, item_anchor) if p]
            parent_header = item_anchor or h1_anchor

            chunk_units: list[AtomicUnit] = []
            scope_edges: list[ScopeEdge] = []
            local_header_unit_idx: int | None = None
            last_operative_unit_idx: int | None = None

            for j in indices:
                role_j = roles[j]
                txt_j = unit_texts[j].strip()
                u_parent = unit_to_item[j] if (role_j not in ("h1", "item_header")) else unit_to_h1[j]
                if role_j in ("body", "proviso", "code_block") and not u_parent:
                    u_parent = unit_to_h1[j]

                if role_j in ("h1", "item_header"):
                    local_header_unit_idx = j
                    last_operative_unit_idx = j
                else:
                    if local_header_unit_idx is not None:
                        scope_edges.append(ScopeEdge(local_header_unit_idx, j, "parent_of"))
                    if role_j == "proviso" or is_proviso_text(txt_j):
                        if last_operative_unit_idx is not None and last_operative_unit_idx != j:
                            scope_edges.append(ScopeEdge(last_operative_unit_idx, j, "proviso_of"))
                    else:
                        last_operative_unit_idx = j

                chunk_units.append(
                    AtomicUnit(
                        unit_id=f"{doc_id}::u{j:04d}",
                        doc_id=doc_id,
                        index=j,
                        text=txt_j,
                        role="proviso" if (role_j == "proviso" or is_proviso_text(txt_j)) else role_j,
                        parent_text=u_parent,
                        is_continuation=bool(role_j == "proviso" or _CONTINUATION_RE.match(txt_j)),
                    )
                )

            rf_meta = ReceptiveFieldMetadata(
                doc_id=doc_id,
                section_path=section_path,
                parent_header=parent_header,
                left_radius=self.fine_radius,
                right_radius=self.macro_radius,
                unit_roles=[u.role for u in chunk_units],
                boundary_energies=[energies[j] for j in indices[:-1] if j < len(energies)],
                scope_edges=scope_edges,
            )
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{c_idx:04d}",
                    doc_id=doc_id,
                    text="\n".join(unit_texts[j] for j in indices),
                    unit_indices=indices,
                    units=chunk_units,
                    rf_meta=rf_meta,
                )
            )
        return chunks
