"""Baseline and Anisotropic Multi-Scale Local Receptive Field (AMRF) Chunkers.

All chunkers operate purely on unlabeled unit strings (zero gold-label leakage).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from rf_rag.backends import Embedder
from rf_rag.models import AtomicUnit, Chunk, ReceptiveFieldMetadata


_MAJOR_HEADING_RE = re.compile(r"^(?:##?\s+\S+|[一二三四五六七八九十]+、\s*\S+)")
_ITEM_HEADING_RE = re.compile(r"^\d+\.\s+\S+")
_CONTINUATION_RE = re.compile(r"^(?:洗涤：|养护：|-\s+|示例\d*|（说明|注意|其中|此外|因此|所以|如果|否则)")
_CODE_SYNTAX_RE = re.compile(
    r"^(?:def\s+|class\s+|import\s+|from\s+|if\s+|elif\s+|else:|for\s+|while\s+|"
    r"try:|except|finally:|with\s+|return\b|print\(|@|\s{4,}\S|#\s*[^\u4e00-\u9fff]|"
    r"[a-zA-Z_][a-zA-Z0-9_]*\s*=|'''|\"\"\")"
)
_RULE_LINE_RE = re.compile(r"^身高[：:]\s*\d+")


def _infer_unsupervised_role(text: str) -> str:
    s = text.strip()
    if _MAJOR_HEADING_RE.match(s):
        return "h1"
    if _ITEM_HEADING_RE.match(s):
        return "item_header"
    if _CODE_SYNTAX_RE.match(text):
        return "code_block"
    if _RULE_LINE_RE.match(s):
        return "rule"
    return "body"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class BaseChunker(ABC):
    """Abstract base class for text chunkers operating on unlabeled unit strings."""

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
            next_start = i - self.chunk_overlap_units
            start = max(start + 1, next_start)
        return chunks


class SymmetricSemanticChunker(BaseChunker):
    """Baseline 2: Symmetric sliding-window (buffer=1, size=3) + percentile threshold chunker.

    Faithfully implements the semantic chunking algorithm described in RAG项目复盘.md.
    """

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

        # Build symmetric sliding window texts: [i - buffer, ..., i, ..., i + buffer]
        windows: list[str] = []
        for i in range(n):
            lo = max(0, i - self.buffer_size)
            hi = min(n, i + self.buffer_size + 1)
            windows.append(" ".join(unit_texts[j].strip() for j in range(lo, hi)))

        vecs = self.embedder.embed_documents(windows)
        distances = np.array([1.0 - _cosine(vecs[i], vecs[i + 1]) for i in range(n - 1)], dtype=np.float64)
        tau = float(np.percentile(distances, self.percentile_threshold))

        breakpoints = [i for i, d in enumerate(distances) if d > tau]
        chunks: list[Chunk] = []
        start = 0
        c_idx = 0
        for bp in breakpoints + [n - 1]:
            end = bp + 1
            # Enforce max_chunk_chars safety split if needed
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

    def _make_chunk(
        self, doc_id: str, c_idx: int, indices: list[int], unit_texts: Sequence[str]
    ) -> Chunk:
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


class AMRFChunker(BaseChunker):
    """Proposed Topic 1: Anisotropic Multi-Scale Receptive Field Chunker.

    Key innovations over SymmetricSemanticChunker:
    1. Anisotropic Discourse-Gated Receptive Field:
       Left and right receptive field radii are asymmetrically gated by structural
       onset & continuation cues so headings do not absorb preceding tails and
       anaphoric/code continuations inherit preceding entity anchors.
    2. Multi-Scale Non-Overlapping Receptive Field Contrast:
       Evaluates directional cosine divergence at fine (r=1) and macro (r=3) scales
       instead of overlapping symmetric windows that smear sharp topic boundaries.
    3. Late-Pooling Vector Superposition (O(N) encoding calls):
       Encodes each atomic unit once and pools weighted vectors across the gated
       receptive field, eliminating quadratic/redundant window re-embedding overhead
       (optional reembed_windows=True mode available for ablation).
    4. Robust MAD + Prominence Boundary Selection:
       Avoids forced over-cutting on homogeneous rule lists (e.g., 尺码推荐.txt)
       while guaranteeing code-block integrity and attaching ReceptiveFieldMetadata
       for downstream Topic-2 compression.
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
        max_chunk_chars: int = 850,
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
        direction: int,  # -1 for left receptive field ending at anchor_idx, +1 for right starting at anchor_idx
        radius: int,
    ) -> np.ndarray:
        """Pools embeddings inside a gated directional receptive field [anchor, anchor +/- radius]."""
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
        weight_sum = 1.0
        for step in range(1, radius + 1):
            j = anchor_idx + direction * step
            if not (0 <= j < n):
                break
            if self.use_anisotropic_gate:
                # Hard gate: do not cross a heading boundary backward or forward
                if direction == -1 and roles[j + 1] in ("h1", "item_header"):
                    break
                if direction == 1 and roles[j] in ("h1", "item_header"):
                    break
            w = self.decay ** step
            vec += w * unit_vecs[j]
            weight_sum += w
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def chunk(self, doc_id: str, unit_texts: Sequence[str]) -> list[Chunk]:
        n = len(unit_texts)
        if n == 0:
            return []

        roles = [_infer_unsupervised_role(t) for t in unit_texts]
        if n == 1:
            return self._finalize_chunks(doc_id, unit_texts, roles, [[0]], [0.0])

        unit_vecs = self.embedder.embed_documents([t.strip() for t in unit_texts])

        energies = np.zeros(n - 1, dtype=np.float64)
        for i in range(n - 1):
            # Fine-scale non-overlapping directional contrast across boundary (i | i+1)
            r_fine_l = 2 if (self.use_anisotropic_gate and _CONTINUATION_RE.match(unit_texts[i].strip())) else self.fine_radius
            v_l_fine = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i, -1, r_fine_l)
            v_r_fine = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i + 1, +1, self.fine_radius)
            d_fine = 1.0 - _cosine(v_l_fine, v_r_fine)

            if self.use_multiscale:
                v_l_macro = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i, -1, self.macro_radius)
                v_r_macro = self._compute_directional_rf_vector(unit_vecs, unit_texts, roles, i + 1, +1, self.macro_radius)
                d_macro = 1.0 - _cosine(v_l_macro, v_r_macro)
                sem_div = self.lambda_fine * d_fine + (1.0 - self.lambda_fine) * d_macro
            else:
                sem_div = d_fine

            # Unsupervised discourse onset / binding scores
            onset_score = 0.0
            if self.use_anisotropic_gate:
                if roles[i + 1] == "h1":
                    onset_score = 1.0
                elif roles[i + 1] == "item_header":
                    # An item_header immediately following a major h1 should stay attached to h1
                    # unless previous unit was already body/code/item
                    onset_score = 0.9 if roles[i] != "h1" else 0.15

            bind_score = 0.0
            if self.use_anisotropic_gate:
                if roles[i] == "code_block" and roles[i + 1] == "code_block":
                    bind_score = 1.2  # Strong binding inside contiguous code blocks
                elif roles[i] in ("item_header", "body") and roles[i + 1] == "code_block":
                    bind_score = 0.95  # Bind code example to its explanatory intro
                elif _CONTINUATION_RE.match(unit_texts[i + 1].strip()):
                    bind_score = 0.85  # Bind "洗涤：" / "养护：" / "- ..." to parent item
                elif roles[i] == "rule" and roles[i + 1] == "rule":
                    bind_score = 0.50  # Keep homogeneous rule lines cohesive up to budget

            energies[i] = sem_div + self.gamma_struct * onset_score - self.eta_bind * bind_score

        # Robust MAD threshold (avoids forced cuts when all transitions are flat, e.g. 尺码推荐.txt)
        med = float(np.median(energies))
        mad = float(np.median(np.abs(energies - med)))
        robust_sigma = 1.4826 * mad
        tau = max(self.energy_floor, med + self.mad_k * robust_sigma)

        raw_splits: list[int] = []
        for i in range(n - 1):
            is_hard_section = (
                self.use_anisotropic_gate
                and ((roles[i + 1] == "h1") or (roles[i + 1] == "item_header" and roles[i] != "h1"))
            )
            if is_hard_section or (energies[i] > tau and not (roles[i] == "code_block" and roles[i + 1] == "code_block")):
                raw_splits.append(i)

        # Group indices into spans, enforcing max_chunk_chars without breaking code blocks when possible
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
                    is_in_code = span and roles[k] == "code_block" and roles[k - 1] == "code_block"
                    # Allow soft overflow up to 1.6x max_chunk_chars to avoid splitting a code block
                    limit = int(self.max_chunk_chars * 1.6) if is_in_code else self.max_chunk_chars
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
        # Unsupervised running header tracker so each chunk carries ReceptiveFieldMetadata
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
            for j in indices:
                u_parent = unit_to_item[j] if (roles[j] not in ("h1", "item_header")) else unit_to_h1[j]
                if roles[j] in ("body", "code_block") and not u_parent:
                    u_parent = unit_to_h1[j]
                chunk_units.append(
                    AtomicUnit(
                        unit_id=f"{doc_id}::u{j:04d}",
                        doc_id=doc_id,
                        index=j,
                        text=unit_texts[j].strip(),
                        role=roles[j],
                        parent_text=u_parent,
                        is_continuation=bool(_CONTINUATION_RE.match(unit_texts[j].strip())),
                    )
                )

            rf_meta = ReceptiveFieldMetadata(
                doc_id=doc_id,
                section_path=section_path,
                parent_header=parent_header,
                left_radius=self.fine_radius,
                right_radius=self.macro_radius,
                unit_roles=[roles[j] for j in indices],
                boundary_energies=[energies[j] for j in indices[:-1] if j < len(energies)],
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
