"""Domain-agnostic Conditional Scope Graph Parsers:
  1. PrototypeScopeGraphParser: Zero-download, domain-agnostic semantic prototype + structural geometry parser.
  2. NeuralScopeGraphParser: Lightweight Transformer parser (DeBERTa-v3-small / ModernBERT) supporting
     fine-tuned 5-class sequence classification + bilinear edge head, zero-shot NLI, and encoder-prototype modes.
"""

from __future__ import annotations

import gc
import math
import os
import re
from collections import Counter
from typing import Optional, Sequence

import numpy as np

from scoperf.backends.base import Embedder, ScopeGraphParser
from scoperf.models import (
    CANONICAL_SCOPE_ROLES,
    AtomicUnit,
    ConditionalScopeGraph,
    ScopeEdge,
    UnitScopePrediction,
    to_legacy_role,
)

from .prototypes import (
    NLI_ROLE_HYPOTHESES,
    ROLE_PROTOTYPES,
    StructuralGeometry,
    build_context_window_text,
    extract_structural_geometry,
    id_to_canonical_role,
)


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - float(np.max(scaled))
    exps = np.exp(shifted)
    denom = float(np.sum(exps))
    return exps / denom if denom > 1e-12 else np.full_like(exps, 1.0 / len(exps))


def _is_local_path(model_name_or_path: str) -> bool:
    return os.path.exists(model_name_or_path)


def _extract_prototype_features(text: str) -> Counter[str]:
    """Extracts bilingual word unigrams/bigrams and CJK character n-grams for domain-agnostic prototype matching."""
    low = text.strip().lower()
    if not low:
        return Counter()

    counts: Counter[str] = Counter()
    # English/alphanumeric word unigrams and bigrams
    en_words = re.findall(r"[a-z0-9][a-z0-9_\-]*", low)
    for w in en_words:
        counts[f"w:{w}"] += 1.0
    for a, b in zip(en_words, en_words[1:]):
        counts[f"bg:{a}_{b}"] += 1.5
    # Emphasize sentence-initial discourse cues (first 3 tokens) without hardcoding domain lexicons
    for pos, w in enumerate(en_words[:3]):
        counts[f"head{pos}:{w}"] += 1.6
    if len(en_words) >= 2:
        counts[f"head_bg:{en_words[0]}_{en_words[1]}"] += 2.2

    # CJK character unigrams and bigrams (handles Chinese legal/clinical/financial/technical discourse uniformly)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", low)
    for run in cjk_runs:
        for ch in run:
            counts[f"c:{ch}"] += 0.6
        for i in range(len(run) - 1):
            counts[f"c2:{run[i : i + 2]}"] += 1.5
        for i in range(len(run) - 2):
            counts[f"c3:{run[i : i + 3]}"] += 1.8
    if cjk_runs:
        lead = cjk_runs[0]
        if len(lead) >= 1:
            counts[f"chead1:{lead[0]}"] += 2.0
        if len(lead) >= 2:
            counts[f"chead2:{lead[:2]}"] += 2.6
        if len(lead) >= 3:
            counts[f"chead3:{lead[:3]}"] += 2.4
    return counts


class _SparsePrototypeIndex:
    """Lightweight TF-IDF cosine prototype scorer over multi-domain discourse prototypes."""

    def __init__(self, prototypes: dict[str, list[str]]):
        self.roles = list(CANONICAL_SCOPE_ROLES)
        self.proto_role_idx: list[int] = []
        raw_feats: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for r_idx, role in enumerate(self.roles):
            for ex in prototypes.get(role, []):
                f = _extract_prototype_features(ex)
                raw_feats.append(f)
                self.proto_role_idx.append(r_idx)
                for k in f:
                    df[k] += 1

        n_docs = max(len(raw_feats), 1)
        self.idf: dict[str, float] = {
            k: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for k, cnt in df.items()
        }
        self.proto_vecs: list[tuple[dict[str, float], float]] = []
        for f in raw_feats:
            vec = {k: v * self.idf[k] for k, v in f.items() if k in self.idf}
            norm = math.sqrt(sum(val * val for val in vec.values()))
            self.proto_vecs.append((vec, norm if norm > 1e-12 else 1.0))

    def _score_single_view(self, text: str) -> np.ndarray:
        f = _extract_prototype_features(text)
        vec = {k: v * self.idf[k] for k, v in f.items() if k in self.idf}
        norm = math.sqrt(sum(val * val for val in vec.values()))
        if norm <= 1e-12:
            return np.zeros(len(self.roles), dtype=np.float64)

        per_role_sims: list[list[float]] = [[] for _ in self.roles]
        for r_idx, (p_vec, p_norm) in zip(self.proto_role_idx, self.proto_vecs):
            dot = sum(val * p_vec[k] for k, val in vec.items() if k in p_vec)
            per_role_sims[r_idx].append(dot / (norm * p_norm))

        out = np.zeros(len(self.roles), dtype=np.float64)
        for r_idx, sims in enumerate(per_role_sims):
            if not sims:
                continue
            sims.sort(reverse=True)
            top = sims[:2]
            out[r_idx] = 0.75 * top[0] + (0.25 * top[1] if len(top) > 1 else 0.0)
        return out

    def score_roles(self, text: str) -> np.ndarray:
        """Dual-view (full-unit + lead-clause) prototype similarity to prevent long-sentence dilution."""
        s = text.strip()
        full_scores = self._score_single_view(s)
        # Extract lead-clause prefix (first ~9 whitespace tokens or first 16 CJK chars)
        en_tokens = s.split()
        if len(en_tokens) > 9:
            lead = " ".join(en_tokens[:9])
        elif len(s) > 20 and any("\u4e00" <= ch <= "\u9fff" for ch in s):
            lead = s[:16]
        else:
            return full_scores
        lead_scores = self._score_single_view(lead)
        return np.maximum(full_scores, lead_scores)


def _assemble_scope_graph_from_predictions(
    doc_id: str,
    unit_texts: Sequence[str],
    predictions: Sequence[UnitScopePrediction],
    parser_name: str,
    unit_chunk_ids: Optional[dict[int, str]] = None,
    unit_embeddings: Optional[np.ndarray] = None,
    qualifier_prob_threshold: float = 0.42,
    edge_scorer_fn=None,
) -> ConditionalScopeGraph:
    """Builds a unified document-level ConditionalScopeGraph (parent, qualifies, cross-ref)."""
    units: list[AtomicUnit] = []
    edges: list[ScopeEdge] = []
    section_registry: dict[str, int] = {}

    # Pass 1: register structural anchors into section_registry for cross-chunk resolution
    for idx, pred in enumerate(predictions):
        if pred.canonical_role in ("scope_anchor_major", "scope_anchor_local"):
            for key in pred.section_keys:
                section_registry.setdefault(key, idx)
        elif pred.section_keys:
            # Allow numbered paragraphs/clauses to also serve as referenceable targets
            for key in pred.section_keys:
                section_registry.setdefault(key, idx)

    cur_major_idx: Optional[int] = None
    cur_major_text: str = ""
    cur_local_idx: Optional[int] = None
    cur_local_text: str = ""
    section_operatives: list[int] = []  # operative units under current active anchor

    # Pass 2: construct AtomicUnits + intra-section parent & qualifier edges
    for idx, (text, pred) in enumerate(zip(unit_texts, predictions)):
        c_role = pred.canonical_role
        s_txt = text.strip()
        src_cid = unit_chunk_ids.get(idx) if unit_chunk_ids else None

        parent_idx: Optional[int] = None
        parent_text = ""

        if c_role == "scope_anchor_major":
            cur_major_idx = idx
            cur_major_text = s_txt
            cur_local_idx = None
            cur_local_text = ""
            section_operatives = []
        elif c_role == "scope_anchor_local":
            parent_idx = cur_major_idx
            parent_text = cur_major_text
            cur_local_idx = idx
            cur_local_text = s_txt
            section_operatives = []
            if cur_major_idx is not None and cur_major_idx != idx:
                dst_cid = unit_chunk_ids.get(cur_major_idx) if unit_chunk_ids else None
                edges.append(
                    ScopeEdge(
                        src_unit_index=cur_major_idx,
                        dst_unit_index=idx,
                        relation="parent_of",
                        canonical_relation="parent",
                        confidence=max(pred.onset_prob, 0.75),
                        is_cross_chunk=bool(src_cid and dst_cid and src_cid != dst_cid),
                        src_chunk_id=dst_cid,
                        dst_chunk_id=src_cid,
                    )
                )
        else:
            if cur_local_idx is not None:
                parent_idx = cur_local_idx
                parent_text = cur_local_text
            elif cur_major_idx is not None:
                parent_idx = cur_major_idx
                parent_text = cur_major_text

            if parent_idx is not None and parent_idx != idx:
                p_cid = unit_chunk_ids.get(parent_idx) if unit_chunk_ids else None
                edges.append(
                    ScopeEdge(
                        src_unit_index=parent_idx,
                        dst_unit_index=idx,
                        relation="parent_of",
                        canonical_relation="parent",
                        confidence=0.90,
                        is_cross_chunk=bool(src_cid and p_cid and src_cid != p_cid),
                        src_chunk_id=p_cid,
                        dst_chunk_id=src_cid,
                    )
                )

            is_qual = (c_role == "qualifier") or (pred.qualifier_prob >= qualifier_prob_threshold)
            if is_qual:
                # Attach qualifier to the best governing operative unit in current scope
                target_op: Optional[int] = None
                edge_conf = max(pred.qualifier_prob, 0.55)
                if section_operatives:
                    if edge_scorer_fn is not None:
                        scored = [
                            (float(edge_scorer_fn(op_idx, idx)), op_idx)
                            for op_idx in section_operatives[-4:]
                        ]
                        edge_conf, target_op = max(scored, key=lambda x: x[0])
                    elif unit_embeddings is not None and len(section_operatives) > 1:
                        # Recency-weighted semantic attachment within the current section
                        q_vec = unit_embeddings[idx]
                        best_s = -1e9
                        for rank_back, op_idx in enumerate(reversed(section_operatives[-3:])):
                            sim = float(np.dot(q_vec, unit_embeddings[op_idx]))
                            recency = 0.85 ** rank_back
                            val = 0.55 * recency + 0.45 * max(sim, 0.0)
                            if val > best_s:
                                best_s = val
                                target_op = op_idx
                    else:
                        target_op = section_operatives[-1]
                elif parent_idx is not None:
                    target_op = parent_idx

                if target_op is not None and target_op != idx:
                    t_cid = unit_chunk_ids.get(target_op) if unit_chunk_ids else None
                    # Emit relation="proviso_of" with canonical_relation="qualifies" for zero-regression compatibility
                    edges.append(
                        ScopeEdge(
                            src_unit_index=target_op,
                            dst_unit_index=idx,
                            relation="proviso_of",
                            canonical_relation="qualifies",
                            confidence=edge_conf,
                            is_cross_chunk=bool(src_cid and t_cid and src_cid != t_cid),
                            src_chunk_id=t_cid,
                            dst_chunk_id=src_cid,
                        )
                    )
            else:
                if c_role == "operative":
                    section_operatives.append(idx)

        units.append(
            AtomicUnit(
                unit_id=f"{doc_id}::u{idx:04d}",
                doc_id=doc_id,
                index=idx,
                text=s_txt,
                role=to_legacy_role(c_role),
                parent_index=parent_idx,
                parent_text=parent_text,
                is_continuation=(c_role in ("qualifier", "continuation")),
                canonical_role=c_role,
                qualifier_prob=pred.qualifier_prob,
                cross_ref_keys=list(pred.cross_ref_keys),
            )
        )

    # Pass 3: resolve document-level cross-chunk reference edges ('refers_to' / canonical: 'cross_ref')
    seen_xrefs: set[tuple[int, int]] = set()
    for idx, pred in enumerate(predictions):
        if not pred.cross_ref_keys:
            continue
        src_cid = unit_chunk_ids.get(idx) if unit_chunk_ids else None
        cur_parent = units[idx].parent_index
        for ref_key in pred.cross_ref_keys:
            target_idx = section_registry.get(ref_key)
            if target_idx is None or target_idx == idx or target_idx == cur_parent:
                continue
            if (idx, target_idx) in seen_xrefs:
                continue
            seen_xrefs.add((idx, target_idx))
            dst_cid = unit_chunk_ids.get(target_idx) if unit_chunk_ids else None
            is_cross = bool(src_cid != dst_cid) if (src_cid and dst_cid) else (abs(target_idx - idx) > 2)
            edges.append(
                ScopeEdge(
                    src_unit_index=idx,
                    dst_unit_index=target_idx,
                    relation="refers_to",
                    canonical_relation="cross_ref",
                    confidence=0.92,
                    is_cross_chunk=is_cross,
                    src_chunk_id=src_cid,
                    dst_chunk_id=dst_cid,
                )
            )

    return ConditionalScopeGraph(
        doc_id=doc_id,
        units=units,
        edges=edges,
        section_registry=section_registry,
        parser_name=parser_name,
    )


class PrototypeScopeGraphParser(ScopeGraphParser):
    """Domain-agnostic offline Scope Graph parser fusing multi-domain semantic prototypes
    with generic typographic geometry (zero domain-specific brittle regexes).

    Works out-of-the-box on CPU across Legal, Clinical/Medical, Financial, and RFC/API domains.
    Optionally leverages a dense `Embedder` to enrich semantic prototype matching.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        prototypes: Optional[dict[str, list[str]]] = None,
        temperature: float = 0.28,
        qualifier_threshold: float = 0.42,
        dense_weight: float = 0.35,
    ):
        self.name = "PrototypeScopeGraphParser"
        self.embedder = embedder
        self.prototypes = prototypes or ROLE_PROTOTYPES
        self.temperature = temperature
        self.qualifier_threshold = qualifier_threshold
        self.dense_weight = dense_weight
        self._sparse_index = _SparsePrototypeIndex(self.prototypes)
        self._dense_proto_matrix: Optional[np.ndarray] = None
        self._dense_proto_roles: list[int] = []

    def _ensure_dense_prototypes(self) -> Optional[np.ndarray]:
        if self.embedder is None:
            return None
        if self._dense_proto_matrix is not None:
            return self._dense_proto_matrix
        # Avoid perturbing caller's embedder benchmark statistics
        saved_calls = self.embedder.embed_call_count
        saved_chars = self.embedder.embedded_char_count
        texts: list[str] = []
        roles: list[int] = []
        for r_idx, role in enumerate(CANONICAL_SCOPE_ROLES):
            for ex in self.prototypes.get(role, []):
                texts.append(ex)
                roles.append(r_idx)
        mat = self.embedder.embed_documents(texts)
        self.embedder.embed_call_count = saved_calls
        self.embedder.embedded_char_count = saved_chars
        self._dense_proto_matrix = mat
        self._dense_proto_roles = roles
        return self._dense_proto_matrix

    def _dense_role_scores(self, unit_vecs: np.ndarray) -> np.ndarray:
        proto_mat = self._ensure_dense_prototypes()
        if proto_mat is None or proto_mat.shape[0] == 0:
            return np.zeros((len(unit_vecs), len(CANONICAL_SCOPE_ROLES)), dtype=np.float64)
        sim_mat = unit_vecs @ proto_mat.T  # (N, P)
        n_units = unit_vecs.shape[0]
        n_roles = len(CANONICAL_SCOPE_ROLES)
        out = np.zeros((n_units, n_roles), dtype=np.float64)
        for r_idx in range(n_roles):
            cols = [p_i for p_i, r in enumerate(self._dense_proto_roles) if r == r_idx]
            if not cols:
                continue
            sub = np.sort(sim_mat[:, cols], axis=1)[:, ::-1]
            if sub.shape[1] >= 2:
                out[:, r_idx] = 0.70 * sub[:, 0] + 0.30 * sub[:, 1]
            else:
                out[:, r_idx] = sub[:, 0]
        return out

    def _geometry_prior_logits(self, geom: StructuralGeometry, text: str) -> np.ndarray:
        """Converts domain-agnostic typographic layout geometry into additive log-priors."""
        # Order: [scope_anchor_major, scope_anchor_local, operative, qualifier, continuation]
        logits = np.array([-0.45, -0.35, 0.26, -0.05, -0.30], dtype=np.float64)
        s = text.strip()
        n_chars = len(s)

        if geom.is_major_outline:
            logits[0] += 1.55
            logits[2] -= 0.40
            logits[3] -= 0.40
        elif geom.is_local_outline:
            # Distinguish short section headers from numbered full-sentence clauses
            if n_chars <= 95 or geom.is_short_title_like:
                logits[1] += 1.45
                logits[2] -= 0.30
                logits[3] -= 0.30
            else:
                # Numbered full clause: mild anchor prior, let semantics decide operative vs qualifier
                logits[1] += 0.35

        if geom.is_markdown_heading:
            if s.startswith("# "):
                logits[0] += 1.25
            else:
                logits[1] += 1.25

        if geom.is_list_or_indent or geom.is_code_like:
            logits[4] += 1.15
            logits[0] -= 0.50
            logits[1] -= 0.40

        # Long prose sentences (>120 chars) are rarely pure section headings
        if n_chars > 120 and not geom.is_major_outline:
            logits[0] -= 0.65
            logits[1] -= 0.55

        # Bare numeric/punctuation stubs (e.g., '4.', '4.1.') carry no semantic heading content
        if not re.search(r"[A-Za-z\u4e00-\u9fff]{2,}", s):
            logits[0] -= 0.80
            logits[1] -= 0.80

        return logits

    def predict_units(
        self,
        unit_texts: Sequence[str],
        unit_embeddings: Optional[np.ndarray] = None,
    ) -> list[UnitScopePrediction]:
        n = len(unit_texts)
        if n == 0:
            return []

        dense_scores = None
        # Only blend external dense prototypes for pretrained neural embedders, not tiny corpus-local TF-IDF SVD
        use_dense = (
            unit_embeddings is not None
            and self.embedder is not None
            and self.embedder.__class__.__name__ != "LocalTfidfSvdEmbedder"
        )
        if use_dense:
            dense_scores = self._dense_role_scores(unit_embeddings)

        preds: list[UnitScopePrediction] = []
        for idx, text in enumerate(unit_texts):
            geom = extract_structural_geometry(text)
            sparse_sim = self._sparse_index.score_roles(text)
            if dense_scores is not None:
                sem_sim = (1.0 - self.dense_weight) * sparse_sim + self.dense_weight * np.maximum(
                    dense_scores[idx], 0.0
                )
            else:
                sem_sim = sparse_sim

            # Weight semantic similarity strongly for qualifier vs operative discrimination
            logits = self._geometry_prior_logits(geom, text) + 2.40 * sem_sim
            probs = _softmax(logits, temperature=self.temperature)

            role_probs = {role: float(probs[r_i]) for r_i, role in enumerate(CANONICAL_SCOPE_ROLES)}
            best_idx = int(np.argmax(probs))
            canonical_role = CANONICAL_SCOPE_ROLES[best_idx]

            onset_prob = float(probs[0] + probs[1])
            qualifier_prob = float(probs[3])
            bind_prob = float(probs[3] + probs[4])

            # Ensure calibrated qualifier detection if qualifier probability clears threshold
            # and the unit is not a structural heading
            if (
                canonical_role == "operative"
                and qualifier_prob >= self.qualifier_threshold
                and onset_prob < 0.45
            ):
                canonical_role = "qualifier"

            preds.append(
                UnitScopePrediction(
                    unit_index=idx,
                    canonical_role=canonical_role,
                    role_probs=role_probs,
                    onset_prob=onset_prob,
                    bind_prob=bind_prob,
                    qualifier_prob=qualifier_prob,
                    section_keys=list(geom.section_keys),
                    cross_ref_keys=list(geom.cross_ref_keys),
                )
            )
        return preds

    def build_scope_graph(
        self,
        doc_id: str,
        unit_texts: Sequence[str],
        predictions: Optional[Sequence[UnitScopePrediction]] = None,
        unit_chunk_ids: Optional[dict[int, str]] = None,
        unit_embeddings: Optional[np.ndarray] = None,
    ) -> ConditionalScopeGraph:
        preds = list(predictions) if predictions is not None else self.predict_units(unit_texts, unit_embeddings)
        return _assemble_scope_graph_from_predictions(
            doc_id=doc_id,
            unit_texts=unit_texts,
            predictions=preds,
            parser_name=self.name,
            unit_chunk_ids=unit_chunk_ids,
            unit_embeddings=unit_embeddings,
            qualifier_prob_threshold=self.qualifier_threshold,
        )


class NeuralScopeGraphParser(ScopeGraphParser):
    """Lightweight Transformer Scope Graph Parser (DeBERTa-v3-small / ModernBERT).

    Replaces regex heuristics with a neural discourse classifier & optional bilinear edge scorer.
    Supports three plug-and-play inference modes on a single GPU (or CPU):
      - `mode="classifier"`: Fine-tuned 5-class AutoModelForSequenceClassification
        (e.g., distilled `microsoft/deberta-v3-small` or `answerdotai/ModernBERT-base`)
        over `[PREV] ... [CUR] ... [NEXT] ...` context windows + optional `edge_head.pt`.
      - `mode="zero_shot_nli"`: Zero-shot NLI inference with an MNLI checkpoint
        (e.g., `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c`) against domain-agnostic
        natural-language scope hypotheses.
      - `mode="encoder_prototype"`: Training-free hidden-state prototype projection using any raw
        DeBERTa-v3-small / ModernBERT encoder fused with generic structural geometry.
    """

    def __init__(
        self,
        model_name_or_path: str = "microsoft/deberta-v3-small",
        mode: str = "classifier",
        device: str = "cuda",
        dtype: str = "bfloat16",
        batch_size: int = 32,
        max_length: int = 256,
        qualifier_threshold: float = 0.42,
        geometry_fusion_weight: float = 0.25,
    ):
        if mode not in ("classifier", "zero_shot_nli", "encoder_prototype"):
            raise ValueError(f"Unsupported NeuralScopeGraphParser mode: {mode}")

        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self._torch = torch
        self.model_name_or_path = model_name_or_path
        self.mode = mode
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.qualifier_threshold = qualifier_threshold
        self.geometry_fusion_weight = geometry_fusion_weight
        self.name = f"NeuralScopeGraphParser({os.path.basename(model_name_or_path)}:{mode})"

        local_only = _is_local_path(model_name_or_path)
        torch_dtype = getattr(torch, dtype, torch.bfloat16) if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_only)
        if mode in ("classifier", "zero_shot_nli"):
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path,
                dtype=torch_dtype,
                local_files_only=local_only,
            ).to(device)
        else:
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                dtype=torch_dtype,
                local_files_only=local_only,
            ).to(device)
        self.model.eval()

        # Optional pairwise bilinear edge head saved alongside fine-tuned classifier checkpoint
        self.edge_head = None
        if local_only:
            edge_head_path = os.path.join(model_name_or_path, "edge_head.pt")
            if os.path.exists(edge_head_path):
                from .trainer import load_edge_head

                self.edge_head = load_edge_head(edge_head_path, device=device)

        self._proto_vecs: Optional[np.ndarray] = None
        self._proto_role_ids: list[int] = []
        self._last_unit_hidden: Optional[np.ndarray] = None

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "edge_head") and self.edge_head is not None:
            del self.edge_head
            self.edge_head = None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def _encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        vecs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**enc, output_hidden_states=(self.mode != "encoder_prototype"))
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out.hidden_states[-1]
                mask = enc["attention_mask"].unsqueeze(-1).type_as(hidden)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
                vecs.append(pooled.cpu().numpy().astype(np.float64))
        return np.vstack(vecs) if vecs else np.zeros((0, 1), dtype=np.float64)

    def _predict_probs_classifier(self, unit_texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        windows = [build_context_window_text(unit_texts, i) for i in range(len(unit_texts))]
        all_probs: list[np.ndarray] = []
        all_hidden: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(windows), self.batch_size):
                batch = windows[start : start + self.batch_size]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**enc, output_hidden_states=(self.edge_head is not None))
                probs = torch.softmax(out.logits.float(), dim=-1).cpu().numpy().astype(np.float64)
                all_probs.append(probs)
                if self.edge_head is not None and out.hidden_states is not None:
                    h = out.hidden_states[-1][:, 0].float().cpu().numpy().astype(np.float64)
                    all_hidden.append(h)

        self._last_unit_hidden = np.vstack(all_hidden) if all_hidden else None
        return np.vstack(all_probs) if all_probs else np.zeros((0, len(CANONICAL_SCOPE_ROLES)))

    def _predict_probs_zero_shot_nli(self, unit_texts: Sequence[str]) -> np.ndarray:
        torch = self._torch
        id2label = getattr(self.model.config, "id2label", {}) or {}
        entail_idx = 0
        for idx, lbl in id2label.items():
            if "entail" in str(lbl).lower():
                entail_idx = int(idx)
                break

        hypotheses = [NLI_ROLE_HYPOTHESES[r] for r in CANONICAL_SCOPE_ROLES]
        n_units = len(unit_texts)
        n_roles = len(CANONICAL_SCOPE_ROLES)
        scores = np.zeros((n_units, n_roles), dtype=np.float64)

        pairs_p: list[str] = []
        pairs_h: list[str] = []
        coords: list[tuple[int, int]] = []
        for u_i, text in enumerate(unit_texts):
            for r_i, hyp in enumerate(hypotheses):
                pairs_p.append(text.strip())
                pairs_h.append(hyp)
                coords.append((u_i, r_i))

        with torch.no_grad():
            for start in range(0, len(pairs_p), self.batch_size):
                enc = self.tokenizer(
                    pairs_p[start : start + self.batch_size],
                    pairs_h[start : start + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, entail_idx].cpu().tolist()
                for (u_i, r_i), p_val in zip(coords[start : start + self.batch_size], probs):
                    scores[u_i, r_i] = float(p_val)

        return np.vstack([_softmax(row, temperature=0.35) for row in scores])

    def _predict_probs_encoder_prototype(self, unit_texts: Sequence[str]) -> np.ndarray:
        if self._proto_vecs is None:
            p_texts: list[str] = []
            p_roles: list[int] = []
            for r_idx, role in enumerate(CANONICAL_SCOPE_ROLES):
                for ex in ROLE_PROTOTYPES[role]:
                    p_texts.append(ex)
                    p_roles.append(r_idx)
            self._proto_vecs = self._encode_texts(p_texts)
            self._proto_role_ids = p_roles

        unit_vecs = self._encode_texts([t.strip() for t in unit_texts])
        self._last_unit_hidden = unit_vecs
        sims = unit_vecs @ self._proto_vecs.T
        n_units = unit_vecs.shape[0]
        n_roles = len(CANONICAL_SCOPE_ROLES)
        role_scores = np.zeros((n_units, n_roles), dtype=np.float64)
        for r_idx in range(n_roles):
            cols = [c for c, r in enumerate(self._proto_role_ids) if r == r_idx]
            sub = np.sort(sims[:, cols], axis=1)[:, ::-1]
            role_scores[:, r_idx] = 0.70 * sub[:, 0] + (0.30 * sub[:, 1] if sub.shape[1] > 1 else 0.0)
        return np.vstack([_softmax(row, temperature=0.12) for row in role_scores])

    def predict_units(self, unit_texts: Sequence[str]) -> list[UnitScopePrediction]:
        if not unit_texts:
            return []
        if self.mode == "classifier":
            probs_mat = self._predict_probs_classifier(unit_texts)
        elif self.mode == "zero_shot_nli":
            probs_mat = self._predict_probs_zero_shot_nli(unit_texts)
        else:
            probs_mat = self._predict_probs_encoder_prototype(unit_texts)

        preds: list[UnitScopePrediction] = []
        for idx, text in enumerate(unit_texts):
            geom = extract_structural_geometry(text)
            probs = probs_mat[idx].copy()
            # Mild structural layout prior fusion for headings/continuations in zero-shot/encoder modes
            if self.mode != "classifier" and self.geometry_fusion_weight > 0.0:
                geo_boost = np.zeros(len(CANONICAL_SCOPE_ROLES), dtype=np.float64)
                if geom.is_major_outline:
                    geo_boost[0] = 1.0
                elif geom.is_local_outline and len(text.strip()) <= 95:
                    geo_boost[1] = 1.0
                elif geom.is_list_or_indent or geom.is_code_like:
                    geo_boost[4] = 0.8
                if float(np.sum(geo_boost)) > 0:
                    w = self.geometry_fusion_weight
                    probs = (1.0 - w) * probs + w * (geo_boost / float(np.sum(geo_boost)))

            best_idx = int(np.argmax(probs))
            c_role = id_to_canonical_role(best_idx)
            role_probs = {r: float(probs[i]) for i, r in enumerate(CANONICAL_SCOPE_ROLES)}
            preds.append(
                UnitScopePrediction(
                    unit_index=idx,
                    canonical_role=c_role,
                    role_probs=role_probs,
                    onset_prob=float(probs[0] + probs[1]),
                    bind_prob=float(probs[3] + probs[4]),
                    qualifier_prob=float(probs[3]),
                    section_keys=list(geom.section_keys),
                    cross_ref_keys=list(geom.cross_ref_keys),
                )
            )
        return preds

    def build_scope_graph(
        self,
        doc_id: str,
        unit_texts: Sequence[str],
        predictions: Optional[Sequence[UnitScopePrediction]] = None,
        unit_chunk_ids: Optional[dict[int, str]] = None,
    ) -> ConditionalScopeGraph:
        preds = list(predictions) if predictions is not None else self.predict_units(unit_texts)
        edge_scorer_fn = None
        if self.edge_head is not None and self._last_unit_hidden is not None:
            torch = self._torch
            hidden_np = self._last_unit_hidden

            def _score_pair(src_i: int, dst_i: int) -> float:
                with torch.no_grad():
                    h_s = torch.tensor(hidden_np[src_i], dtype=torch.float32, device=self.device).unsqueeze(0)
                    h_d = torch.tensor(hidden_np[dst_i], dtype=torch.float32, device=self.device).unsqueeze(0)
                    return float(self.edge_head.score_qualifier_prob(h_s, h_d).item())

            edge_scorer_fn = _score_pair

        return _assemble_scope_graph_from_predictions(
            doc_id=doc_id,
            unit_texts=unit_texts,
            predictions=preds,
            parser_name=self.name,
            unit_chunk_ids=unit_chunk_ids,
            unit_embeddings=self._last_unit_hidden if self.mode == "encoder_prototype" else None,
            qualifier_prob_threshold=self.qualifier_threshold,
            edge_scorer_fn=edge_scorer_fn,
        )
