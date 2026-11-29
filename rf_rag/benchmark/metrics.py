"""NLP/IR evaluation metrics for Chunking, Retrieval, and Receptive-Field Compression."""

from __future__ import annotations

import math
from typing import Sequence

from rf_rag.models import AtomicUnit, Chunk, RetrievalQuery


def _boundaries_to_mass_labels(n_units: int, boundary_starts: set[int]) -> list[int]:
    """Converts chunk start indices into segment IDs per atomic unit."""
    labels = [0] * n_units
    seg_id = 0
    for i in range(n_units):
        if i > 0 and i in boundary_starts:
            seg_id += 1
        labels[i] = seg_id
    return labels


def compute_pk_and_windowdiff(
    n_units: int,
    gold_starts: set[int],
    pred_starts: set[int],
) -> tuple[float, float]:
    """Computes standard Beeferman Pk and Pevzner-Hearst WindowDiff (lower is better)."""
    if n_units <= 2:
        return 0.0, 0.0
    gold_segs = _boundaries_to_mass_labels(n_units, gold_starts)
    pred_segs = _boundaries_to_mass_labels(n_units, pred_starts)
    n_gold_segs = max(gold_segs[-1] + 1, 1)
    k = max(1, min(n_units // 2, round(n_units / (2.0 * n_gold_segs))))

    pk_errors = 0
    wd_errors = 0
    total = n_units - k
    if total <= 0:
        return 0.0, 0.0

    for i in range(total):
        j = i + k
        gold_same = gold_segs[i] == gold_segs[j]
        pred_same = pred_segs[i] == pred_segs[j]
        if gold_same != pred_same:
            pk_errors += 1

        gold_b = gold_segs[j] - gold_segs[i]
        pred_b = pred_segs[j] - pred_segs[i]
        if gold_b != pred_b:
            wd_errors += 1

    return pk_errors / total, wd_errors / total


def compute_chunking_metrics(
    gold_units_by_doc: dict[str, list[AtomicUnit]],
    chunks_by_doc: dict[str, list[Chunk]],
) -> dict[str, float]:
    """Computes segmentation quality, Pk, WindowDiff, integrity, and cross-boundary contamination."""
    tp_strict = fp_strict = fn_strict = 0
    tp_tol1 = 0
    pk_vals: list[float] = []
    wd_vals: list[float] = []
    total_atomic_spans = 0
    preserved_atomic_spans = 0
    total_chunks = 0
    contaminated_chunks = 0

    for doc_id, gold_units in gold_units_by_doc.items():
        n_units = len(gold_units)
        chunks = chunks_by_doc.get(doc_id, [])
        gold_starts = {u.index for u in gold_units if u.is_gold_boundary and u.index > 0}
        pred_starts = {c.unit_indices[0] for c in chunks if c.unit_indices and c.unit_indices[0] > 0}

        # Strict boundary matching (excluding doc start 0)
        tp_s = len(gold_starts & pred_starts)
        tp_strict += tp_s
        fp_strict += len(pred_starts - gold_starts)
        fn_strict += len(gold_starts - pred_starts)

        # Tolerance +/- 1 unit matching
        matched_pred: set[int] = set()
        for g in sorted(gold_starts):
            for offset in (0, -1, 1):
                cand = g + offset
                if cand in pred_starts and cand not in matched_pred:
                    matched_pred.add(cand)
                    tp_tol1 += 1
                    break

        pk, wd = compute_pk_and_windowdiff(n_units, gold_starts, pred_starts)
        pk_vals.append(pk)
        wd_vals.append(wd)

        # Map each unit index to chunk index
        unit_to_chunk: dict[int, int] = {}
        for c_idx, ch in enumerate(chunks):
            total_chunks += 1
            for u_idx in ch.unit_indices:
                unit_to_chunk[u_idx] = c_idx

            # Cross-boundary contamination: a chunk merges >1 distinct item_header/h1 sections
            # (excluding consecutive rules in size_guide or a parent h1 + its immediate 1st child item)
            item_headers_in_chunk = [
                u_idx for u_idx in ch.unit_indices if gold_units[u_idx].role == "item_header"
            ]
            h1_in_chunk = [
                u_idx for u_idx in ch.unit_indices if gold_units[u_idx].role == "h1"
            ]
            if len(item_headers_in_chunk) > 1 or len(h1_in_chunk) > 1:
                contaminated_chunks += 1
            elif len(item_headers_in_chunk) == 1:
                ih_idx = item_headers_in_chunk[0]
                # Check if previous item's body leaked before ih_idx inside this chunk
                if any(
                    u_idx < ih_idx and gold_units[u_idx].role in ("body", "code_block")
                    for u_idx in ch.unit_indices
                ):
                    contaminated_chunks += 1

        # Atomic / Code-block / Continuation integrity:
        # Check if contiguous code_block runs or parent-to-continuation pairs stay in the same chunk
        for i in range(1, n_units):
            u_cur = gold_units[i]
            u_prev = gold_units[i - 1]
            if (u_cur.role == "code_block" and u_prev.role == "code_block") or (
                u_cur.is_continuation and u_prev.role in ("item_header", "body", "code_block")
            ):
                total_atomic_spans += 1
                if unit_to_chunk.get(i) == unit_to_chunk.get(i - 1) and unit_to_chunk.get(i) is not None:
                    preserved_atomic_spans += 1

    prec = tp_strict / max(tp_strict + fp_strict, 1)
    rec = tp_strict / max(tp_strict + fn_strict, 1)
    f1_strict = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    prec_t = tp_tol1 / max(len(chunks_by_doc) and (tp_strict + fp_strict), 1)
    rec_t = tp_tol1 / max(tp_strict + fn_strict, 1)
    f1_tol1 = (2 * prec_t * rec_t / (prec_t + rec_t)) if (prec_t + rec_t) > 0 else 0.0

    return {
        "Boundary_Precision": prec,
        "Boundary_Recall": rec,
        "Boundary_F1": f1_strict,
        "Boundary_F1_Tol1": f1_tol1,
        "Pk_Error": sum(pk_vals) / max(len(pk_vals), 1),
        "WindowDiff_Error": sum(wd_vals) / max(len(wd_vals), 1),
        "Span_Integrity_Rate": preserved_atomic_spans / max(total_atomic_spans, 1),
        "Contamination_Rate": contaminated_chunks / max(total_chunks, 1),
        "Total_Chunks": float(total_chunks),
    }


def compute_retrieval_metrics(
    queries: Sequence[RetrievalQuery],
    retrieved_chunks_per_query: dict[str, list[Chunk]],
    doc_unit_lookup: dict[str, AtomicUnit],
    k: int = 5,
) -> dict[str, float]:
    """Computes HitRate@K, Recall@K, MRR, NDCG@K on in-domain queries, plus OOD rejection."""
    in_domain = [q for q in queries if not q.is_ood]
    hits = 0
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []

    for q in in_domain:
        gold_set = set(q.gold_unit_ids)
        ranked = retrieved_chunks_per_query.get(q.query_id, [])[:k]

        covered_gold: set[str] = set()
        first_hit_rank: int | None = None
        dcg = 0.0
        relevances: list[float] = []

        for rank_idx, chunk in enumerate(ranked, start=1):
            chunk_unit_ids = {f"{chunk.doc_id}::u{u_idx:04d}" for u_idx in chunk.unit_indices}
            overlap = gold_set & chunk_unit_ids
            if overlap and first_hit_rank is None:
                first_hit_rank = rank_idx
            covered_gold.update(overlap)

            rel = len(overlap) / max(len(gold_set), 1)
            relevances.append(rel)
            if rel > 0:
                dcg += rel / math.log2(rank_idx + 1)

        if first_hit_rank is not None:
            hits += 1
            mrrs.append(1.0 / first_hit_rank)
        else:
            mrrs.append(0.0)

        recalls.append(len(covered_gold) / max(len(gold_set), 1))

        ideal_rels = sorted(relevances, reverse=True)
        # Ideal ranking puts full 1.0 at rank 1 if achievable
        idcg = 1.0 / math.log2(2) if ideal_rels and max(ideal_rels) > 0 else 1.0
        ndcgs.append(min(1.0, dcg / idcg) if max(relevances, default=0.0) > 0 else 0.0)

    n = max(len(in_domain), 1)
    return {
        f"HitRate@{k}": hits / n,
        f"Recall@{k}": sum(recalls) / n,
        f"MRR@{k}": sum(mrrs) / n,
        f"NDCG@{k}": sum(ndcgs) / n,
    }


def compute_compression_metrics(
    queries: Sequence[RetrievalQuery],
    raw_contexts_per_query: dict[str, str],
    compressed_contexts_per_query: dict[str, str],
    gold_unit_texts: dict[str, str],
) -> dict[str, float]:
    """Computes token/char compression ratio, evidence retention, parent anchor retention, and constraint survival."""
    in_domain = [q for q in queries if not q.is_ood]
    kept_ratios: list[float] = []
    evidence_retentions: list[float] = []
    parent_retentions: list[float] = []
    constraint_survivals: list[float] = []

    for q in in_domain:
        raw_txt = raw_contexts_per_query.get(q.query_id, "")
        comp_txt = compressed_contexts_per_query.get(q.query_id, "")
        raw_len = max(len(raw_txt), 1)
        kept_ratios.append(len(comp_txt) / raw_len)

        # Gold evidence retention (check key snippet match in compressed text)
        if q.gold_unit_ids:
            matched_ev = 0
            for uid in q.gold_unit_ids:
                u_txt = gold_unit_texts.get(uid, "").strip()
                if not u_txt:
                    continue
                # Match full unit or core 12-char substring for minor whitespace normalization
                probe = u_txt[: min(len(u_txt), 18)]
                if u_txt in comp_txt or probe in comp_txt:
                    matched_ev += 1
            evidence_retentions.append(matched_ev / len(q.gold_unit_ids))

        # Parent-anchor retention (prevents orphan chunk ambiguity)
        if q.required_parent_texts:
            matched_p = sum(1 for p in q.required_parent_texts if p in comp_txt)
            parent_retentions.append(matched_p / len(q.required_parent_texts))

        # Constraint / negation / numerical survival
        if q.required_constraints:
            matched_c = sum(1 for c in q.required_constraints if c in comp_txt)
            constraint_survivals.append(matched_c / len(q.required_constraints))

    avg_kept = sum(kept_ratios) / max(len(kept_ratios), 1)
    avg_ev = sum(evidence_retentions) / max(len(evidence_retentions), 1)
    avg_par = sum(parent_retentions) / max(len(parent_retentions), 1)
    avg_con = sum(constraint_survivals) / max(len(constraint_survivals), 1)

    return {
        "Kept_Ratio": avg_kept,
        "Compression_Reduction": 1.0 - avg_kept,
        "Evidence_Retention": avg_ev,
        "Parent_Anchor_Retention": avg_par,
        "Constraint_Survival": avg_con,
        "Info_Density_Gain": avg_ev / max(avg_kept, 1e-6),
    }
