"""Reproducible experiment suite for the Unified Local Receptive Field (ULRF) framework.

Runs:
1. Topic 1 Chunking & Ablation Benchmark (Boundary F1, Pk, WindowDiff, Integrity, Contamination, API Calls)
2. End-to-End Retrieval Benchmark (Dense vs Hybrid RRF across chunkers)
3. Topic 2 Receptive-Field Mutual Information Compression & Ablation Benchmark
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure workspace root is importable when invoked as a script
_THIS_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _THIS_DIR.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from rf_rag.backends import InterpolatedNgramEntropyScorer, LocalTfidfSvdEmbedder
from rf_rag.benchmark import (
    build_benchmark_queries,
    compute_chunking_metrics,
    compute_compression_metrics,
    compute_retrieval_metrics,
    load_rag_benchmark_corpus,
)
from rf_rag.chunking import AMRFChunker, FixedCharChunker, SymmetricSemanticChunker
from rf_rag.compression import (
    AbsoluteEntropyCompressor,
    IsolatedMICompressor,
    NoCompression,
    ReceptiveFieldMICompressor,
)
from rf_rag.retrieval import HybridRRFRetriever


def _format_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def run_all() -> dict:
    repo_root = _WORKSPACE_ROOT / "rag-agent"
    corpus = load_rag_benchmark_corpus(repo_root)
    queries = build_benchmark_queries(corpus)

    # Prepare unlabeled unit texts for embedder & LM fitting (zero gold boundary/parent leakage)
    all_unit_texts: list[str] = []
    unlabeled_docs: dict[str, list[str]] = {}
    gold_units_by_doc = {}
    gold_unit_texts: dict[str, str] = {}
    unit_lookup = {}

    for doc_id, doc in corpus.items():
        unlabeled_docs[doc_id] = [u.text for u in doc.gold_units]
        gold_units_by_doc[doc_id] = doc.gold_units
        all_unit_texts.extend(unlabeled_docs[doc_id])
        for u in doc.gold_units:
            gold_unit_texts[u.unit_id] = u.text
            unit_lookup[u.unit_id] = u

    embedder = LocalTfidfSvdEmbedder(max_dim=256, min_df=1).fit(all_unit_texts)
    lm_scorer = InterpolatedNgramEntropyScorer().fit(all_unit_texts)

    # ------------------------------------------------------------------
    # Experiment 1: Chunking & Topic-1 Ablations
    # ------------------------------------------------------------------
    chunkers = [
        FixedCharChunker(chunk_size=260, chunk_overlap_units=1),
        SymmetricSemanticChunker(embedder=embedder, buffer_size=1, percentile_threshold=80.0),
        AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=False, use_multiscale=False),
        AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=True, use_multiscale=False),
        AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=True, use_multiscale=True),
        AMRFChunker(embedder=embedder, use_late_pooling=False, use_anisotropic_gate=True, use_multiscale=True),
    ]

    exp1_results: list[dict] = []
    chunks_cache: dict[str, dict[str, list]] = {}

    for ch in chunkers:
        embedder.reset_stats()
        chunks_by_doc = {
            doc_id: ch.chunk(doc_id, texts)
            for doc_id, texts in unlabeled_docs.items()
        }
        embed_calls = embedder.embed_call_count
        embedded_chars = embedder.embedded_char_count
        metrics = compute_chunking_metrics(gold_units_by_doc, chunks_by_doc)
        metrics["Embed_Calls"] = float(embed_calls)
        metrics["Embedded_Chars"] = float(embedded_chars)
        exp1_results.append({"name": ch.name, "metrics": metrics})
        chunks_cache[ch.name] = chunks_by_doc

    # ------------------------------------------------------------------
    # Experiment 2: Downstream Retrieval Across Chunkers (Dense vs Hybrid RRF)
    # ------------------------------------------------------------------
    exp2_results: list[dict] = []
    target_chunkers_for_ret = [
        "FixedChar(260)",
        "SymSemantic(buf=1,p=80)",
        "AMRF(LP,aniso=True,ms=True)",
    ]
    for ch_name in target_chunkers_for_ret:
        all_chunks = [c for doc_chunks in chunks_cache[ch_name].values() for c in doc_chunks]
        for ret_mode in ("dense", "hybrid"):
            retriever = HybridRRFRetriever(embedder=embedder, k_rrf=60, mode=ret_mode)
            retriever.index(all_chunks)
            retrieved_map = {
                q.query_id: retriever.retrieve(q.question, top_k=5)
                for q in queries
                if not q.is_ood
            }
            ret_metrics = compute_retrieval_metrics(queries, retrieved_map, unit_lookup, k=5)
            exp2_results.append({
                "chunker": ch_name,
                "retriever": ret_mode,
                "metrics": ret_metrics,
            })

    # ------------------------------------------------------------------
    # Experiment 3: Topic-2 Context Compression (on AMRF(LP) Hybrid Top-5)
    # ------------------------------------------------------------------
    amrf_chunks = [
        c for doc_chunks in chunks_cache["AMRF(LP,aniso=True,ms=True)"].values() for c in doc_chunks
    ]
    hybrid_ret = HybridRRFRetriever(embedder=embedder, k_rrf=60, mode="hybrid")
    hybrid_ret.index(amrf_chunks)

    retrieved_for_comp = {
        q.query_id: hybrid_ret.retrieve(q.question, top_k=5)
        for q in queries
    }
    raw_contexts = {
        q.query_id: "\n".join(c.text for c in retrieved_for_comp[q.query_id])
        for q in queries
    }

    compressors = [
        NoCompression(),
        AbsoluteEntropyCompressor(scorer=lm_scorer, budget_ratio=0.45),
        IsolatedMICompressor(scorer=lm_scorer, budget_ratio=0.45),
        ReceptiveFieldMICompressor(scorer=lm_scorer, budget_ratio=0.45, enforce_anchor_closure=False),
        ReceptiveFieldMICompressor(scorer=lm_scorer, budget_ratio=0.45, enforce_anchor_closure=True),
    ]

    exp3_results: list[dict] = []
    exp3_by_category: dict[str, dict[str, dict]] = {}

    for comp in compressors:
        compressed_map = {
            q.query_id: comp.compress(q.question, retrieved_for_comp[q.query_id])
            for q in queries
            if not q.is_ood
        }
        overall = compute_compression_metrics(queries, raw_contexts, compressed_map, gold_unit_texts)
        exp3_results.append({"name": comp.name, "metrics": overall})

        cat_breakdown: dict[str, dict] = {}
        for cat in ("single_fact", "anaphora_parent", "negation_constraint", "numerical_boundary", "multi_aspect"):
            sub_q = [q for q in queries if q.category == cat]
            cat_breakdown[cat] = compute_compression_metrics(sub_q, raw_contexts, compressed_map, gold_unit_texts)
        exp3_by_category[comp.name] = cat_breakdown

    # OOD vs In-Domain Mutual Information diagnostic
    in_domain_mis: list[float] = []
    ood_mis: list[float] = []
    for q in queries:
        top1_text = retrieved_for_comp[q.query_id][0].text if retrieved_for_comp[q.query_id] else ""
        mi_val = lm_scorer.mutual_information(q.question, top1_text)
        if q.is_ood:
            ood_mis.append(mi_val)
        else:
            in_domain_mis.append(mi_val)

    ood_diagnostic = {
        "in_domain_mean_MI_bits": sum(in_domain_mis) / max(len(in_domain_mis), 1),
        "ood_mean_MI_bits": sum(ood_mis) / max(len(ood_mis), 1),
    }

    # Save structured JSON artifact
    out_dir = _THIS_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus_stats": {
            doc_id: {
                "units": len(doc.gold_units),
                "gold_boundaries": sum(1 for u in doc.gold_units if u.is_gold_boundary and u.index > 0),
                "chars": len(doc.raw_text),
            }
            for doc_id, doc in corpus.items()
        },
        "query_stats": {
            "total": len(queries),
            "in_domain": sum(1 for q in queries if not q.is_ood),
            "ood": sum(1 for q in queries if q.is_ood),
        },
        "exp1_chunking": exp1_results,
        "exp2_retrieval": exp2_results,
        "exp3_compression": exp3_results,
        "exp3_by_category": exp3_by_category,
        "ood_diagnostic": ood_diagnostic,
    }
    (out_dir / "experiment_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Pretty console summary
    print("=== Corpus & Benchmark Summary ===")
    for doc_id, st in payload["corpus_stats"].items():
        print(f"  {doc_id:16s}: {st['units']:4d} units | {st['gold_boundaries']:2d} gold boundaries | {st['chars']:5d} chars")
    print(f"  Queries         : {payload['query_stats']['total']} total ({payload['query_stats']['in_domain']} in-domain, {payload['query_stats']['ood']} OOD)\n")

    print("=== Exp 1: Chunking Quality & Ablations ===")
    print(f"{'Method':38s} | {'F1':>6s} | {'F1±1':>6s} | {'Pk↓':>6s} | {'WD↓':>6s} | {'Integ':>6s} | {'Contam↓':>7s} | {'Calls':>5s}")
    print("-" * 102)
    for r in exp1_results:
        m = r["metrics"]
        print(
            f"{r['name']:38s} | {_format_pct(m['Boundary_F1']):>6s} | {_format_pct(m['Boundary_F1_Tol1']):>6s} | "
            f"{m['Pk_Error']:.3f}  | {m['WindowDiff_Error']:.3f}  | {_format_pct(m['Span_Integrity_Rate']):>6s} | "
            f"{_format_pct(m['Contamination_Rate']):>7s} | {int(m['Embed_Calls']):5d}"
        )

    print("\n=== Exp 2: Downstream Retrieval (Top-5) ===")
    print(f"{'Chunker':28s} | {'Retriever':8s} | {'Hit@5':>6s} | {'Recall@5':>8s} | {'MRR@5':>6s} | {'NDCG@5':>6s}")
    print("-" * 76)
    for r in exp2_results:
        m = r["metrics"]
        print(
            f"{r['chunker']:28s} | {r['retriever']:8s} | {_format_pct(m['HitRate@5']):>6s} | "
            f"{_format_pct(m['Recall@5']):>8s} | {m['MRR@5']:.3f}  | {m['NDCG@5']:.3f}"
        )

    print("\n=== Exp 3: Receptive-Field Mutual Information Compression (Budget=45%) ===")
    print(f"{'Compressor':36s} | {'Kept':>6s} | {'EvidRet':>7s} | {'ParAnc':>7s} | {'Constr':>7s} | {'DensGain':>8s}")
    print("-" * 88)
    for r in exp3_results:
        m = r["metrics"]
        print(
            f"{r['name']:36s} | {_format_pct(m['Kept_Ratio']):>6s} | {_format_pct(m['Evidence_Retention']):>7s} | "
            f"{_format_pct(m['Parent_Anchor_Retention']):>7s} | {_format_pct(m['Constraint_Survival']):>7s} | "
            f"{m['Info_Density_Gain']:.2f}x"
        )

    print("\n=== OOD Diagnostic (Top-1 Mutual Information Bits) ===")
    print(
        f"  In-Domain Mean MI: {ood_diagnostic['in_domain_mean_MI_bits']:.4f} bits | "
        f"OOD Mean MI: {ood_diagnostic['ood_mean_MI_bits']:.4f} bits"
    )
    return payload


if __name__ == "__main__":
    run_all()
