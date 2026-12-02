"""Main experiment runner for ScopeRF-RAG Legal Contract & Compliance Prototype.

Usage:
  Offline CPU quick run (default):
      python scripts/run_legal_prototype.py --config configs/legal_sandbox_offline.json

  Single-GPU 24GB neural run (requires requirements-gpu.txt + LegalBench-RAG):
      python scripts/run_legal_prototype.py --config configs/legal_gpu_24gb.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.backends.local_offline import (
    InterpolatedNgramEntropyScorer,
    LocalTfidfSvdEmbedder,
)
from scoperf.benchmark import (
    compute_chunking_metrics,
    compute_compression_metrics,
    compute_retrieval_metrics,
    load_legal_sandbox,
    load_legalbench_rag_subset,
)
from scoperf.chunking import AMRFChunker, FixedCharChunker, SymmetricSemanticChunker
from scoperf.compression import (
    AbsoluteEntropyCompressor,
    ExternalPrunerBaseline,
    IsolatedMICompressor,
    NoCompression,
    ScopeRFMICompressor,
)
from scoperf.retrieval import HybridRRFRetriever


def _pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def _build_backends(cfg: dict, all_unit_texts: list[str]):
    mode = cfg.get("mode", "offline")
    if mode == "offline":
        emb_cfg = cfg.get("embedder", {})
        ent_cfg = cfg.get("entropy_scorer", {})
        embedder = LocalTfidfSvdEmbedder(
            max_dim=int(emb_cfg.get("max_dim", 256)),
            min_df=int(emb_cfg.get("min_df", 1)),
        ).fit(all_unit_texts)
        scorer = InterpolatedNgramEntropyScorer(
            smoothing=float(ent_cfg.get("smoothing", 0.35)),
            context_mix=float(ent_cfg.get("context_mix", 0.68)),
        ).fit(all_unit_texts)
        return embedder, scorer, None

    # Single-GPU neural mode
    from scoperf.backends.gpu_neural import (
        HuggingFaceCausalLMScorer,
        HuggingFaceEmbedder,
        ProvencePrunerAdapter,
    )

    device = cfg.get("device", "cuda")
    emb_cfg = cfg["embedder"]
    ent_cfg = cfg["entropy_scorer"]
    embedder = HuggingFaceEmbedder(
        model_name=emb_cfg["model_name"],
        device=device,
        batch_size=int(emb_cfg.get("batch_size", 32)),
        max_length=int(emb_cfg.get("max_length", 1024)),
    )
    scorer = HuggingFaceCausalLMScorer(
        model_name=ent_cfg["model_name"],
        device=device,
        dtype=ent_cfg.get("dtype", "float16"),
        max_length=int(ent_cfg.get("max_length", 2048)),
    )
    ext_pruner = None
    if "external_pruner" in cfg and cfg["external_pruner"].get("type") == "provence":
        p_cfg = cfg["external_pruner"]
        ext_pruner = ProvencePrunerAdapter(
            model_name=p_cfg["model_name"],
            device=device,
            threshold=float(p_cfg.get("threshold", 0.1)),
        )
    return embedder, scorer, ext_pruner


def run_experiment(config_path: Path) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    ds_cfg = cfg["dataset"]
    t_load0 = time.perf_counter()
    if ds_cfg["type"] == "legal_sandbox":
        corpus, queries = load_legal_sandbox(_REPO_ROOT / ds_cfg["dir"])
    elif ds_cfg["type"] == "legalbench_rag":
        corpus, queries = load_legalbench_rag_subset(
            _REPO_ROOT / ds_cfg["dir"],
            subsets=ds_cfg.get("subsets", ["contractnli", "cuad"]),
            max_queries=int(ds_cfg.get("max_queries", 200)),
            scope_stress_only=bool(ds_cfg.get("scope_stress_only", False)),
        )
    else:
        raise ValueError(f"Unknown dataset type: {ds_cfg['type']}")
    load_seconds = time.perf_counter() - t_load0

    unlabeled_docs: dict[str, list[str]] = {}
    gold_units_by_doc = {}
    gold_unit_texts: dict[str, str] = {}
    all_unit_texts: list[str] = []

    for doc_id, doc in corpus.items():
        unlabeled_docs[doc_id] = [u.text for u in doc.gold_units]
        gold_units_by_doc[doc_id] = doc.gold_units
        all_unit_texts.extend(unlabeled_docs[doc_id])
        for u in doc.gold_units:
            gold_unit_texts[u.unit_id] = u.text

    embedder, scorer, ext_pruner = _build_backends(cfg, all_unit_texts)

    # ------------------------------------------------------------------
    # Exp 1: Legal Chunking & Scope-Graph Extraction
    # ------------------------------------------------------------------
    chunkers = [
        FixedCharChunker(chunk_size=360, chunk_overlap_units=1),
        SymmetricSemanticChunker(embedder=embedder, buffer_size=1, percentile_threshold=80.0),
        AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=False, use_multiscale=False),
        AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=True, use_multiscale=False),
        AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=True, use_multiscale=True),
    ]
    if len(all_unit_texts) <= 1500:
        chunkers.append(
            AMRFChunker(embedder=embedder, use_late_pooling=False, use_anisotropic_gate=True, use_multiscale=True)
        )

    exp1_results: list[dict] = []
    chunks_cache: dict[str, dict[str, list]] = {}
    for ch in chunkers:
        embedder.reset_stats()
        chunks_by_doc = {doc_id: ch.chunk(doc_id, texts) for doc_id, texts in unlabeled_docs.items()}
        metrics = compute_chunking_metrics(gold_units_by_doc, chunks_by_doc)
        scope_edge_cnt = sum(
            len(c.rf_meta.scope_edges)
            for doc_chunks in chunks_by_doc.values()
            for c in doc_chunks
            if c.rf_meta
        )
        proviso_edge_cnt = sum(
            sum(1 for e in c.rf_meta.scope_edges if e.relation == "proviso_of")
            for doc_chunks in chunks_by_doc.values()
            for c in doc_chunks
            if c.rf_meta
        )
        metrics["Embed_Calls"] = float(embedder.embed_call_count)
        metrics["Scope_Edges"] = float(scope_edge_cnt)
        metrics["Proviso_Edges"] = float(proviso_edge_cnt)
        exp1_results.append({"name": ch.name, "metrics": metrics})
        chunks_cache[ch.name] = chunks_by_doc

    # ------------------------------------------------------------------
    # Exp 2: Legal Retrieval Across Chunkers
    # ------------------------------------------------------------------
    top_k = int(cfg["retrieval"].get("top_k", 5))
    recall_k = int(cfg["retrieval"].get("recall_k", 20))
    k_rrf = int(cfg["retrieval"].get("k_rrf", 60))

    exp2_results: list[dict] = []
    for ch_name in ("FixedChar(360)", "SymSemantic(buf=1,p=80)", "AMRF(LP,aniso=True,ms=True)"):
        all_chunks = [c for doc_chunks in chunks_cache[ch_name].values() for c in doc_chunks]
        for ret_mode in ("dense", "hybrid"):
            retriever = HybridRRFRetriever(embedder=embedder, k_rrf=k_rrf, mode=ret_mode)
            retriever.index(all_chunks)
            ret_map = {
                q.query_id: retriever.retrieve(q.question, top_k=top_k, recall_k=recall_k)
                for q in queries
                if not q.is_ood
            }
            exp2_results.append(
                {
                    "chunker": ch_name,
                    "retriever": ret_mode,
                    "metrics": compute_retrieval_metrics(queries, ret_map, k=top_k),
                }
            )

    # ------------------------------------------------------------------
    # Exp 3: Scope-Safe Context Compression (Pareto across budgets)
    # ------------------------------------------------------------------
    amrf_chunks = [c for doc_chunks in chunks_cache["AMRF(LP,aniso=True,ms=True)"].values() for c in doc_chunks]
    hybrid_ret = HybridRRFRetriever(embedder=embedder, k_rrf=k_rrf, mode="hybrid")
    hybrid_ret.index(amrf_chunks)

    retrieved_for_comp = {
        q.query_id: hybrid_ret.retrieve(q.question, top_k=top_k, recall_k=recall_k)
        for q in queries
    }
    raw_contexts = {
        q.query_id: "\n".join(c.text for c in retrieved_for_comp[q.query_id])
        for q in queries
    }

    default_budget = float(cfg["compression"].get("default_budget", 0.45))
    budget_ratios = [float(b) for b in cfg["compression"].get("budget_ratios", [default_budget])]

    exp3_by_budget: dict[str, list[dict]] = {}
    sample_case_study: dict[str, str] = {}

    for b_ratio in budget_ratios:
        compressors = [
            NoCompression(),
            AbsoluteEntropyCompressor(scorer=scorer, budget_ratio=b_ratio),
            IsolatedMICompressor(scorer=scorer, budget_ratio=b_ratio),
            ScopeRFMICompressor(
                scorer=scorer,
                budget_ratio=b_ratio,
                enforce_anchor_closure=True,
                enforce_proviso_closure=False,
            ),
            ScopeRFMICompressor(
                scorer=scorer,
                budget_ratio=b_ratio,
                enforce_anchor_closure=True,
                enforce_proviso_closure=True,
            ),
        ]
        if ext_pruner is not None:
            compressors.append(ExternalPrunerBaseline(pruner=ext_pruner, budget_ratio=b_ratio, label="Provence"))
            compressors.append(
                ScopeRFMICompressor(
                    external_pruner=ext_pruner,
                    budget_ratio=b_ratio,
                    enforce_anchor_closure=True,
                    enforce_proviso_closure=True,
                )
            )

        b_rows: list[dict] = []
        for comp in compressors:
            comp_map = {
                q.query_id: comp.compress(q.question, retrieved_for_comp[q.query_id])
                for q in queries
                if not q.is_ood
            }
            metrics = compute_compression_metrics(queries, raw_contexts, comp_map, gold_unit_texts)
            b_rows.append({"name": comp.name, "metrics": metrics})

            # Capture a concrete Silent Scope-Breaking case study at default budget
            if abs(b_ratio - default_budget) < 1e-6 and "leg05" in comp_map:
                if comp.name.startswith("IsolatedMI") or comp.name.startswith("ScopeRF-MIC(r=") and "prov=True" in comp.name:
                    sample_case_study[comp.name] = comp_map["leg05"]

        exp3_by_budget[f"{b_ratio:.2f}"] = b_rows

    # OOD Mutual Information Separation Diagnostic
    in_mis = [
        scorer.mutual_information(q.question, retrieved_for_comp[q.query_id][0].text)
        for q in queries
        if not q.is_ood and retrieved_for_comp[q.query_id]
    ]
    ood_mis = [
        scorer.mutual_information(q.question, retrieved_for_comp[q.query_id][0].text)
        for q in queries
        if q.is_ood and retrieved_for_comp[q.query_id]
    ]
    ood_diag = {
        "in_domain_mean_MI_bits": sum(in_mis) / max(len(in_mis), 1),
        "ood_mean_MI_bits": sum(ood_mis) / max(len(ood_mis), 1),
    }

    payload = {
        "experiment_name": cfg["experiment_name"],
        "mode": cfg["mode"],
        "corpus_stats": {
            doc_id: {
                "units": len(doc.gold_units),
                "gold_boundaries": sum(1 for u in doc.gold_units if u.is_gold_boundary and u.index > 0),
                "proviso_units": sum(1 for u in doc.gold_units if u.role == "proviso"),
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
        "exp3_compression_by_budget": exp3_by_budget,
        "ood_diagnostic": ood_diag,
        "sample_case_study_leg05": sample_case_study,
    }

    out_dir = _REPO_ROOT / cfg.get("output_dir", "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{cfg['experiment_name']}.json"
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print formatted tables
    print(f"=== ScopeRF-RAG Legal Prototype ({cfg['experiment_name']}) ===")
    print(
        f"  Loaded {len(corpus)} docs ({len(all_unit_texts)} units) & {len(queries)} queries "
        f"in {load_seconds:.2f}s"
    )
    if len(corpus) <= 6:
        for doc_id, st in payload["corpus_stats"].items():
            print(
                f"  {doc_id:20s}: {st['units']:3d} units | {st['gold_boundaries']:2d} gold boundaries | "
                f"{st['proviso_units']:2d} proviso/exception clauses"
            )
    else:
        tot_b = sum(st["gold_boundaries"] for st in payload["corpus_stats"].values())
        tot_p = sum(st["proviso_units"] for st in payload["corpus_stats"].values())
        print(f"  Corpus Totals       : {tot_b} gold boundaries | {tot_p} proviso/exception clauses")
    print(f"  Queries             : {payload['query_stats']['total']} total ({payload['query_stats']['in_domain']} in-domain, {payload['query_stats']['ood']} OOD)\n")

    print("=== Exp 1: Legal Chunking & Scope-Graph Extraction ===")
    print(f"{'Method':38s} | {'F1':>6s} | {'Pk↓':>6s} | {'WD↓':>6s} | {'Integ':>6s} | {'Contam↓':>7s} | {'ProvEdge':>8s} | {'Calls':>5s}")
    print("-" * 104)
    for r in exp1_results:
        m = r["metrics"]
        print(
            f"{r['name']:38s} | {_pct(m['Boundary_F1']):>6s} | {m['Pk_Error']:.3f}  | {m['WindowDiff_Error']:.3f}  | "
            f"{_pct(m['Span_Integrity_Rate']):>6s} | {_pct(m['Contamination_Rate']):>7s} | "
            f"{int(m['Proviso_Edges']):8d} | {int(m['Embed_Calls']):5d}"
        )

    print(f"\n=== Exp 2: Legal Retrieval (Top-{top_k}) ===")
    print(f"{'Chunker':28s} | {'Retriever':8s} | {'Hit@K':>6s} | {'Recall@K':>8s} | {'MRR@K':>6s} | {'NDCG@K':>6s}")
    print("-" * 76)
    for r in exp2_results:
        m = r["metrics"]
        print(
            f"{r['chunker']:28s} | {r['retriever']:8s} | {_pct(m[f'HitRate@{top_k}']):>6s} | "
            f"{_pct(m[f'Recall@{top_k}']):>8s} | {m[f'MRR@{top_k}']:.3f}  | {m[f'NDCG@{top_k}']:.3f}"
        )

    key_b = f"{default_budget:.2f}"
    print(f"\n=== Exp 3: Scope-Safe Context Compression (Budget={int(default_budget * 100)}%) ===")
    print(f"{'Compressor':42s} | {'Kept':>6s} | {'Evid':>6s} | {'SCR':>6s} | {'ESR':>6s} | {'Constr':>6s} | {'Safe':>6s} | {'Gain':>5s}")
    print("-" * 106)
    for r in exp3_by_budget[key_b]:
        m = r["metrics"]
        print(
            f"{r['name']:42s} | {_pct(m['Kept_Ratio']):>6s} | {_pct(m['Evidence_Retention']):>6s} | "
            f"{_pct(m['SCR_Parent_Closure']):>6s} | {_pct(m['ESR_Proviso_Survival']):>6s} | "
            f"{_pct(m['Constraint_Survival']):>6s} | {_pct(m['Scope_Safe_Rate']):>6s} | {m['Info_Density_Gain']:.2f}x"
        )

    print("\n=== OOD Mutual Information Diagnostic ===")
    print(
        f"  In-Domain Mean MI: {ood_diag['in_domain_mean_MI_bits']:.4f} bits | "
        f"OOD Mean MI: {ood_diag['ood_mean_MI_bits']:.4f} bits"
    )
    print(f"\nSaved full JSON results to: {out_file}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScopeRF-RAG Legal Contract Prototype Experiments.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/legal_sandbox_offline.json",
        help="Path to JSON experiment config.",
    )
    args = parser.parse_args()
    run_experiment(_REPO_ROOT / args.config)


if __name__ == "__main__":
    main()
