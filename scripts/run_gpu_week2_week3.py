"""Week 2 & Week 3 Single-GPU (RTX 5080 Laptop 16GB VRAM) Neural Benchmark & PFR Audit.

Stages (with sequential GPU VRAM offload so peak stays < 9GB on 16GB VRAM):
  Stage A: BAAI/bge-base-en-v1.5 (BF16) -> LegalBench-RAG Chunking & Retrieval
  Stage B: Qwen/Qwen2.5-0.5B (BF16) + Provence (ICLR 2025, DeBERTa-v3) ->
           Multi-budget Compression Pareto (r=0.30, 0.45, 0.60) on LegalBench-RAG,
           Legal Sandbox, and ContractNLI Scope-Stress contexts
  Stage C: Qwen/Qwen3-4B (BF16) -> End-to-End Legal NLI Accuracy & Polarity-Flip Rate (PFR)
           Audit + concrete Silent Scope-Breaking case studies
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.backends.gpu_neural import (
    HuggingFaceCausalLMScorer,
    HuggingFaceEmbedder,
    HuggingFaceLegalJudge,
    ProvencePrunerAdapter,
)
from scoperf.benchmark import (
    compute_chunking_metrics,
    compute_compression_metrics,
    compute_retrieval_metrics,
    load_contractnli_polarity_set,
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


def _peak_vram_mb() -> float:
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0


def _reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _build_contractnli_eval_items(cnli_stress: list[dict], max_items: int = 48) -> list[dict]:
    """Selects balanced Entailment vs Contradiction real ContractNLI items with multi-clause context.

    Pairs each item's real ContractNLI premise with 3 distractor premises from other contracts
    to form realistic retrieved multi-chunk contexts for compression & PFR stress testing.
    """
    entail = [r for r in cnli_stress if r["label"] == "entailment" and len(r["premise"]) >= 120]
    contra = [r for r in cnli_stress if r["label"] == "contradiction" and len(r["premise"]) >= 120]
    neutral = [r for r in cnli_stress if r["label"] == "neutral" and len(r["premise"]) >= 120]

    n_e = min(len(entail), max_items // 2)
    n_c = min(len(contra), max_items // 2)
    chosen = entail[:n_e] + contra[:n_c]
    distractor_pool = neutral + entail[n_e:] + contra[n_c:]

    items: list[dict] = []
    for idx, row in enumerate(chosen):
        d1 = distractor_pool[(idx * 3) % len(distractor_pool)]["premise"]
        d2 = distractor_pool[(idx * 3 + 1) % len(distractor_pool)]["premise"]
        d3 = distractor_pool[(idx * 3 + 2) % len(distractor_pool)]["premise"]
        # Construct realistic multi-clause contract excerpt with section headers
        raw_doc_lines = [
            "Section 1. General Commercial Terms",
            d1.strip(),
            "Section 2. Governing Clause and Exceptions",
            row["premise"].strip(),
            "Section 3. Miscellaneous Covenants",
            d2.strip(),
            "Section 4. Supplemental Administrative Rules",
            d3.strip(),
        ]
        items.append(
            {
                "item_id": f"cnli_{idx:03d}",
                "hypothesis": row["hypothesis"],
                "gold_label": row["label"],
                "tags": row["tags"],
                "gold_premise": row["premise"].strip(),
                "lines": raw_doc_lines,
            }
        )
    return items


def _resolve_model_path(local_candidate: Path, env_var: str, hf_default: str) -> str:
    import os

    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val
    if local_candidate.exists():
        return str(local_candidate)
    return hf_default


def run_all() -> dict:
    hf_cache = _REPO_ROOT / ".hf_cache"
    bge_path = _resolve_model_path(hf_cache / "bge-base-en-v1.5", "SCOPERF_EMBED_MODEL", "BAAI/bge-base-en-v1.5")
    qwen05_path = _resolve_model_path(hf_cache / "qwen2.5-0.5b", "SCOPERF_MI_MODEL", "Qwen/Qwen2.5-0.5B")
    provence_path = _resolve_model_path(
        hf_cache / "provence-debertav3",
        "SCOPERF_PRUNER_MODEL",
        "naver/provence-reranker-debertav3-v1",
    )
    qwen3_4b_path = _resolve_model_path(hf_cache / "qwen3-4b", "SCOPERF_JUDGE_MODEL", "Qwen/Qwen3-4B")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== ScopeRF-RAG Week 2 & 3 GPU Suite on {gpu_name} ===")

    # Load datasets
    lbrag_corpus, lbrag_queries = load_legalbench_rag_subset(
        _REPO_ROOT / "data" / "external" / "legalbench_rag",
        subsets=["contractnli", "cuad"],
        max_queries=120,
    )
    sandbox_corpus, sandbox_queries = load_legal_sandbox(_REPO_ROOT / "data" / "legal_sandbox")
    cnli_stress = load_contractnli_polarity_set(_REPO_ROOT / "data" / "external" / "contractnli")
    cnli_items = _build_contractnli_eval_items(cnli_stress, max_items=48)

    print(
        f"Loaded: LegalBench-RAG ({len(lbrag_corpus)} docs, {len(lbrag_queries)} queries), "
        f"Legal Sandbox ({len(sandbox_queries)} queries), ContractNLI PFR Set ({len(cnli_items)} items)"
    )

    # ==================================================================
    # STAGE A: BGE-base-en-v1.5 Chunking & Retrieval
    # ==================================================================
    print("\n--- Stage A: BGE-base-en-v1.5 Chunking & Retrieval (BF16) ---")
    _reset_peak()
    t0 = time.perf_counter()
    embedder = HuggingFaceEmbedder(model_name=bge_path, device="cuda", batch_size=32, max_length=512)

    lbrag_unlabeled = {d: [u.text for u in doc.gold_units] for d, doc in lbrag_corpus.items()}
    lbrag_gold_units = {d: doc.gold_units for d, doc in lbrag_corpus.items()}
    lbrag_gold_texts = {u.unit_id: u.text for doc in lbrag_corpus.values() for u in doc.gold_units}

    chunkers = [
        FixedCharChunker(chunk_size=360, chunk_overlap_units=1),
        SymmetricSemanticChunker(embedder=embedder, buffer_size=1, percentile_threshold=80.0),
        AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=True, use_multiscale=True),
    ]

    stage_a_chunking: list[dict] = []
    chunks_cache: dict[str, dict[str, list]] = {}
    for ch in chunkers:
        embedder.reset_stats()
        t_ch = time.perf_counter()
        c_by_doc = {d: ch.chunk(d, texts) for d, texts in lbrag_unlabeled.items()}
        ch_sec = time.perf_counter() - t_ch
        m = compute_chunking_metrics(lbrag_gold_units, c_by_doc)
        m["Embed_Calls"] = float(embedder.embed_call_count)
        m["Latency_Sec"] = round(ch_sec, 2)
        m["Proviso_Edges"] = float(
            sum(
                sum(1 for e in c.rf_meta.scope_edges if e.relation == "proviso_of")
                for dcs in c_by_doc.values()
                for c in dcs
                if c.rf_meta
            )
        )
        stage_a_chunking.append({"name": ch.name, "metrics": m})
        chunks_cache[ch.name] = c_by_doc
        print(
            f"  [Chunk] {ch.name:30s} | F1={m['Boundary_F1']*100:5.1f}% | Pk={m['Pk_Error']:.3f} | "
            f"Integ={m['Span_Integrity_Rate']*100:5.1f}% | Contam={m['Contamination_Rate']*100:4.1f}% | {ch_sec:.2f}s"
        )

    stage_a_retrieval: list[dict] = []
    amrf_retrieved_lbrag: dict[str, list] = {}
    for ch_name in ("FixedChar(360)", "SymSemantic(buf=1,p=80)", "AMRF(LP,aniso=True,ms=True)"):
        all_chunks = [c for dcs in chunks_cache[ch_name].values() for c in dcs]
        for mode in ("dense", "hybrid"):
            ret = HybridRRFRetriever(embedder=embedder, k_rrf=60, mode=mode)
            ret.index(all_chunks)
            rmap = {q.query_id: ret.retrieve(q.question, top_k=5, recall_k=25) for q in lbrag_queries}
            rm = compute_retrieval_metrics(lbrag_queries, rmap, k=5)
            stage_a_retrieval.append({"chunker": ch_name, "retriever": mode, "metrics": rm})
            print(
                f"  [Retr ] {ch_name:28s} ({mode:6s}) | Hit@5={rm['HitRate@5']*100:5.1f}% | "
                f"Rec@5={rm['Recall@5']*100:5.1f}% | MRR@5={rm['MRR@5']:.3f} | NDCG@5={rm['NDCG@5']:.3f}"
            )
            if ch_name == "AMRF(LP,aniso=True,ms=True)" and mode == "hybrid":
                amrf_retrieved_lbrag = rmap

    # Also chunk & retrieve English Legal Sandbox (for crisp bilingual/proviso GPU verification)
    sb_en_doc = sandbox_corpus["msa_nda_en"]
    sb_en_queries = [q for q in sandbox_queries if q.doc_id == "msa_nda_en" and not q.is_ood]
    sb_gold_texts = {u.unit_id: u.text for u in sb_en_doc.gold_units}
    amrf_sb_chunks = AMRFChunker(embedder=embedder).chunk("msa_nda_en", [u.text for u in sb_en_doc.gold_units])
    sb_ret = HybridRRFRetriever(embedder=embedder, k_rrf=60, mode="hybrid")
    sb_ret.index(amrf_sb_chunks)
    sb_retrieved = {q.query_id: sb_ret.retrieve(q.question, top_k=4, recall_k=12) for q in sb_en_queries}

    # Chunk ContractNLI PFR items using AMRF so ScopeEdges travel into compression!
    cnli_chunker = AMRFChunker(embedder=embedder)
    for item in cnli_items:
        # Split each premise line cleanly into atomic sentences so proviso sentences become distinct units
        units: list[str] = []
        for ln in item["lines"]:
            if len(ln) > 180 and not ln.startswith("Section "):
                import re
                parts = re.split(r"(?<=[.;])\s+(?=[A-Z0-9\"(]|Provided|Except|Unless|Notwithstanding)", ln)
                units.extend([p.strip() for p in parts if p.strip()])
            else:
                units.append(ln)
        item["chunks"] = cnli_chunker.chunk(item["item_id"], units)
        item["raw_context"] = "\n".join(c.text for c in item["chunks"])

    stage_a_vram = _peak_vram_mb()
    stage_a_sec = round(time.perf_counter() - t0, 2)
    embedder.unload()
    print(f"Stage A done in {stage_a_sec}s | Peak VRAM: {stage_a_vram} MB")

    # ==================================================================
    # STAGE B: Qwen2.5-0.5B MI Scorer + Provence (ICLR 2025) Compression
    # ==================================================================
    print("\n--- Stage B: Qwen2.5-0.5B MI + Provence (ICLR 2025) Compression ---")
    _reset_peak()
    t1 = time.perf_counter()
    qwen_scorer = HuggingFaceCausalLMScorer(model_name=qwen05_path, device="cuda", dtype="bfloat16", max_length=1024)
    provence = ProvencePrunerAdapter(model_name=provence_path, device="cuda", max_length=512, dtype="bfloat16")
    stage_b_vram_loaded = _peak_vram_mb()

    # Select subset of LegalBench-RAG queries where retrieval actually hit (so compression fidelity is cleanly isolated!)
    lbrag_hit_queries = [
        q
        for q in lbrag_queries
        if any(
            set(q.gold_unit_ids) & {f"{c.doc_id}::u{u:04d}" for u in c.unit_indices}
            for c in amrf_retrieved_lbrag[q.query_id]
        )
    ]
    print(f"  Evaluating GPU compression on {len(lbrag_hit_queries)} hit LegalBench-RAG queries + {len(sb_en_queries)} Legal Sandbox EN queries + {len(cnli_items)} ContractNLI PFR items")

    def _make_compressors(b_ratio: float):
        return [
            ("NoCompression", NoCompression()),
            (f"AbsEntropy-Qwen0.5B(r={b_ratio:.2f})", AbsoluteEntropyCompressor(qwen_scorer, budget_ratio=b_ratio)),
            (f"IsolatedMI-Qwen0.5B(r={b_ratio:.2f})", IsolatedMICompressor(qwen_scorer, budget_ratio=b_ratio)),
            (
                f"ScopeRF-MIC-Qwen0.5B(r={b_ratio:.2f})",
                ScopeRFMICompressor(
                    scorer=qwen_scorer,
                    budget_ratio=b_ratio,
                    enforce_anchor_closure=True,
                    enforce_proviso_closure=True,
                    label=f"ScopeRF-MIC-Qwen0.5B(r={b_ratio:.2f})",
                ),
            ),
            (f"Provence-ICLR25(r={b_ratio:.2f})", ExternalPrunerBaseline(provence, budget_ratio=b_ratio, label="Provence-ICLR25")),
            (
                f"Provence+ScopeRF(r={b_ratio:.2f})",
                ScopeRFMICompressor(
                    external_pruner=provence,
                    budget_ratio=b_ratio,
                    enforce_anchor_closure=True,
                    enforce_proviso_closure=True,
                    label=f"Provence+ScopeRF(r={b_ratio:.2f})",
                ),
            ),
        ]

    # B.1: Legal Sandbox EN Pareto across r in {0.30, 0.45, 0.60}
    sb_raw = {q.query_id: "\n".join(c.text for c in sb_retrieved[q.query_id]) for q in sb_en_queries}
    sb_pareto: dict[str, list[dict]] = {}
    for br in (0.30, 0.45, 0.60):
        rows = []
        for label, comp in _make_compressors(br):
            t_c = time.perf_counter()
            cmap = {q.query_id: comp.compress(q.question, sb_retrieved[q.query_id]) for q in sb_en_queries}
            ms = (time.perf_counter() - t_c) * 1000.0 / max(len(sb_en_queries), 1)
            m = compute_compression_metrics(sb_en_queries, sb_raw, cmap, sb_gold_texts)
            m["Latency_ms_per_q"] = round(ms, 1)
            rows.append({"name": label, "metrics": m})
        sb_pareto[f"{br:.2f}"] = rows

    print("\n  [Legal Sandbox EN GPU Compression @ r=0.45]")
    for r in sb_pareto["0.45"]:
        m = r["metrics"]
        print(
            f"    {r['name']:34s} | Kept={m['Kept_Ratio']*100:4.1f}% | Evid={m['Evidence_Retention']*100:5.1f}% | "
            f"SCR={m['SCR_Parent_Closure']*100:5.1f}% | ESR={m['ESR_Proviso_Survival']*100:5.1f}% | "
            f"Safe={m['Scope_Safe_Rate']*100:5.1f}% | {m['Latency_ms_per_q']:5.1f}ms"
        )

    # B.2: Real LegalBench-RAG GPU Compression @ r=0.45 (cap to 45 hit queries for fast crisp runtime)
    lbrag_eval_q = lbrag_hit_queries[:45]
    lbrag_raw = {q.query_id: "\n".join(c.text for c in amrf_retrieved_lbrag[q.query_id]) for q in lbrag_eval_q}
    lbrag_comp_rows: list[dict] = []
    for label, comp in _make_compressors(0.45):
        t_c = time.perf_counter()
        cmap = {q.query_id: comp.compress(q.question, amrf_retrieved_lbrag[q.query_id]) for q in lbrag_eval_q}
        ms = (time.perf_counter() - t_c) * 1000.0 / max(len(lbrag_eval_q), 1)
        m = compute_compression_metrics(lbrag_eval_q, lbrag_raw, cmap, lbrag_gold_texts)
        m["Latency_ms_per_q"] = round(ms, 1)
        lbrag_comp_rows.append({"name": label, "metrics": m})

    print("\n  [Real LegalBench-RAG GPU Compression @ r=0.45]")
    for r in lbrag_comp_rows:
        m = r["metrics"]
        print(
            f"    {r['name']:34s} | Kept={m['Kept_Ratio']*100:4.1f}% | Evid={m['Evidence_Retention']*100:5.1f}% | "
            f"SCR={m['SCR_Parent_Closure']*100:5.1f}% | ESR={m['ESR_Proviso_Survival']*100:5.1f}% | "
            f"Safe={m['Scope_Safe_Rate']*100:5.1f}% | {m['Latency_ms_per_q']:5.1f}ms"
        )

    # B.3: Compress ContractNLI PFR items @ r=0.45 for Stage C Judge
    cnli_compressed: dict[str, dict[str, str]] = {}
    cnli_comp_stats: dict[str, dict[str, float]] = {}
    for label, comp in _make_compressors(0.45):
        t_c = time.perf_counter()
        cmap: dict[str, str] = {}
        ratios: list[float] = []
        for item in cnli_items:
            out_txt = comp.compress(item["hypothesis"], item["chunks"])
            cmap[item["item_id"]] = out_txt
            ratios.append(len(out_txt) / max(len(item["raw_context"]), 1))
        cnli_compressed[label] = cmap
        cnli_comp_stats[label] = {
            "Kept_Ratio": sum(ratios) / max(len(ratios), 1),
            "Comp_Latency_ms": round((time.perf_counter() - t_c) * 1000.0 / max(len(cnli_items), 1), 1),
        }

    stage_b_vram = _peak_vram_mb()
    stage_b_sec = round(time.perf_counter() - t1, 2)
    qwen_scorer.unload()
    provence.unload()
    print(f"Stage B done in {stage_b_sec}s | Peak VRAM: {stage_b_vram} MB (loaded: {stage_b_vram_loaded} MB)")

    # ==================================================================
    # STAGE C: Week 3 End-to-End Qwen3-4B Legal NLI & Polarity-Flip Audit
    # ==================================================================
    print("\n--- Stage C: Qwen3-4B End-to-End Legal NLI & Polarity-Flip Rate (PFR) Audit ---")
    _reset_peak()
    t2 = time.perf_counter()
    judge = HuggingFaceLegalJudge(model_name=qwen3_4b_path, device="cuda", dtype="bfloat16", max_input_tokens=2048)

    preds_by_method: dict[str, dict[str, str]] = {}
    latencies_by_method: dict[str, float] = {}
    for label, cmap in cnli_compressed.items():
        preds: dict[str, str] = {}
        lats: list[float] = []
        for item in cnli_items:
            pred, ms = judge.classify_legal_nli(cmap[item["item_id"]], item["hypothesis"])
            preds[item["item_id"]] = pred
            lats.append(ms)
        preds_by_method[label] = preds
        latencies_by_method[label] = round(sum(lats) / max(len(lats), 1), 1)

    base_preds = preds_by_method["NoCompression"]
    base_correct_ids = [
        item["item_id"] for item in cnli_items if base_preds[item["item_id"]] == item["gold_label"]
    ]
    n_base_correct = max(len(base_correct_ids), 1)
    base_lat = latencies_by_method["NoCompression"]

    stage_c_pfr: list[dict] = []
    for label in cnli_compressed.keys():
        preds = preds_by_method[label]
        acc = sum(1 for item in cnli_items if preds[item["item_id"]] == item["gold_label"]) / max(len(cnli_items), 1)
        flips = sum(
            1
            for item in cnli_items
            if item["item_id"] in base_correct_ids and preds[item["item_id"]] != item["gold_label"]
        )
        pfr = flips / n_base_correct
        row = {
            "name": label,
            "Kept_Ratio": cnli_comp_stats[label]["Kept_Ratio"],
            "NLI_Accuracy": acc,
            "Polarity_Flip_Rate": pfr,
            "Flip_Count": flips,
            "Base_Correct_Total": len(base_correct_ids),
            "Comp_Latency_ms": cnli_comp_stats[label]["Comp_Latency_ms"],
            "Judge_Latency_ms": latencies_by_method[label],
            "Judge_Speedup": round(base_lat / max(latencies_by_method[label], 0.1), 2),
        }
        stage_c_pfr.append(row)
        print(
            f"  [PFR  ] {label:34s} | Kept={row['Kept_Ratio']*100:4.1f}% | Acc={acc*100:5.1f}% | "
            f"PFR↓={pfr*100:5.1f}% ({flips}/{len(base_correct_ids)}) | Judge={row['Judge_Latency_ms']:5.1f}ms ({row['Judge_Speedup']:.2f}x)"
        )

    # Extract concrete Silent Scope-Breaking Rescue Case Studies
    case_studies: list[dict] = []
    iso_key = "IsolatedMI-Qwen0.5B(r=0.45)"
    srf_key = "ScopeRF-MIC-Qwen0.5B(r=0.45)"
    prov_key = "Provence-ICLR25(r=0.45)"
    psrf_key = "Provence+ScopeRF(r=0.45)"

    for item in cnli_items:
        iid = item["item_id"]
        if iid not in base_correct_ids:
            continue
        gold = item["gold_label"]
        iso_flipped = preds_by_method[iso_key][iid] != gold and preds_by_method[srf_key][iid] == gold
        prov_flipped = preds_by_method[prov_key][iid] != gold and preds_by_method[psrf_key][iid] == gold
        if iso_flipped or prov_flipped:
            case_studies.append(
                {
                    "item_id": iid,
                    "hypothesis": item["hypothesis"],
                    "gold_label": gold,
                    "tags": item["tags"],
                    "gold_premise": item["gold_premise"][:450],
                    "isolated_mi_pred": preds_by_method[iso_key][iid],
                    "scoperf_mi_pred": preds_by_method[srf_key][iid],
                    "provence_pred": preds_by_method[prov_key][iid],
                    "provence_scoperf_pred": preds_by_method[psrf_key][iid],
                    "provence_context_snippet": cnli_compressed[prov_key][iid][:450],
                    "provence_scoperf_context_snippet": cnli_compressed[psrf_key][iid][:450],
                }
            )
            if len(case_studies) >= 6:
                break

    stage_c_vram = _peak_vram_mb()
    stage_c_sec = round(time.perf_counter() - t2, 2)
    judge.unload()
    print(f"Stage C done in {stage_c_sec}s | Peak VRAM: {stage_c_vram} MB | Rescued Case Studies: {len(case_studies)}")

    payload = {
        "hardware": {
            "gpu_name": gpu_name,
            "vram_limit_gb": 16,
            "stage_a_bge_peak_vram_mb": stage_a_vram,
            "stage_b_mi_provence_peak_vram_mb": stage_b_vram,
            "stage_c_qwen3_4b_peak_vram_mb": stage_c_vram,
            "stage_a_sec": stage_a_sec,
            "stage_b_sec": stage_b_sec,
            "stage_c_sec": stage_c_sec,
        },
        "models": {
            "embedder": "BAAI/bge-base-en-v1.5 (BF16)",
            "mi_scorer": "Qwen/Qwen2.5-0.5B (BF16)",
            "external_pruner": "naver/provence-reranker-debertav3-v1 (ICLR 2025, BF16)",
            "llm_judge": "Qwen/Qwen3-4B (BF16)",
        },
        "stage_a_legalbench_chunking": stage_a_chunking,
        "stage_a_legalbench_retrieval": stage_a_retrieval,
        "stage_b_sandbox_en_pareto": sb_pareto,
        "stage_b_legalbench_compression_r045": lbrag_comp_rows,
        "stage_c_contractnli_pfr_audit": stage_c_pfr,
        "case_studies": case_studies,
    }

    out_path = _REPO_ROOT / "outputs" / "week2_week3_gpu_rtx5080_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete Week 2 & 3 GPU results to: {out_path}")
    return payload


if __name__ == "__main__":
    run_all()
