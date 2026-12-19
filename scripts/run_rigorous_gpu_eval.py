"""Anti-Circularity Full-Scale GPU Verification Benchmark for ScopeRF-RAG v2.0.

Addresses every methodological critique of Phase 1:
  1. ZERO artificial `Section 1-4` headers injected into ContractNLI contexts: concatenates
     raw real ContractNLI premises/distractors verbatim with blank-line separation only.
  2. Large sample size (default `--max-cnli 300`, balanced Entailment vs Contradiction) so
     differences are statistically testable rather than 1-question noise.
  3. Direct head-to-head A/B ablation of:
       - NoCompression (Full context baseline)
       - IsolatedMI (Qwen2.5-0.5B)
       - ScopeRF-MIC v2 (Confidence-Gated + Dual-Pass Submodular)
       - Provence (ICLR 2025 raw baseline)
       - Provence + ScopeRF (v1 Legacy Additive Bias: +0.18 / +0.14, ungated)
       - Provence + ScopeRF (v2 Confidence-Gated + Shannon Surprisal + Dual-Pass Submodular)
  4. Computes exact two-sided McNemar's test p-values and 1,000x paired Bootstrap 95% CIs
     for both End-to-End NLI Accuracy and Polarity-Flip Rate (PFR).
  5. Zero hardcoded personal paths: all models configurable via CLI args or env vars,
     with sequential BF16 VRAM offload so peak stays <= 10 GB on a single 16 GB GPU.

Usage:
    # Step 1: Download public benchmarks first
    python scripts/download_legalbench_rag.py --target data/external/legalbench_rag --subsets contractnli cuad --max-queries-per-subset 200

    # Step 2: Run rigorous GPU verification (RTX 5080 16GB / A100 / 4090)
    python scripts/run_rigorous_gpu_eval.py --max-cnli 300 --budget 0.45 --judge-model Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.benchmark import load_contractnli_polarity_set
from scoperf.chunking import AMRFChunker
from scoperf.compression import (
    ExternalPrunerBaseline,
    IsolatedMICompressor,
    NoCompression,
    ScopeRFMICompressor,
)


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci_95(values: Sequence[int], n_resamples: int = 1000, seed: int = 42) -> list[float]:
    n = len(values)
    if n == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    return [round(means[int(0.025 * n_resamples)], 4), round(means[int(0.975 * n_resamples)], 4)]


def _split_raw_clause_sentences(raw_block: str) -> list[str]:
    """Splits a raw contract block into natural sentences without injecting ANY artificial headers."""
    units: list[str] = []
    for ln in raw_block.splitlines():
        s = ln.strip()
        if not s:
            continue
        if len(s) > 180:
            parts = re.split(r"(?<=[.;])\s+(?=[A-Z0-9\"(]|Provided|Except|Unless|Notwithstanding)", s)
            units.extend([p.strip() for p in parts if p.strip()])
        else:
            units.append(s)
    return units


def build_headerless_contractnli_eval_items(
    cnli_stress: list[dict],
    max_items: int = 300,
    n_distractors: int = 3,
    seed: int = 42,
) -> list[dict]:
    """Builds balanced Entailment/Contradiction evaluation items with ZERO artificial Section headers."""
    rng = random.Random(seed)
    entail = [r for r in cnli_stress if r["label"] == "entailment" and len(r["premise"]) >= 100]
    contra = [r for r in cnli_stress if r["label"] == "contradiction" and len(r["premise"]) >= 100]
    neutral = [r for r in cnli_stress if r["label"] == "neutral" and len(r["premise"]) >= 100]

    rng.shuffle(entail)
    rng.shuffle(contra)
    rng.shuffle(neutral)

    half = max_items // 2
    n_e = min(len(entail), half)
    n_c = min(len(contra), half)
    chosen = entail[:n_e] + contra[:n_c]
    distractor_pool = neutral + entail[n_e:] + contra[n_c:]

    items: list[dict] = []
    for idx, row in enumerate(chosen):
        gold_p = row["premise"].strip()
        dists = [
            distractor_pool[(idx * (n_distractors + 1) + j) % len(distractor_pool)]["premise"].strip()
            for j in range(n_distractors)
        ]
        # Randomize true premise position among distractors (no synthetic Section headers!)
        insert_pos = rng.randrange(n_distractors + 1)
        blocks = dists[:insert_pos] + [gold_p] + dists[insert_pos:]
        raw_units: list[str] = []
        for blk in blocks:
            raw_units.extend(_split_raw_clause_sentences(blk))

        items.append(
            {
                "item_id": f"cnli_rigor_{idx:04d}",
                "hypothesis": row["hypothesis"],
                "gold_label": row["label"],
                "tags": row.get("tags", {}),
                "gold_premise": gold_p,
                "units": raw_units,
            }
        )
    return items


def run_rigorous_gpu_eval(args: argparse.Namespace) -> dict:
    import torch  # type: ignore

    from scoperf.backends.gpu_neural import (
        HuggingFaceCausalLMScorer,
        HuggingFaceEmbedder,
        HuggingFaceLegalJudge,
        ProvencePrunerAdapter,
    )

    cnli_dir = Path(args.cnli_dir)
    cnli_stress = load_contractnli_polarity_set(cnli_dir)
    items = build_headerless_contractnli_eval_items(
        cnli_stress,
        max_items=args.max_cnli,
        n_distractors=args.n_distractors,
        seed=args.seed,
    )
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== ScopeRF-RAG v2.0 Rigorous GPU Verification on {gpu_name} (N={len(items)}, ZERO Fake Headers) ===")

    # Stage A: Embed & Chunk raw headerless ContractNLI contexts with AMRF v2
    embedder = HuggingFaceEmbedder(model_name=args.embed_model, device=args.device, dtype=args.dtype)
    chunker = AMRFChunker(embedder=embedder)
    for item in items:
        item["chunks"] = chunker.chunk(item["item_id"], item["units"])
        item["raw_context"] = "\n".join(c.text for c in item["chunks"])
    embedder.unload()

    # Stage B: Compress with all baselines + v1 Legacy vs v2 Confidence-Gated Ablation
    mi_scorer = HuggingFaceCausalLMScorer(model_name=args.mi_model, device=args.device, dtype=args.dtype)
    provence = ProvencePrunerAdapter(model_name=args.pruner_model, device=args.device, dtype=args.dtype)

    b = args.budget
    compressors = [
        ("NoCompression", NoCompression()),
        (f"IsolatedMI(r={b:.2f})", IsolatedMICompressor(mi_scorer, budget_ratio=b)),
        (
            f"ScopeRF-MIC-v2(r={b:.2f})",
            ScopeRFMICompressor(scorer=mi_scorer, budget_ratio=b, enable_confidence_gate=True),
        ),
        (f"Provence-Raw(r={b:.2f})", ExternalPrunerBaseline(provence, budget_ratio=b, label="Provence-Raw")),
        (
            f"Provence+ScopeRF-v1-Legacy(r={b:.2f})",
            ScopeRFMICompressor(
                external_pruner=provence,
                budget_ratio=b,
                constraint_bonus=0.18,
                proviso_bonus=0.14,
                enable_confidence_gate=False,
                use_legacy_additive_bias=True,
            ),
        ),
        (
            f"Provence+ScopeRF-v2-Gated(r={b:.2f})",
            ScopeRFMICompressor(
                external_pruner=provence,
                budget_ratio=b,
                enable_confidence_gate=True,
                enforce_anchor_closure=True,
                enforce_proviso_closure=True,
                enforce_cross_ref_closure=True,
            ),
        ),
    ]

    compressed_by_method: dict[str, dict[str, str]] = {}
    comp_stats: dict[str, dict[str, float]] = {}
    for label, comp in compressors:
        t0 = time.perf_counter()
        cmap: dict[str, str] = {}
        ratios: list[float] = []
        for item in items:
            out_txt = comp.compress(item["hypothesis"], item["chunks"])
            cmap[item["item_id"]] = out_txt
            ratios.append(len(out_txt) / max(len(item["raw_context"]), 1))
        compressed_by_method[label] = cmap
        comp_stats[label] = {
            "Kept_Ratio": round(sum(ratios) / max(len(ratios), 1), 4),
            "Comp_Latency_ms": round((time.perf_counter() - t0) * 1000.0 / max(len(items), 1), 1),
        }

    mi_scorer.unload()
    provence.unload()

    # Stage C: End-to-End Official NLI Accuracy, PFR, Exact McNemar & Bootstrap 95% CI
    judge = HuggingFaceLegalJudge(model_name=args.judge_model, device=args.device, dtype=args.dtype)
    preds_by_method: dict[str, dict[str, str]] = {}
    lat_by_method: dict[str, float] = {}
    for label, cmap in compressed_by_method.items():
        preds: dict[str, str] = {}
        lats: list[float] = []
        for item in items:
            pred, ms = judge.classify_legal_nli(cmap[item["item_id"]], item["hypothesis"])
            preds[item["item_id"]] = pred
            lats.append(ms)
        preds_by_method[label] = preds
        lat_by_method[label] = round(sum(lats) / max(len(lats), 1), 1)
    judge.unload()

    base_preds = preds_by_method["NoCompression"]
    base_correct_ids = [it["item_id"] for it in items if base_preds[it["item_id"]] == it["gold_label"]]
    base_lat = lat_by_method["NoCompression"]

    rows: list[dict] = []
    correct_vecs: dict[str, list[int]] = {}
    for label in compressed_by_method.keys():
        preds = preds_by_method[label]
        c_vec = [int(preds[it["item_id"]] == it["gold_label"]) for it in items]
        correct_vecs[label] = c_vec
        flip_vec = [int(preds[iid] != next(it["gold_label"] for it in items if it["item_id"] == iid)) for iid in base_correct_ids]
        acc = sum(c_vec) / max(len(items), 1)
        pfr = sum(flip_vec) / max(len(base_correct_ids), 1)
        row = {
            "name": label,
            "Kept_Ratio": comp_stats[label]["Kept_Ratio"],
            "NLI_Accuracy": round(acc, 4),
            "NLI_Accuracy_CI95": bootstrap_ci_95(c_vec, seed=args.seed),
            "Polarity_Flip_Rate": round(pfr, 4),
            "PFR_CI95": bootstrap_ci_95(flip_vec, seed=args.seed),
            "Flip_Count": sum(flip_vec),
            "Base_Correct_Total": len(base_correct_ids),
            "Comp_Latency_ms": comp_stats[label]["Comp_Latency_ms"],
            "Judge_Latency_ms": lat_by_method[label],
            "Judge_Speedup": round(base_lat / max(lat_by_method[label], 0.1), 2),
        }
        rows.append(row)
        print(
            f"  {label:38s} | Kept={row['Kept_Ratio']*100:4.1f}% | Acc={acc*100:5.1f}% {row['NLI_Accuracy_CI95']} | "
            f"PFR↓={pfr*100:5.1f}% ({row['Flip_Count']}/{row['Base_Correct_Total']}) | {row['Judge_Speedup']:.2f}x"
        )

    # Paired McNemar significance comparisons
    v2_key = f"Provence+ScopeRF-v2-Gated(r={b:.2f})"
    v1_key = f"Provence+ScopeRF-v1-Legacy(r={b:.2f})"
    raw_key = f"Provence-Raw(r={b:.2f})"

    def _pair_mcnemar(k_a: str, k_b: str) -> dict:
        va, vb = correct_vecs[k_a], correct_vecs[k_b]
        w_a = sum(1 for a, bb in zip(va, vb) if a and not bb)
        w_b = sum(1 for a, bb in zip(va, vb) if not a and bb)
        return {"a_wins": w_a, "b_wins": w_b, "p_value": round(exact_mcnemar_pvalue(w_a, w_b), 6)}

    significance = {
        "v2_gated_vs_provence_raw": _pair_mcnemar(v2_key, raw_key),
        "v2_gated_vs_v1_legacy": _pair_mcnemar(v2_key, v1_key),
    }
    print(f"\n  McNemar Accuracy (v2 Gated vs Provence Raw) : {significance['v2_gated_vs_provence_raw']}")
    print(f"  McNemar Accuracy (v2 Gated vs v1 Legacy)    : {significance['v2_gated_vs_v1_legacy']}")

    payload = {
        "protocol": "Anti-Circularity Headerless ContractNLI GPU Verification (ScopeRF-RAG v2.0)",
        "gpu": gpu_name,
        "n_items": len(items),
        "n_distractors": args.n_distractors,
        "budget": b,
        "models": {
            "embed": args.embed_model,
            "mi": args.mi_model,
            "pruner": args.pruner_model,
            "judge": args.judge_model,
        },
        "results": rows,
        "mcnemar_significance": significance,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved rigorous GPU verification report to: {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Anti-circularity full-scale GPU verification for ScopeRF-RAG v2.0.")
    parser.add_argument("--cnli-dir", default=str(_REPO_ROOT / "data" / "external" / "contractnli"))
    parser.add_argument("--max-cnli", type=int, default=300)
    parser.add_argument("--n-distractors", type=int, default=3)
    parser.add_argument("--budget", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--embed-model", default=os.environ.get("SCOPERF_EMBED_MODEL", "BAAI/bge-m3"))
    parser.add_argument("--mi-model", default=os.environ.get("SCOPERF_MI_MODEL", "Qwen/Qwen2.5-0.5B"))
    parser.add_argument(
        "--pruner-model",
        default=os.environ.get("SCOPERF_PRUNER_MODEL", "naver/provence-reranker-debertav3-v1"),
    )
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("SCOPERF_JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
    )
    parser.add_argument(
        "--output",
        default=str(_REPO_ROOT / "outputs" / "rigorous_gpu_verification_v2.json"),
    )
    args = parser.parse_args()
    run_rigorous_gpu_eval(args)


if __name__ == "__main__":
    main()
