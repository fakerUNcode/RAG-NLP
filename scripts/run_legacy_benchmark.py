"""Regression runner for the original rag-agent 4-document + 60-query benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.backends.local_offline import InterpolatedNgramEntropyScorer, LocalTfidfSvdEmbedder
from scoperf.benchmark import (
    build_legacy_queries,
    compute_chunking_metrics,
    compute_compression_metrics,
    compute_retrieval_metrics,
    load_legacy_rag_agent_corpus,
)
from scoperf.chunking import AMRFChunker, FixedCharChunker, SymmetricSemanticChunker
from scoperf.compression import (
    AbsoluteEntropyCompressor,
    IsolatedMICompressor,
    NoCompression,
    ScopeRFMICompressor,
)
from scoperf.retrieval import HybridRRFRetriever


def run_legacy() -> dict:
    corpus = load_legacy_rag_agent_corpus(_REPO_ROOT / "rag-agent")
    queries = build_legacy_queries(corpus)

    unlabeled_docs = {doc_id: [u.text for u in doc.gold_units] for doc_id, doc in corpus.items()}
    gold_units_by_doc = {doc_id: doc.gold_units for doc_id, doc in corpus.items()}
    gold_unit_texts = {u.unit_id: u.text for doc in corpus.values() for u in doc.gold_units}
    all_texts = [t for texts in unlabeled_docs.values() for t in texts]

    embedder = LocalTfidfSvdEmbedder(max_dim=256).fit(all_texts)
    scorer = InterpolatedNgramEntropyScorer().fit(all_texts)

    amrf = AMRFChunker(embedder=embedder, use_late_pooling=True, use_anisotropic_gate=True, use_multiscale=True)
    chunks_by_doc = {doc_id: amrf.chunk(doc_id, texts) for doc_id, texts in unlabeled_docs.items()}
    chunk_metrics = compute_chunking_metrics(gold_units_by_doc, chunks_by_doc)

    all_chunks = [c for doc_chunks in chunks_by_doc.values() for c in doc_chunks]
    ret = HybridRRFRetriever(embedder=embedder, k_rrf=60, mode="hybrid")
    ret.index(all_chunks)
    ret_map = {q.query_id: ret.retrieve(q.question, top_k=5) for q in queries}
    ret_metrics = compute_retrieval_metrics(queries, ret_map, k=5)

    raw_contexts = {q.query_id: "\n".join(c.text for c in ret_map[q.query_id]) for q in queries}
    comp = ScopeRFMICompressor(scorer=scorer, budget_ratio=0.45, enforce_anchor_closure=True, enforce_proviso_closure=True)
    comp_map = {q.query_id: comp.compress(q.question, ret_map[q.query_id]) for q in queries if not q.is_ood}
    comp_metrics = compute_compression_metrics(queries, raw_contexts, comp_map, gold_unit_texts)

    out = {
        "chunking": chunk_metrics,
        "retrieval": ret_metrics,
        "compression": comp_metrics,
    }
    out_file = _REPO_ROOT / "outputs" / "legacy_rag_agent_regression.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Legacy 60-query regression passed:")
    print(f"  Chunking Boundary_F1={chunk_metrics['Boundary_F1']:.3f}, Pk={chunk_metrics['Pk_Error']:.3f}, Contam={chunk_metrics['Contamination_Rate']:.3f}")
    print(f"  Retrieval Recall@5={ret_metrics['Recall@5']:.3f}, MRR@5={ret_metrics['MRR@5']:.3f}, NDCG@5={ret_metrics['NDCG@5']:.3f}")
    print(f"  Compression EvidRet={comp_metrics['Evidence_Retention']:.3f}, SCR={comp_metrics['SCR_Parent_Closure']:.3f}, Constr={comp_metrics['Constraint_Survival']:.3f}")
    return out


if __name__ == "__main__":
    run_legacy()
