"""Unit tests for ScopeRF-RAG Legal Contract & Compliance Prototype."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.backends.base import SentencePrunerScorer
from scoperf.backends.local_offline import InterpolatedNgramEntropyScorer, LocalTfidfSvdEmbedder
from scoperf.benchmark import (
    compute_pk_and_windowdiff,
    load_contractnli_polarity_set,
    load_legal_sandbox,
    load_legalbench_rag_subset,
)
from scoperf.chunking import AMRFChunker
from scoperf.compression import ExternalPrunerBaseline, ScopeRFMICompressor


class _MockScopeBlindPruner(SentencePrunerScorer):
    """Simulates a strong neural pruner (like Provence) that scores main clauses and
    lexically similar distractors high while scoring parent headers and provisos low."""

    def score_sentences(self, query: str, sentences):
        scores = []
        for s in sentences:
            low = s.lower()
            if "terminate this agreement for convenience" in low and "provided, however" not in low:
                scores.append(0.95)
            elif "liability" in low or "consequential damages" in low:
                scores.append(0.65)
            elif "section 4.1" in low:
                scores.append(0.15)
            elif "provided, however" in low:
                scores.append(0.12)
            else:
                scores.append(0.10)
        return scores


class TestLegalScopeRFFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus, cls.queries = load_legal_sandbox(_REPO_ROOT / "data" / "legal_sandbox")
        all_texts = [u.text for doc in cls.corpus.values() for u in doc.gold_units]
        cls.embedder = LocalTfidfSvdEmbedder(max_dim=128).fit(all_texts)
        cls.scorer = InterpolatedNgramEntropyScorer().fit(all_texts)

    def test_legal_sandbox_integrity(self) -> None:
        self.assertEqual(len(self.corpus), 2)
        self.assertEqual(len(self.queries), 24)
        self.assertEqual(sum(1 for q in self.queries if q.is_ood), 3)
        for q in self.queries:
            if not q.is_ood:
                self.assertTrue(len(q.gold_unit_ids) >= 1)

    def test_amrf_extracts_legal_proviso_scope_edges(self) -> None:
        chunker = AMRFChunker(embedder=self.embedder)
        for doc_id, doc in self.corpus.items():
            raw_texts = [u.text for u in doc.gold_units]
            chunks = chunker.chunk(doc_id, raw_texts)
            covered = [idx for c in chunks for idx in c.unit_indices]
            self.assertEqual(covered, list(range(len(raw_texts))))
            proviso_edges = [
                e for c in chunks if c.rf_meta for e in c.rf_meta.scope_edges if e.relation == "proviso_of"
            ]
            self.assertGreaterEqual(len(proviso_edges), 5, f"Expected >=5 proviso edges in {doc_id}")

    def test_scoperf_fixes_silent_scope_breaking_on_external_pruner(self) -> None:
        msa_doc = self.corpus["msa_nda_en"]
        chunks = AMRFChunker(embedder=self.embedder).chunk("msa_nda_en", [u.text for u in msa_doc.gold_units])
        sec41 = [c for c in chunks if "Section 4.1 Termination for Convenience." in c.text]
        sec51 = [c for c in chunks if "Section 5.1 General Liability Cap." in c.text]
        target_chunks = sec41 + sec51

        q = "Can a Party terminate for convenience in month 6 by giving 60 calendar days written notice?"
        mock_pruner = _MockScopeBlindPruner()

        raw_pruner = ExternalPrunerBaseline(pruner=mock_pruner, budget_ratio=0.45)
        raw_out = raw_pruner.compress(q, target_chunks)
        # Raw pruner keeps main clause but drops the Lock-in Period proviso -> Silent Scope-Breaking!
        self.assertIn("60 calendar days", raw_out)
        self.assertNotIn("Initial Lock-in Period", raw_out)

        wrapped = ScopeRFMICompressor(
            external_pruner=mock_pruner,
            budget_ratio=0.55,
            enforce_anchor_closure=True,
            enforce_proviso_closure=True,
        )
        safe_out = wrapped.compress(q, target_chunks)
        # ScopeRF closure atomically rescues BOTH parent header AND Lock-in Period proviso!
        self.assertIn("Section 4.1 Termination for Convenience.", safe_out)
        self.assertIn("60 calendar days", safe_out)
        self.assertIn("Initial Lock-in Period", safe_out)

    def test_pk_and_windowdiff_zero_for_exact_match(self) -> None:
        pk, wd = compute_pk_and_windowdiff(16, {3, 7, 11}, {3, 7, 11})
        self.assertEqual(pk, 0.0)
        self.assertEqual(wd, 0.0)

    def test_legalbench_rag_and_contractnli_loaders_when_present(self) -> None:
        lbrag_dir = _REPO_ROOT / "data" / "external" / "legalbench_rag"
        cnli_dir = _REPO_ROOT / "data" / "external" / "contractnli"
        if not (lbrag_dir / "benchmarks").exists():
            self.skipTest("LegalBench-RAG not downloaded locally")
        corpus, queries = load_legalbench_rag_subset(lbrag_dir, subsets=["contractnli", "cuad"], max_queries=40)
        self.assertGreaterEqual(len(corpus), 2)
        self.assertGreaterEqual(len(queries), 20)
        if (cnli_dir / "scope_stress_test.json").exists():
            stress = load_contractnli_polarity_set(cnli_dir)
            self.assertGreater(len(stress), 100)
            self.assertIn("label", stress[0])


if __name__ == "__main__":
    unittest.main()
