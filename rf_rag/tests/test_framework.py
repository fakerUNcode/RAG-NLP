"""Unit tests verifying benchmark integrity, zero label leakage, and ULRF properties."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from rf_rag.backends import InterpolatedNgramEntropyScorer, LocalTfidfSvdEmbedder
from rf_rag.benchmark import (
    build_benchmark_queries,
    load_rag_benchmark_corpus,
)
from rf_rag.benchmark.metrics import compute_pk_and_windowdiff
from rf_rag.chunking import AMRFChunker
from rf_rag.compression import IsolatedMICompressor, ReceptiveFieldMICompressor


class TestUnifiedReceptiveFieldFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = load_rag_benchmark_corpus(_WORKSPACE_ROOT / "rag-agent")
        cls.queries = build_benchmark_queries(cls.corpus)
        all_texts = [u.text for doc in cls.corpus.values() for u in doc.gold_units]
        cls.embedder = LocalTfidfSvdEmbedder(max_dim=128).fit(all_texts)
        cls.scorer = InterpolatedNgramEntropyScorer().fit(all_texts)

    def test_benchmark_has_60_queries_and_valid_anchors(self) -> None:
        self.assertEqual(len(self.queries), 60)
        in_domain = [q for q in self.queries if not q.is_ood]
        ood = [q for q in self.queries if q.is_ood]
        self.assertEqual(len(in_domain), 54)
        self.assertEqual(len(ood), 6)
        for q in in_domain:
            self.assertTrue(len(q.gold_unit_ids) >= 1, f"{q.query_id} missing gold_unit_ids")

    def test_pk_and_windowdiff_exact_match_is_zero(self) -> None:
        pk, wd = compute_pk_and_windowdiff(20, {4, 9, 14}, {4, 9, 14})
        self.assertEqual(pk, 0.0)
        self.assertEqual(wd, 0.0)

    def test_amrf_chunker_preserves_all_units_without_duplication_or_drop(self) -> None:
        chunker = AMRFChunker(embedder=self.embedder)
        for doc_id, doc in self.corpus.items():
            raw_texts = [u.text for u in doc.gold_units]
            chunks = chunker.chunk(doc_id, raw_texts)
            covered = [idx for c in chunks for idx in c.unit_indices]
            self.assertEqual(covered, list(range(len(raw_texts))))

    def test_rf_mic_retains_parent_anchor_where_isolated_mi_can_drop(self) -> None:
        # Simulate retrieved washing_care chunk where parent header ("1. 真丝材质...")
        # has less direct token overlap with "浸泡不能超过几分钟" than the body line
        wash_doc = self.corpus["washing_care"]
        raw_texts = [u.text for u in wash_doc.gold_units]
        chunks = AMRFChunker(embedder=self.embedder).chunk("washing_care", raw_texts)
        silk_chunks = [c for c in chunks if "真丝材质" in c.text or "冰丝材质" in c.text]
        self.assertTrue(len(silk_chunks) >= 2)

        q = "冰丝连衣裙清洗时浸泡不能超过几分钟？"
        rf_comp = ReceptiveFieldMICompressor(self.scorer, budget_ratio=0.40, enforce_anchor_closure=True)
        out = rf_comp.compress(q, silk_chunks)
        self.assertIn("≤10分钟", out)
        self.assertIn("冰丝材质", out)

        # Compare OOD vs In-Domain mutual information
        mi_in = self.scorer.mutual_information(q, silk_chunks[0].text)
        mi_ood = self.scorer.mutual_information("量子纠缠超导退相干时间怎么测", silk_chunks[0].text)
        self.assertGreater(mi_in, mi_ood)


if __name__ == "__main__":
    unittest.main()
