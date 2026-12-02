"""Regression unit tests verifying backward compatibility with the rag-agent 60-query benchmark."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.backends.local_offline import InterpolatedNgramEntropyScorer, LocalTfidfSvdEmbedder
from scoperf.benchmark import build_legacy_queries, load_legacy_rag_agent_corpus
from scoperf.chunking import AMRFChunker
from scoperf.compression import ScopeRFMICompressor


class TestLegacyRagAgentRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rag_agent_dir = _REPO_ROOT / "rag-agent"
        if not (rag_agent_dir / "P4_RAG项目案例" / "data" / "洗涤养护.txt").exists():
            raise unittest.SkipTest("rag-agent submodule not present in standalone checkout")
        cls.corpus = load_legacy_rag_agent_corpus(rag_agent_dir)
        cls.queries = build_legacy_queries(cls.corpus)
        all_texts = [u.text for doc in cls.corpus.values() for u in doc.gold_units]
        cls.embedder = LocalTfidfSvdEmbedder(max_dim=128).fit(all_texts)
        cls.scorer = InterpolatedNgramEntropyScorer().fit(all_texts)

    def test_60_queries_valid(self) -> None:
        self.assertEqual(len(self.queries), 60)
        self.assertEqual(sum(1 for q in self.queries if q.is_ood), 6)

    def test_amrf_and_scoperf_on_washing_care(self) -> None:
        wash_doc = self.corpus["washing_care"]
        chunks = AMRFChunker(embedder=self.embedder).chunk("washing_care", [u.text for u in wash_doc.gold_units])
        silk_chunks = [c for c in chunks if "真丝材质" in c.text or "冰丝材质" in c.text]
        q = "冰丝连衣裙清洗时浸泡不能超过几分钟？"
        comp = ScopeRFMICompressor(scorer=self.scorer, budget_ratio=0.40, enforce_anchor_closure=True)
        out = comp.compress(q, silk_chunks)
        self.assertIn("≤10分钟", out)
        self.assertIn("冰丝材质", out)


if __name__ == "__main__":
    unittest.main()
