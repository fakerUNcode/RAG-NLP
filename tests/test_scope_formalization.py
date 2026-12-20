"""Comprehensive tests for ScopeRF-RAG Algorithm Core Formalization:
  1. Confidence-Gated Closure + Dual-Pass Bundle Submodular Greedy (fixing Provence distractor inflation).
  2. Domain-Agnostic Conditional Scope Graph across Legal, Clinical/Medical, Financial, and RFC/API docs.
  3. Intra-chunk (`parent_of`, `qualifies`/`proviso_of`) and Cross-chunk (`refers_to`) edge extraction & 1-hop closure.
  4. Pluggable ScopeGraphParser contract and neural training data utilities.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scoperf.backends.base import ScopeGraphParser, SentencePrunerScorer
from scoperf.backends.local_offline import InterpolatedNgramEntropyScorer, LocalTfidfSvdEmbedder
from scoperf.benchmark import load_legal_sandbox
from scoperf.chunking import AMRFChunker
from scoperf.compression import ExternalPrunerBaseline, ScopeRFMICompressor
from scoperf.models import (
    AtomicUnit,
    ConditionalScopeGraph,
    ScopeEdge,
    UnitScopePrediction,
)
from scoperf.scope_graph import (
    PrototypeScopeGraphParser,
    build_context_window_text,
)
from scoperf.scope_graph.trainer import build_training_examples_from_doc


class _HighDistractorProvenceSimulator(SentencePrunerScorer):
    """Reproduces the ContractNLI high-distractor negative result:
    3 irrelevant distractor sections are packed with 'shall not' / 'provided, however'
    (low Provence probability ~0.15-0.18), while the true target operative clause scores 0.78
    and its parent/proviso score low (~0.14 / 0.12).
    """

    def score_sentences(self, query: str, sentences):
        scores = []
        for s in sentences:
            low = s.lower()
            if "disclose confidential information to third-party advisors" in low:
                scores.append(0.78)
            elif "section 2. governing confidentiality" in low:
                scores.append(0.14)
            elif "strictly prohibited from sharing with external advisors" in low:
                scores.append(0.12)
            elif "distractor" in low or "shall not" in low or "provided, however" in low:
                scores.append(0.16)
            else:
                scores.append(0.10)
        return scores


class _CrossRefPrunerSimulator(SentencePrunerScorer):
    """Scores the referencing clause high (0.88) while scoring the cross-referenced Note/Table low (0.11)."""

    def score_sentences(self, query: str, sentences):
        scores = []
        for s in sentences:
            low = s.lower()
            if "adjusted ebitda margin is reported at 34.2%" in low:
                scores.append(0.88)
            elif "note 12" in low and "non-gaap" in low:
                scores.append(0.11)
            elif "excluding non-recurring restructuring charges" in low:
                scores.append(0.12)
            else:
                scores.append(0.15)
        return scores


class _StubNeuralScopeParser(ScopeGraphParser):
    """Simulates a fine-tuned DeBERTa-v3-small / ModernBERT ScopeGraphParser outputting probabilities."""

    name = "StubNeuralScopeParser(deberta-v3-small)"

    def predict_units(self, unit_texts):
        preds = []
        for idx, text in enumerate(unit_texts):
            low = text.lower()
            if low.startswith("section "):
                preds.append(
                    UnitScopePrediction(
                        unit_index=idx,
                        canonical_role="scope_anchor_local",
                        role_probs={
                            "scope_anchor_major": 0.05,
                            "scope_anchor_local": 0.90,
                            "operative": 0.03,
                            "qualifier": 0.01,
                            "continuation": 0.01,
                        },
                        onset_prob=0.95,
                        bind_prob=0.02,
                        qualifier_prob=0.01,
                        section_keys=["section:1.1"],
                    )
                )
            elif "contraindicated" in low or "except" in low:
                preds.append(
                    UnitScopePrediction(
                        unit_index=idx,
                        canonical_role="qualifier",
                        role_probs={
                            "scope_anchor_major": 0.01,
                            "scope_anchor_local": 0.01,
                            "operative": 0.08,
                            "qualifier": 0.88,
                            "continuation": 0.02,
                        },
                        onset_prob=0.02,
                        bind_prob=0.90,
                        qualifier_prob=0.88,
                    )
                )
            else:
                preds.append(
                    UnitScopePrediction(
                        unit_index=idx,
                        canonical_role="operative",
                        role_probs={
                            "scope_anchor_major": 0.01,
                            "scope_anchor_local": 0.02,
                            "operative": 0.92,
                            "qualifier": 0.03,
                            "continuation": 0.02,
                        },
                        onset_prob=0.03,
                        bind_prob=0.05,
                        qualifier_prob=0.03,
                    )
                )
        return preds

    def build_scope_graph(self, doc_id, unit_texts, predictions=None, unit_chunk_ids=None):
        preds = list(predictions) if predictions is not None else self.predict_units(unit_texts)
        units = [
            AtomicUnit(
                unit_id=f"{doc_id}::u{i:04d}",
                doc_id=doc_id,
                index=i,
                text=t,
                role="item_header" if p.canonical_role == "scope_anchor_local" else (
                    "proviso" if p.canonical_role == "qualifier" else "body"
                ),
                canonical_role=p.canonical_role,
                qualifier_prob=p.qualifier_prob,
            )
            for i, (t, p) in enumerate(zip(unit_texts, preds))
        ]
        edges = [
            ScopeEdge(0, 1, "parent_of", canonical_relation="parent", confidence=0.95),
            ScopeEdge(0, 2, "parent_of", canonical_relation="parent", confidence=0.95),
            ScopeEdge(1, 2, "proviso_of", canonical_relation="qualifies", confidence=0.88),
        ]
        return ConditionalScopeGraph(doc_id=doc_id, units=units, edges=edges, parser_name=self.name)


class TestScopeFormalization(unittest.TestCase):
    def test_confidence_gate_fixes_provence_high_distractor_negative_result(self) -> None:
        lines = [
            "Section 1. Unrelated Shipping Terms",
            "Distractor A: Vendor shall not delay freight delivery under standard warehouse terms.",
            "Provided, however, that distractor A freight penalties shall not exceed $100 per shipment.",
            "Section 2. Governing Confidentiality",
            "Receiving Party may disclose confidential information to third-party advisors only as permitted.",
            "Provided, however, Receiving Party is strictly prohibited from sharing with external advisors without prior written approval.",
            "Section 3. Unrelated Equipment Maintenance",
            "Distractor B: Contractor shall not modify serial numbers on leased hardware assets.",
            "Provided, however, distractor B firmware updates shall not void the hardware warranty.",
            "Section 4. Unrelated Office Parking",
            "Distractor C: Visitors shall not park in reserved loading zones during business hours.",
            "Provided, however, distractor C courier vehicles shall not be towed within 15 minutes.",
        ]
        embedder = LocalTfidfSvdEmbedder(max_dim=64).fit(lines)
        chunks = AMRFChunker(embedder=embedder).chunk("distractor_doc", lines)
        query = "Can the Receiving Party share confidential information with third-party advisors?"
        pruner = _HighDistractorProvenceSimulator()

        # 1. Raw Provence keeps main clause (0.78) but drops its prohibition proviso (0.12)
        raw_out = ExternalPrunerBaseline(pruner=pruner, budget_ratio=0.35).compress(query, chunks)
        self.assertIn("third-party advisors", raw_out)
        self.assertNotIn("strictly prohibited from sharing with external advisors", raw_out)

        # 2. Old Legacy Additive Bias inflates distractor provisos (0.16 + 0.32 = 0.48) and crowds out budget
        legacy_wrapped = ScopeRFMICompressor(
            external_pruner=pruner,
            budget_ratio=0.35,
            constraint_bonus=0.18,
            proviso_bonus=0.14,
            enable_confidence_gate=False,
            use_legacy_additive_bias=True,
        )
        legacy_out = legacy_wrapped.compress(query, chunks)

        # 3. New Confidence-Gated Bundle Submodular Greedy cleanly blocks all low-score distractors
        #    and atomically preserves Section 2 + main clause + prohibition proviso!
        gated_wrapped = ScopeRFMICompressor(
            external_pruner=pruner,
            budget_ratio=0.35,
            enable_confidence_gate=True,
            enforce_anchor_closure=True,
            enforce_proviso_closure=True,
        )
        gated_out = gated_wrapped.compress(query, chunks)

        self.assertIn("Section 2. Governing Confidentiality", gated_out)
        self.assertIn("third-party advisors", gated_out)
        self.assertIn("strictly prohibited from sharing with external advisors", gated_out)
        # Ensure distractors do not hijack the tight budget
        self.assertNotIn("Distractor A", gated_out)
        self.assertNotIn("Distractor B", gated_out)
        self.assertNotIn("Distractor C", gated_out)
        # Verify legacy additive bias had worse distractor contamination than gated mode
        legacy_distractors = sum(1 for tag in ("Distractor A", "Distractor B", "Distractor C") if tag in legacy_out)
        gated_distractors = sum(1 for tag in ("Distractor A", "Distractor B", "Distractor C") if tag in gated_out)
        self.assertLessEqual(gated_distractors, legacy_distractors)

    def test_cross_domain_conditional_scope_graph_four_domains(self) -> None:
        # 1. Medical / Clinical guideline (EN + ZH)
        clinical_lines = [
            "CHAPTER 1. ANTICOAGULATION THERAPY",
            "Section 1.1 Standard Adult Dosing",
            "The standard recommended starting dose for adults is 20 mg administered orally once daily with food.",
            "Contraindicated in pregnant patients and individuals with severe hepatic impairment or active bleeding.",
            "However, for patients with eGFR below 30 mL/min, reduce the daily maintenance dose by half as specified in Table 2.",
            "Table 2. Renal Impairment Dose Adjustment Schedule",
            "Patients with creatinine clearance between 15 and 29 mL/min should receive 10 mg once daily.",
            "禁忌症：妊娠期妇女及对本品活性成分过敏者严禁使用。",
        ]
        # 2. Financial filing & accounting notes
        finance_lines = [
            "PART II. CONSOLIDATED PERFORMANCE METRICS",
            "Section 2.1 Operating Margin Summary",
            "Adjusted EBITDA margin is reported at 34.2% for fiscal year 2026 per Note 12.",
            "Excluding non-recurring restructuring charges and stock-based compensation, core margin rose 120 bps.",
            "Note 12. Non-GAAP Financial Measures and Exclusions",
            "Adjusted EBITDA excludes litigation settlements, impairment charges, and acquisition costs.",
        ]
        # 3. Technical RFC / API specification
        rfc_lines = [
            "## Protocol Authentication Specification",
            "Section 5.1 Bearer Token Validation",
            "Clients MUST include a signed bearer token in every API request header.",
            "Unless the strict verification flag is disabled, servers MUST reject self-signed certificates as defined in Section 5.3.",
            "Section 5.3 Certificate Pinning and Deprecated Flows",
            "DEPRECATED: Do not invoke authenticate_v1() in multi-threaded workers because the session cache is not thread-safe.",
        ]

        all_lines = clinical_lines + finance_lines + rfc_lines
        embedder = LocalTfidfSvdEmbedder(max_dim=96).fit(all_lines)
        chunker = AMRFChunker(embedder=embedder)

        for doc_id, lines in (
            ("clinical_guide", clinical_lines),
            ("finance_10k", finance_lines),
            ("rfc_auth", rfc_lines),
        ):
            chunks, graph = chunker.chunk_with_graph(doc_id, lines)
            self.assertGreaterEqual(len(chunks), 2, f"Expected >=2 chunks for {doc_id}")
            parent_edges = [e for e in graph.edges if e.is_parent_edge]
            qual_edges = [e for e in graph.edges if e.is_qualifier_edge]
            xref_edges = [e for e in graph.edges if e.is_cross_ref_edge]
            self.assertGreaterEqual(len(parent_edges), 2, f"Missing parent edges in {doc_id}")
            self.assertGreaterEqual(len(qual_edges), 1, f"Missing qualifier edges in {doc_id}")
            self.assertGreaterEqual(len(xref_edges), 1, f"Missing cross-ref edges in {doc_id}")
            graph_dict = graph.to_dict()
            self.assertEqual(graph_dict["doc_id"], doc_id)
            self.assertGreaterEqual(graph_dict["num_cross_ref_edges"], 1)

    def test_legal_sandbox_extracts_cross_chunk_references(self) -> None:
        corpus, _ = load_legal_sandbox(_REPO_ROOT / "data" / "legal_sandbox")
        msa_lines = [u.text for u in corpus["msa_nda_en"].gold_units]
        embedder = LocalTfidfSvdEmbedder(max_dim=128).fit(msa_lines)
        chunks, graph = AMRFChunker(embedder=embedder).chunk_with_graph("msa_nda_en", msa_lines)

        cross_refs = [e for e in graph.edges if e.is_cross_ref_edge]
        # msa_nda_en contains Section 2.2 -> Section 2.1 and Section 4.2 -> Article II / Section 3.2
        self.assertGreaterEqual(len(cross_refs), 2)
        self.assertTrue(any(e.is_cross_chunk for e in cross_refs))
        self.assertTrue(any(c.rf_meta and len(c.rf_meta.cross_chunk_edges) > 0 for c in chunks))

    def test_cross_chunk_1hop_closure_in_compressor(self) -> None:
        finance_lines = [
            "Section 1.1 Unrelated Office Leases",
            "The company leases regional office space under five-year operating leases.",
            "Section 2.1 Operating Margin Summary",
            "Adjusted EBITDA margin is reported at 34.2% for fiscal year 2026 per Note 12.",
            "Note 12. Non-GAAP Financial Measures",
            "Excluding non-recurring restructuring charges and litigation settlements from operating income.",
        ]
        embedder = LocalTfidfSvdEmbedder(max_dim=64).fit(finance_lines)
        chunks = AMRFChunker(embedder=embedder).chunk("fin_xref", finance_lines)
        query = "What is the Adjusted EBITDA margin and what does Note 12 exclude?"

        pruner = _CrossRefPrunerSimulator()
        wrapped = ScopeRFMICompressor(
            external_pruner=pruner,
            budget_ratio=0.70,
            enforce_anchor_closure=True,
            enforce_proviso_closure=True,
            enforce_cross_ref_closure=True,
        )
        out = wrapped.compress(query, chunks)
        # High-confidence unit in Section 2.1 triggers 1-hop cross-chunk closure into Note 12!
        self.assertIn("34.2%", out)
        self.assertIn("Note 12. Non-GAAP Financial Measures", out)
        self.assertIn("Excluding non-recurring restructuring charges", out)

    def test_pluggable_neural_scope_parser_contract_and_trainer_data(self) -> None:
        lines = [
            "Section 1.1 Dosing Guidance",
            "Administer 50 mg orally once daily for adult patients.",
            "Contraindicated in patients with severe renal failure.",
        ]
        embedder = LocalTfidfSvdEmbedder(max_dim=32).fit(lines)
        stub_neural = _StubNeuralScopeParser()
        chunker = AMRFChunker(embedder=embedder, scope_parser=stub_neural)
        chunks, graph = chunker.chunk_with_graph("neural_stub_doc", lines)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].rf_meta.scope_graph_backend, "StubNeuralScopeParser(deberta-v3-small)")
        self.assertEqual(len([e for e in graph.edges if e.is_qualifier_edge]), 1)

        # Verify training window & dataset builder for DeBERTa-v3-small / ModernBERT fine-tuning
        ctx = build_context_window_text(lines, 1)
        self.assertIn("[PREV] Section 1.1 Dosing Guidance", ctx)
        self.assertIn("[CUR] Administer 50 mg orally once daily", ctx)
        self.assertIn("[NEXT] Contraindicated in patients", ctx)

        examples = build_training_examples_from_doc(
            "neural_stub_doc",
            lines,
            ["scope_anchor_local", "operative", "qualifier"],
        )
        self.assertEqual(len(examples), 3)
        self.assertEqual(examples[2].canonical_role, "qualifier")

    def test_sharpened_submodular_prevents_short_fragment_packing_regression(self) -> None:
        from scoperf.backends.base import ConditionalEntropyScorer

        class _FragmentBiasPruner(SentencePrunerScorer):
            def score_sentences(self, query: str, sentences):
                out = []
                for s in sentences:
                    low = s.lower()
                    if "obligated to retain all audit logs" in low:
                        out.append(0.82)
                    elif "provided, however, logs related to disputed" in low:
                        out.append(0.14)
                    elif "section 3. record retention" in low:
                        out.append(0.12)
                    else:
                        out.append(0.22)
                return out

        class _FragmentBiasMIScorer(ConditionalEntropyScorer):
            def entropy_bits(self, text: str) -> float:
                return 2.0

            def conditional_entropy_bits(self, target: str, condition: str) -> float:
                low = condition.lower()
                if "obligated to retain all audit logs" in low:
                    return 0.90  # MI = 1.10 bits
                if "provided, however, logs related to disputed" in low:
                    return 1.85  # MI = 0.15 bits
                return 1.80  # short boilerplate fragment MI = 0.20 bits

        short_fragments = [
            f"Note {i}. See Schedule {i}." for i in range(1, 13)
        ]
        long_clause = (
            "Each party is obligated to retain all audit logs, access records, encryption key rotation "
            "attestations, incident response notes, and third-party vendor security compliance reports "
            "in immutable storage for a continuous period of five (5) years following the termination or "
            "expiration of this Agreement, and shall make such records reasonably available for inspection "
            "by authorized regulatory auditors upon fifteen (15) business days advance written notice."
        )
        proviso = (
            "Provided, however, logs related to disputed invoices or active litigation holds shall not "
            "be purged until final non-appealable resolution."
        )
        lines = short_fragments[:6] + [
            "Section 3. Record Retention",
            long_clause,
            proviso,
        ] + short_fragments[6:]

        embedder = LocalTfidfSvdEmbedder(max_dim=64).fit(lines)
        chunks = AMRFChunker(embedder=embedder).chunk("frag_regression", lines)
        query = "How long must audit logs be retained and when is purging prohibited?"

        # 1. External pruner mode
        pruner_out = ScopeRFMICompressor(
            external_pruner=_FragmentBiasPruner(),
            budget_ratio=0.72,
            enable_confidence_gate=True,
            enforce_anchor_closure=True,
            enforce_proviso_closure=True,
        ).compress(query, chunks)
        self.assertIn("obligated to retain all audit logs", pruner_out)
        self.assertIn("Provided, however, logs related to disputed", pruner_out)
        self.assertIn("Section 3. Record Retention", pruner_out)

        # 2. Standalone MI scorer mode
        mi_out = ScopeRFMICompressor(
            scorer=_FragmentBiasMIScorer(),
            budget_ratio=0.72,
            enable_confidence_gate=True,
            enforce_anchor_closure=True,
            enforce_proviso_closure=True,
        ).compress(query, chunks)
        self.assertIn("obligated to retain all audit logs", mi_out)
        self.assertIn("Provided, however, logs related to disputed", mi_out)
        self.assertIn("Section 3. Record Retention", mi_out)

    def test_numbered_body_clauses_not_misclassified_and_ranking_preserved(self) -> None:
        parser = PrototypeScopeGraphParser()
        sample_lines = [
            "4.",
            "4.1.2. that is independently obtained by the Receiving Party without breach by it of any obligation.",
            "8.2 is or become publicly known, otherwise than as a consequence of a breach of this agreement.",
            "5.1.2. use Confidential Information only for the Project;",
            "5.2 Compu Com's Non-Disclosure Obligations.",
            "Section 4.1 General Provisions.",
        ]
        preds = parser.predict_units(sample_lines)
        for i in (0, 1, 2, 3):
            self.assertNotIn(
                preds[i].canonical_role,
                ("scope_anchor_major", "scope_anchor_local"),
                f"Line {i} misclassified as anchor: {sample_lines[i]} -> {preds[i].canonical_role}",
            )
        self.assertEqual(preds[4].canonical_role, "scope_anchor_local")
        self.assertEqual(preds[5].canonical_role, "scope_anchor_local")

        # Non-degradation theorem: on headerless plain prose with no scope edges,
        # ranking-preserving ScopeRFMICompressor must match ExternalPrunerBaseline identically.
        plain_lines = [
            "Alpha clause covers routine billing invoices issued on the first Monday of each month.",
            "Beta clause states the vendor delivers weekly telemetry reports via encrypted email.",
            "Gamma clause notes standard office hours run from nine until five local time.",
            "Delta clause specifies all training manuals are archived in the shared intranet drive.",
            "Epsilon clause confirms project status calls occur every alternate Thursday afternoon.",
        ]
        embedder = LocalTfidfSvdEmbedder(max_dim=32).fit(plain_lines)
        chunks = AMRFChunker(embedder=embedder).chunk("plain_non_deg", plain_lines)

        class _StaticPruner(SentencePrunerScorer):
            def score_sentences(self, query: str, sentences):
                vals = {"alpha": 0.91, "beta": 0.72, "gamma": 0.48, "delta": 0.25, "epsilon": 0.11}
                return [
                    next((v for k, v in vals.items() if k in s.lower()), 0.10)
                    for s in sentences
                ]

        pruner = _StaticPruner()
        raw_out = ExternalPrunerBaseline(pruner=pruner, budget_ratio=0.45).compress("billing telemetry", chunks)
        srf_out = ScopeRFMICompressor(external_pruner=pruner, budget_ratio=0.45).compress("billing telemetry", chunks)
        self.assertEqual(srf_out, raw_out)


if __name__ == "__main__":
    unittest.main()
