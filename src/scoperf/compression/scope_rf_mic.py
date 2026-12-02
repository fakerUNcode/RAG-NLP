"""Topic 2: ScopeRF-MIC — Scope-Preserving Receptive-Field Mutual Information Compressor.

Can operate either:
  1. Standalone with any ConditionalEntropyScorer (Qwen2.5-0.5B or offline N-gram LM), OR
  2. As an orthogonal, training-free Scope-Closure decoding layer wrapping an external
     neural pruner (such as Provence ICLR 2025)!
"""

from __future__ import annotations

from typing import Sequence

from scoperf.backends.base import ConditionalEntropyScorer, SentencePrunerScorer
from scoperf.models import Chunk

from .baselines import BaseCompressor, CandidateUnit, extract_candidate_units


class ScopeRFMICompressor(BaseCompressor):
    """Scope-Preserving Receptive-Field Compressor with Parent-Anchor & Proviso Closure."""

    def __init__(
        self,
        scorer: ConditionalEntropyScorer | None = None,
        external_pruner: SentencePrunerScorer | None = None,
        budget_ratio: float = 0.45,
        rf_joint_weight: float = 0.55,
        constraint_bonus: float = 0.18,
        proviso_bonus: float = 0.14,
        redundancy_penalty: float = 0.25,
        enforce_anchor_closure: bool = True,
        enforce_proviso_closure: bool = True,
        label: str | None = None,
    ):
        if scorer is None and external_pruner is None:
            raise ValueError("Provide either 'scorer' (ConditionalEntropyScorer) or 'external_pruner'.")
        self.scorer = scorer
        self.external_pruner = external_pruner
        self.budget_ratio = budget_ratio
        self.rf_joint_weight = rf_joint_weight
        self.constraint_bonus = constraint_bonus
        self.proviso_bonus = proviso_bonus
        self.redundancy_penalty = redundancy_penalty
        self.enforce_anchor_closure = enforce_anchor_closure
        self.enforce_proviso_closure = enforce_proviso_closure

        if label:
            self.name = label
        else:
            prefix = "Provence+ScopeRF" if external_pruner is not None else "ScopeRF-MIC"
            self.name = f"{prefix}(r={budget_ratio:.2f},par={enforce_anchor_closure},prov={enforce_proviso_closure})"

    def _compute_base_gains(self, query: str, candidates: list[CandidateUnit]) -> dict[int, float]:
        by_idx = {u.global_idx: u for u in candidates}
        gains: dict[int, float] = {}

        if self.external_pruner is not None:
            ext_scores = self.external_pruner.score_sentences(query, [u.text for u in candidates])
            for u, s in zip(candidates, ext_scores):
                score = float(s)
                if u.has_constraint and score > 0.05:
                    score += self.constraint_bonus
                if u.is_proviso and score > 0.05:
                    score += self.proviso_bonus
                gains[u.global_idx] = score
            return gains

        assert self.scorer is not None
        for u in candidates:
            mi_self = self.scorer.mutual_information(query, u.text)
            anchor_txt = ""
            if u.anchor_global_idx is not None and u.anchor_global_idx in by_idx:
                anchor_txt = by_idx[u.anchor_global_idx].text
            elif u.parent_text:
                anchor_txt = u.parent_text

            if anchor_txt and anchor_txt != u.text:
                mi_rf = self.scorer.mutual_information(query, f"{anchor_txt}\n{u.text}")
                score = (1.0 - self.rf_joint_weight) * mi_self + self.rf_joint_weight * mi_rf
            else:
                score = mi_self

            if u.has_constraint and mi_self > 0.02:
                score += self.constraint_bonus
            if u.is_proviso and score > 0.05:
                score += self.proviso_bonus
            gains[u.global_idx] = score
        return gains

    def _closure_bundle(self, idx: int, by_idx: dict[int, CandidateUnit], selected: set[int]) -> list[int]:
        """Returns the atomic closure set required to keep unit `idx` legally/structurally sound."""
        u = by_idx[idx]
        bundle: list[int] = [idx]

        # 1. Parent-header scope closure (eliminates orphan clauses)
        if (
            self.enforce_anchor_closure
            and u.anchor_global_idx is not None
            and u.anchor_global_idx in by_idx
            and u.anchor_global_idx not in selected
            and u.anchor_global_idx not in bundle
        ):
            bundle.append(u.anchor_global_idx)

        # 2. Bidirectional proviso/exception scope closure (eliminates Silent Scope-Breaking!)
        if self.enforce_proviso_closure:
            # If selecting a main operative clause, pull its bound provisos/exceptions
            for p_idx in u.proviso_global_indices:
                if p_idx in by_idx and p_idx not in selected and p_idx not in bundle:
                    bundle.append(p_idx)
            # If selecting a proviso clause, pull its governed main clause
            if (
                u.governed_main_idx is not None
                and u.governed_main_idx in by_idx
                and u.governed_main_idx not in selected
                and u.governed_main_idx not in bundle
            ):
                bundle.append(u.governed_main_idx)

        return bundle

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        if not raw_text:
            return ""
        budget_chars = max(80, int(len(raw_text) * self.budget_ratio))
        candidates = extract_candidate_units(chunks)
        if not candidates:
            return raw_text

        by_idx = {u.global_idx: u for u in candidates}
        base_gains = self._compute_base_gains(query, candidates)

        selected: set[int] = set()
        selected_tokens: set[str] = set()
        used_chars = 0
        remaining = set(by_idx.keys())

        while remaining:
            best_idx: int | None = None
            best_bundle: list[int] = []
            best_utility = -1e9

            for idx in remaining:
                bundle = self._closure_bundle(idx, by_idx, selected)
                bundle_chars = sum(len(by_idx[b].text) + 1 for b in bundle)
                if selected and used_chars + bundle_chars > budget_chars:
                    # Graceful fallback: if full proviso+parent bundle exceeds remaining budget,
                    # allow selecting with parent-only closure only if single unit alone fits.
                    if len(bundle) > 2:
                        trimmed = [idx]
                        u_anchor = by_idx[idx].anchor_global_idx
                        if (
                            self.enforce_anchor_closure
                            and u_anchor is not None
                            and u_anchor not in selected
                            and u_anchor in by_idx
                        ):
                            trimmed.append(u_anchor)
                        trimmed_chars = sum(len(by_idx[b].text) + 1 for b in trimmed)
                        if used_chars + trimmed_chars > budget_chars:
                            continue
                        bundle = trimmed
                        bundle_chars = trimmed_chars
                    else:
                        continue

                u = by_idx[idx]
                overlap = (
                    len(u.tokens & selected_tokens) / max(len(u.tokens), 1)
                    if (selected_tokens and u.tokens)
                    else 0.0
                )
                gain = base_gains[idx]
                utility = (gain - self.redundancy_penalty * overlap) / max(len(u.text) ** 0.15, 1.0)
                if utility > best_utility:
                    best_utility = utility
                    best_idx = idx
                    best_bundle = bundle

            if best_idx is None:
                break

            for b in best_bundle:
                if b not in selected:
                    selected.add(b)
                    selected_tokens.update(by_idx[b].tokens)
                    used_chars += len(by_idx[b].text) + 1
                    remaining.discard(b)

        if not selected and candidates:
            top = max(candidates, key=lambda u: base_gains[u.global_idx])
            for b in self._closure_bundle(top.global_idx, by_idx, set()):
                selected.add(b)

        ordered = [u.text for u in candidates if u.global_idx in selected]
        return "\n".join(ordered)
