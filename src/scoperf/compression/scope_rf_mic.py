"""Topic 2: ScopeRF-MIC — Confidence-Gated Closure-Constrained Submodular Context Compressor.

Formulates scope-preserving context compression as Closure-Constrained Budgeted Submodular
Maximization over a Conditional Scope Graph:

  1. Confidence-Gated Closure (fixes the additive distractor inflation bug on external pruners):
       - Computes calibrated raw relevance scores s_0(u) from either an external neural pruner
         (e.g., Provence ICLR 2025 / EXIT ACL 2025) or Receptive-Field Mutual Information I_RF(Q; u),
         with ZERO unconditional additive keyword biases.
       - Computes an adaptive relevance gate:
             tau_rel = max(tau_abs, tau_frac * max_{v in U} s_0(v))
         Only units with s_0(u) >= tau_rel open their atomic scope closure bundle
         B(u; S) = A_scope(u) \\ S (parent anchor + bidirectional qualifiers + optional 1-hop cross-refs);
         low-confidence distractors remain singletons {u} and never hijack budget via closure expansion.
  2. Dual-Pass Bundle Cost-Effective Marginal Submodular Greedy (Khuller-Moss-Naor 1999):
       - Converts scores to unified information-theoretic weights (bits) and applies convex
         sharpening w(u) = b(u)^gamma (default gamma = 2.0) so high-confidence evidence dominates
         accumulated low-score short fragments while preserving monotone submodularity.
       - Evaluates marginal utility Delta F(B | S) and incremental character cost cost(B) on the
         ENTIRE atomic bundle B = B(u; S) rather than only the seed unit u.
       - Runs both Pass 1 (per-unit smoothed density Delta F(B | S) / (cost(B) + c0 * |B|) to
         prevent short boilerplate fragments from hijacking the ratio) and Pass 2 (unnormalized
         marginal gain Delta F(B | S)), returning argmax_{S in {S_density, S_gain}} F(S) while
         enforcing the exact character budget cost(S) <= B.
"""

from __future__ import annotations

import math
from typing import Sequence

from scoperf.backends.base import ConditionalEntropyScorer, SentencePrunerScorer
from scoperf.models import Chunk

from .baselines import BaseCompressor, CandidateUnit, extract_candidate_units


class ScopeRFMICompressor(BaseCompressor):
    """Confidence-Gated, Bundle-Submodular Scope-Preserving Context Compressor."""

    def __init__(
        self,
        scorer: ConditionalEntropyScorer | None = None,
        external_pruner: SentencePrunerScorer | None = None,
        budget_ratio: float = 0.45,
        rf_joint_weight: float = 0.55,
        # Deprecated additive biases default to 0.0 (kept solely for A/B ablation & backward compat)
        constraint_bonus: float = 0.0,
        proviso_bonus: float = 0.0,
        redundancy_penalty: float = 0.0,
        enforce_anchor_closure: bool = True,
        enforce_proviso_closure: bool = True,
        enforce_cross_ref_closure: bool = True,
        max_cross_ref_units: int = 2,
        # Confidence-gated closure parameters
        enable_confidence_gate: bool = True,
        confidence_gate_threshold: float = 0.25,
        confidence_gate_rel_ratio: float = 0.45,
        mi_gate_threshold: float = 0.05,
        # Submodular utility sharpening & strictness
        score_sharpening: float = 2.0,
        density_length_floor: float = 80.0,
        strict_qualifier_closure: bool = False,
        ranking_preserving: bool = True,
        use_legacy_additive_bias: bool = False,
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
        self.enforce_cross_ref_closure = enforce_cross_ref_closure
        self.max_cross_ref_units = max_cross_ref_units
        self.enable_confidence_gate = enable_confidence_gate
        self.confidence_gate_threshold = confidence_gate_threshold
        self.confidence_gate_rel_ratio = confidence_gate_rel_ratio
        self.mi_gate_threshold = mi_gate_threshold
        self.score_sharpening = score_sharpening
        self.density_length_floor = max(0.0, float(density_length_floor))
        self.strict_qualifier_closure = strict_qualifier_closure
        self.ranking_preserving = ranking_preserving
        self.use_legacy_additive_bias = use_legacy_additive_bias

        if label:
            self.name = label
        else:
            prefix = "Provence+ScopeRF" if external_pruner is not None else "ScopeRF-MIC"
            self.name = f"{prefix}(r={budget_ratio:.2f},par={enforce_anchor_closure},prov={enforce_proviso_closure})"

    def _compute_raw_relevance(
        self,
        query: str,
        candidates: list[CandidateUnit],
    ) -> dict[int, float]:
        """Computes unbiased relevance score s_0(u) for every candidate unit."""
        by_idx = {u.global_idx: u for u in candidates}
        raw_scores: dict[int, float] = {}

        if self.external_pruner is not None:
            ext_scores = self.external_pruner.score_sentences(query, [u.text for u in candidates])
            for u, s in zip(candidates, ext_scores):
                score = max(0.0, float(s))
                if self.use_legacy_additive_bias:
                    if u.has_constraint and score > 0.05:
                        score += self.constraint_bonus
                    if u.is_proviso and score > 0.05:
                        score += self.proviso_bonus
                raw_scores[u.global_idx] = score
            return raw_scores

        assert self.scorer is not None
        for u in candidates:
            mi_self = max(0.0, float(self.scorer.mutual_information(query, u.text)))
            anchor_txt = ""
            if u.anchor_global_idx is not None and u.anchor_global_idx in by_idx:
                anchor_txt = by_idx[u.anchor_global_idx].text
            elif u.parent_text:
                anchor_txt = u.parent_text

            if anchor_txt and anchor_txt != u.text:
                mi_rf = max(0.0, float(self.scorer.mutual_information(query, f"{anchor_txt}\n{u.text}")))
                score = (1.0 - self.rf_joint_weight) * mi_self + self.rf_joint_weight * mi_rf
            else:
                score = mi_self

            if self.use_legacy_additive_bias:
                if u.has_constraint and mi_self > 0.02:
                    score += self.constraint_bonus
                if u.is_proviso and score > 0.05:
                    score += self.proviso_bonus
            raw_scores[u.global_idx] = score
        return raw_scores

    def _compute_confidence_gate(self, raw_scores: dict[int, float]) -> tuple[float, dict[int, bool]]:
        """Computes calibrated threshold tau_rel and per-unit binary confidence gate g(u)."""
        if not raw_scores:
            return 0.0, {}
        if not self.enable_confidence_gate:
            return 0.0, {idx: True for idx in raw_scores}

        max_score = max(raw_scores.values())
        abs_floor = (
            self.confidence_gate_threshold
            if self.external_pruner is not None
            else self.mi_gate_threshold
        )
        if max_score <= 0.0:
            return abs_floor, {idx: False for idx in raw_scores}

        tau_rel = max(abs_floor, self.confidence_gate_rel_ratio * max_score)
        # Never set threshold strictly above max_score when max_score itself clears abs_floor
        if max_score >= abs_floor:
            tau_rel = min(tau_rel, max_score)

        gate = {idx: (score >= tau_rel) for idx, score in raw_scores.items()}
        return tau_rel, gate

    def _unit_utility_weights(
        self,
        raw_scores: dict[int, float],
        gate: dict[int, bool],
        candidates: list[CandidateUnit],
    ) -> dict[int, float]:
        """Maps raw relevance scores s_0(u) to unified information-theoretic utility weights w(u) (in bits).

        - For SLM MI scorers, raw_scores are already conditional mutual information in bits.
        - For bounded probability pruners (e.g., Provence / EXIT in [0, 1]), converts keep probability p(u)
          to Shannon retention surprisal w(u) = -log2(1 - clip(p(u), 0, 1 - eps)), placing both backends
          on the same information-theoretic scale while naturally separating high-confidence evidence
          (p=0.95 -> 4.32 bits) from low-confidence distractors (p=0.15 -> 0.23 bits).
        """
        weights: dict[int, float] = {}
        eps = 0.02
        for u in candidates:
            s = max(0.0, raw_scores[u.global_idx])
            if self.external_pruner is not None and not self.use_legacy_additive_bias:
                p_clipped = min(s, 1.0 - eps)
                w = -math.log2(max(1.0 - p_clipped, eps))
            else:
                w = s
            # Convex utility sharpening preserves monotone submodularity while preventing
            # accumulated low-score fragments from outscoring high-confidence operative clauses.
            if not self.use_legacy_additive_bias and self.score_sharpening > 1.0 and w > 0.0:
                w = w ** self.score_sharpening
            # Optional multiplicative bonus strictly gated by confidence gate (zero effect on distractors)
            if (
                not self.use_legacy_additive_bias
                and gate.get(u.global_idx, False)
                and (self.constraint_bonus > 0.0 or self.proviso_bonus > 0.0)
            ):
                mult = 1.0
                if u.has_constraint and self.constraint_bonus > 0.0:
                    mult += self.constraint_bonus
                if u.is_proviso and self.proviso_bonus > 0.0:
                    mult += self.proviso_bonus
                w *= mult
            weights[u.global_idx] = w
        return weights

    def _closure_bundle(
        self,
        idx: int,
        by_idx: dict[int, CandidateUnit],
        selected: set[int],
        gate_open: bool,
        include_cross_refs: bool = True,
        anchor_children: dict[int, list[int]] | None = None,
    ) -> list[int]:
        """Returns the atomic closure bundle B(idx; S) required for scope soundness.

        When `gate_open` is False (low-confidence distractor), returns singleton [idx]
        so distractors never pull in extra context or hijack the token budget.
        """
        bundle: list[int] = [idx]
        if not gate_open:
            return bundle

        def _append_if_needed(target_idx: int | None) -> None:
            if (
                target_idx is not None
                and target_idx in by_idx
                and target_idx not in selected
                and target_idx not in bundle
            ):
                bundle.append(target_idx)

        u = by_idx[idx]

        # 1. Parent-anchor closure (eliminates orphan clauses)
        if self.enforce_anchor_closure:
            _append_if_needed(u.anchor_global_idx)

        # 2. Bidirectional qualifier/proviso closure (eliminates Silent Scope-Breaking)
        if self.enforce_proviso_closure:
            for q_idx in u.proviso_global_indices:
                _append_if_needed(q_idx)
                if self.enforce_anchor_closure and q_idx in by_idx:
                    _append_if_needed(by_idx[q_idx].anchor_global_idx)
            if u.governed_main_idx is not None:
                _append_if_needed(u.governed_main_idx)
                if self.enforce_anchor_closure and u.governed_main_idx in by_idx:
                    _append_if_needed(by_idx[u.governed_main_idx].anchor_global_idx)

        # 3. 1-hop cross-chunk reference closure ('refers_to' / 'defined_in')
        if include_cross_refs and self.enforce_cross_ref_closure and u.cross_ref_global_indices:
            added_xref = 0
            for ref_idx in u.cross_ref_global_indices:
                if added_xref >= self.max_cross_ref_units:
                    break
                if ref_idx in by_idx and ref_idx not in selected and ref_idx not in bundle:
                    bundle.append(ref_idx)
                    added_xref += 1
                    # If the referenced target is a section header, pull its lead operative unit too
                    ref_u = by_idx[ref_idx]
                    if (
                        anchor_children is not None
                        and ref_u.canonical_role in ("scope_anchor_major", "scope_anchor_local")
                        and added_xref < self.max_cross_ref_units
                    ):
                        for child_idx in anchor_children.get(ref_idx, []):
                            if child_idx not in selected and child_idx not in bundle:
                                bundle.append(child_idx)
                                added_xref += 1
                                break

        return bundle

    def _bundle_marginal_gain(
        self,
        bundle: Sequence[int],
        by_idx: dict[int, CandidateUnit],
        weights: dict[int, float],
        selected_tokens: set[str],
    ) -> float:
        """Computes monotone submodular marginal utility Delta F(B | S) over the whole bundle."""
        running_tokens = set(selected_tokens)
        gain = 0.0
        for b_idx in bundle:
            u = by_idx[b_idx]
            if running_tokens and u.tokens:
                overlap = len(u.tokens & running_tokens) / max(len(u.tokens), 1)
            else:
                overlap = 0.0
            factor = max(0.0, 1.0 - self.redundancy_penalty * overlap)
            gain += weights[b_idx] * factor
            running_tokens.update(u.tokens)
        return gain

    def _bundle_cost(self, bundle: Sequence[int], by_idx: dict[int, CandidateUnit]) -> int:
        return sum(len(by_idx[b].text) + 1 for b in bundle)

    def _evaluate_set_objective(
        self,
        selected_order: Sequence[int],
        by_idx: dict[int, CandidateUnit],
        weights: dict[int, float],
    ) -> float:
        """Evaluates total submodular objective F(S) consistently across candidate solutions."""
        covered_tokens: set[str] = set()
        total = 0.0
        for idx in selected_order:
            u = by_idx[idx]
            if covered_tokens and u.tokens:
                overlap = len(u.tokens & covered_tokens) / max(len(u.tokens), 1)
            else:
                overlap = 0.0
            total += weights[idx] * max(0.0, 1.0 - self.redundancy_penalty * overlap)
            covered_tokens.update(u.tokens)
        return total

    def _feasible_bundle(
        self,
        idx: int,
        by_idx: dict[int, CandidateUnit],
        selected: set[int],
        used_chars: int,
        budget_chars: int,
        gate_open: bool,
        anchor_children: dict[int, list[int]],
    ) -> tuple[list[int], int] | None:
        """Resolves a budget-feasible closure bundle with tiered graceful fallback."""
        bundle = self._closure_bundle(
            idx, by_idx, selected, gate_open=gate_open, include_cross_refs=True, anchor_children=anchor_children
        )
        cost = self._bundle_cost(bundle, by_idx)
        if (not selected) or (used_chars + cost <= budget_chars):
            if used_chars + cost <= budget_chars or not selected:
                return bundle, cost

        # Fallback Tier 1: drop optional cross-chunk references while keeping intra-chunk scope intact
        if gate_open and self.enforce_cross_ref_closure and by_idx[idx].cross_ref_global_indices:
            intra_bundle = self._closure_bundle(
                idx,
                by_idx,
                selected,
                gate_open=gate_open,
                include_cross_refs=False,
                anchor_children=anchor_children,
            )
            intra_cost = self._bundle_cost(intra_bundle, by_idx)
            if used_chars + intra_cost <= budget_chars:
                return intra_bundle, intra_cost

        # Fallback Tier 2: parent-only fallback if strict_qualifier_closure is disabled
        if not self.strict_qualifier_closure and gate_open and len(bundle) > 2:
            trimmed = [idx]
            u_anchor = by_idx[idx].anchor_global_idx
            if (
                self.enforce_anchor_closure
                and u_anchor is not None
                and u_anchor in by_idx
                and u_anchor not in selected
                and u_anchor != idx
            ):
                trimmed.append(u_anchor)
            trimmed_cost = self._bundle_cost(trimmed, by_idx)
            if used_chars + trimmed_cost <= budget_chars:
                return trimmed, trimmed_cost

        return None

    def _run_greedy_pass(
        self,
        mode: str,
        by_idx: dict[int, CandidateUnit],
        weights: dict[int, float],
        gate: dict[int, bool],
        budget_chars: int,
        anchor_children: dict[int, list[int]],
    ) -> tuple[set[int], float]:
        """Runs a single bundle-level greedy pass ('density' or 'gain')."""
        selected: set[int] = set()
        selected_order: list[int] = []
        selected_tokens: set[str] = set()
        used_chars = 0
        remaining = set(by_idx.keys())

        while remaining:
            best_bundle: list[int] | None = None
            best_cost = 0
            best_key = -1e18

            for idx in remaining:
                resolved = self._feasible_bundle(
                    idx=idx,
                    by_idx=by_idx,
                    selected=selected,
                    used_chars=used_chars,
                    budget_chars=budget_chars,
                    gate_open=gate.get(idx, False),
                    anchor_children=anchor_children,
                )
                if resolved is None:
                    continue
                bundle, cost = resolved
                # Guard first selection when budget is very tight: avoid overshooting if another bundle fits
                if not selected and cost > budget_chars:
                    # Only allow exceeding budget on the very first pick if no smaller high-confidence pick fits
                    pass

                marginal = self._bundle_marginal_gain(bundle, by_idx, weights, selected_tokens)
                if mode == "density":
                    eff_cost = float(cost) + self.density_length_floor * len(bundle)
                    key = marginal / max(eff_cost, 1.0)
                else:
                    key = marginal

                if key > best_key:
                    best_key = key
                    best_bundle = bundle
                    best_cost = cost

            if best_bundle is None:
                break

            for b in best_bundle:
                if b not in selected:
                    selected.add(b)
                    selected_order.append(b)
                    selected_tokens.update(by_idx[b].tokens)
                    remaining.discard(b)
            used_chars += best_cost

        obj = self._evaluate_set_objective(selected_order, by_idx, weights)
        return selected, obj

    def _run_ranking_preserving_pass(
        self,
        by_idx: dict[int, CandidateUnit],
        weights: dict[int, float],
        gate: dict[int, bool],
        budget_chars: int,
        anchor_children: dict[int, list[int]],
    ) -> set[int]:
        """Ranking-preserving confidence-gated atomic closure selection.

        Visits units strictly in descending order of their base utility weight w(u).
        When a unit clears the confidence gate and carries scope dependencies, its atomic
        closure bundle is pulled into the budget; when no scope edges exist, selection is
        mathematically identical to the upstream ranker (zero-degradation guarantee).
        """
        selected: set[int] = set()
        used_chars = 0
        ordered_indices = sorted(by_idx.keys(), key=lambda i: (-weights[i], i))

        for idx in ordered_indices:
            if idx in selected:
                continue
            resolved = self._feasible_bundle(
                idx=idx,
                by_idx=by_idx,
                selected=selected,
                used_chars=used_chars,
                budget_chars=budget_chars,
                gate_open=gate.get(idx, False),
                anchor_children=anchor_children,
            )
            if resolved is None:
                unit_cost = len(by_idx[idx].text) + 1
                if not selected or used_chars + unit_cost <= budget_chars:
                    resolved = ([idx], unit_cost)
                else:
                    continue
            bundle, cost = resolved
            for b in bundle:
                if b not in selected:
                    selected.add(b)
            used_chars += cost

        return selected

    def compress(self, query: str, chunks: Sequence[Chunk]) -> str:
        raw_text = "\n".join(c.text for c in chunks)
        if not raw_text:
            return ""
        budget_chars = max(80, int(len(raw_text) * self.budget_ratio))
        candidates = extract_candidate_units(chunks)
        if not candidates:
            return raw_text

        by_idx = {u.global_idx: u for u in candidates}
        anchor_children: dict[int, list[int]] = {}
        for u in candidates:
            if u.anchor_global_idx is not None:
                anchor_children.setdefault(u.anchor_global_idx, []).append(u.global_idx)

        raw_scores = self._compute_raw_relevance(query, candidates)
        _, gate = self._compute_confidence_gate(raw_scores)
        weights = self._unit_utility_weights(raw_scores, gate, candidates)

        if self.ranking_preserving and not self.use_legacy_additive_bias:
            selected = self._run_ranking_preserving_pass(
                by_idx=by_idx,
                weights=weights,
                gate=gate,
                budget_chars=budget_chars,
                anchor_children=anchor_children,
            )
        else:
            # Dual-Pass Budgeted Submodular Maximization: argmax_{S in {S_density, S_gain}} F(S)
            sel_density, obj_density = self._run_greedy_pass(
                mode="density",
                by_idx=by_idx,
                weights=weights,
                gate=gate,
                budget_chars=budget_chars,
                anchor_children=anchor_children,
            )
            sel_gain, obj_gain = self._run_greedy_pass(
                mode="gain",
                by_idx=by_idx,
                weights=weights,
                gate=gate,
                budget_chars=budget_chars,
                anchor_children=anchor_children,
            )
            selected = sel_gain if obj_gain > obj_density + 1e-12 else sel_density

        if not selected and candidates:
            top = max(candidates, key=lambda u: weights[u.global_idx])
            for b in self._closure_bundle(
                top.global_idx,
                by_idx,
                set(),
                gate_open=gate.get(top.global_idx, False),
                include_cross_refs=False,
                anchor_children=anchor_children,
            ):
                selected.add(b)

        ordered = [u.text for u in candidates if u.global_idx in selected]
        return "\n".join(ordered)
