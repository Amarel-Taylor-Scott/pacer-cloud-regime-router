"""Four-regime PACER adaptive compute router with hysteresis, spend brake, and R3 drift refresh."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.context_organizer import (
    ConsolidatedManifold,
    ContextRecord,
    DeterministicRetriever,
    LargeContextOrganizer,
    RetrievalOutcome,
)
from src.grid_runtime import NodeGrid, OperationCostLedger


@dataclass(frozen=True)
class RegimeProfile:
    """Declarative operational and modeled unit-cost profile for one PACER regime."""

    regime_id: str
    short_label: str
    display_name: str
    tier_index: int
    execution_kind: str
    cost_basis: str
    modeled_usd_per_1k_input_tokens: float
    modeled_usd_per_1k_output_tokens: float
    modeled_fixed_overhead_usd: float
    default_input_tokens: int
    default_output_tokens: int
    latency_budget_ms: float
    modeled_network_overhead_ms: float
    max_context_tokens: int
    summary: str

    def estimate_modeled_cost_usd(
        self,
        tokens_per_k: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> float:
        """Compute modeled USD cost for one invocation from declarative token rates."""
        in_tok = self.default_input_tokens if input_tokens is None else input_tokens
        out_tok = self.default_output_tokens if output_tokens is None else output_tokens
        in_cost = (float(in_tok) / tokens_per_k) * self.modeled_usd_per_1k_input_tokens
        out_cost = (float(out_tok) / tokens_per_k) * self.modeled_usd_per_1k_output_tokens
        return self.modeled_fixed_overhead_usd + in_cost + out_cost


@dataclass(frozen=True)
class RoutingDecision:
    """Complete trace of one routed query with measured CPU timing and modeled cloud cost."""

    query_id: str
    policy_id: str
    selected_regime_id: str
    regimes_executed: tuple[str, ...]
    router_state_before: str
    router_state_after: str
    r0_confidence_0_100: float
    final_confidence_0_100: float
    contention_0_100: float
    relevance_0_100: float
    reliability_0_100: float
    novelty_0_100: float
    matched_entities: tuple[str, ...]
    selected_record_ids: tuple[str, ...]
    active_revision_selected: bool
    multi_hop_covered: bool
    measured_local_cpu_ms: float
    modeled_network_ms: float
    total_effective_ms: float
    modeled_cost_usd: float
    budget_shed_applied: bool
    organizer_triggered: bool
    decision_reason: str


class AdaptiveRegimeRouter:
    """PACER 4-regime router enforcing declarative state transitions, hysteresis, and spend caps."""

    def __init__(
        self,
        grid: NodeGrid,
        policy_id: str,
        cell_overrides: dict[str, Any] | None = None,
        budget_ceiling_override_usd: float | None = None,
        allow_dynamic_r3_refresh: bool = False,
    ) -> None:
        self.grid = grid
        self.policy_id = policy_id
        self.cell = grid.resolve_cell(cell_overrides)
        self.math_cfg = grid.math_constants
        self.tuning = grid.router_tuning
        self.allow_dynamic_r3_refresh = allow_dynamic_r3_refresh

        self.profiles: dict[str, RegimeProfile] = {}
        for rid, spec in grid.regimes.items():
            self.profiles[rid] = RegimeProfile(
                regime_id=str(spec["regime_id"]),
                short_label=str(spec["short_label"]),
                display_name=str(spec["display_name"]),
                tier_index=int(spec["tier_index"]),
                execution_kind=str(spec["execution_kind"]),
                cost_basis=str(spec["cost_basis"]),
                modeled_usd_per_1k_input_tokens=float(spec["modeled_usd_per_1k_input_tokens"]),
                modeled_usd_per_1k_output_tokens=float(spec["modeled_usd_per_1k_output_tokens"]),
                modeled_fixed_overhead_usd=float(spec["modeled_fixed_overhead_usd"]),
                default_input_tokens=int(spec["default_input_tokens"]),
                default_output_tokens=int(spec["default_output_tokens"]),
                latency_budget_ms=float(spec["latency_budget_ms"]),
                modeled_network_overhead_ms=float(spec["modeled_network_overhead_ms"]),
                max_context_tokens=int(spec["max_context_tokens"]),
                summary=str(spec["summary"]),
            )

        ceiling = (
            float(self.cell["burst_budget_ceiling_usd"])
            if budget_ceiling_override_usd is None
            else float(budget_ceiling_override_usd)
        )
        self.cost_ledger = OperationCostLedger(
            budget_ceiling_usd=ceiling,
            reserve_ratio=float(self.cell["burst_reserve_ratio"]),
            decimal_places_usd=int(self.math_cfg["decimal_places_usd"]),
        )
        self.retriever = DeterministicRetriever(grid=grid)
        self.organizer = LargeContextOrganizer(grid=grid, cell=self.cell)

        # Declarative state machine initialized from settings_grid.json
        sm_cfg = grid.state_machine
        self._allowed_transitions: dict[str, set[str]] = {
            state: set(targets)
            for state, targets in sm_cfg["allowed_transitions"].items()
        }
        self.state: str = str(sm_cfg["initial_state"])
        self.state_transition_log: list[dict[str, str]] = []
        self._calm_streak: int = 0
        self._rolling_r0_confidences: list[float] = []
        self.organizer_refresh_count: int = 0
        self.organizer_measured_cpu_ms_total: float = 0.0
        self.organizer_modeled_cost_usd_total: float = 0.0

    def _transition_state(self, next_state: str, query_id: str, reason: str) -> None:
        """Apply a validated declarative state transition (fails closed on illegal moves)."""
        allowed = self._allowed_transitions.get(self.state, set())
        if next_state not in allowed:
            raise ValueError(
                f"Illegal router state transition {self.state} -> {next_state} on {query_id}"
            )
        if next_state != self.state:
            self.state_transition_log.append(
                {
                    "query_id": query_id,
                    "from_state": self.state,
                    "to_state": next_state,
                    "reason": reason,
                }
            )
            self.state = next_state

    def reset_budget_window(self, new_ceiling_usd: float | None = None) -> None:
        """Explicitly open a fresh budget accounting window and return to CALM_LOCAL."""
        ceiling = (
            float(self.cell["burst_budget_ceiling_usd"])
            if new_ceiling_usd is None
            else float(new_ceiling_usd)
        )
        self.cost_ledger = OperationCostLedger(
            budget_ceiling_usd=ceiling,
            reserve_ratio=float(self.cell["burst_reserve_ratio"]),
            decimal_places_usd=int(self.math_cfg["decimal_places_usd"]),
        )
        self._calm_streak = 0
        self._transition_state("CALM_LOCAL", "window_reset", "explicit_budget_window_reset")

    def estimate_regime_cost(self, regime_id: str, input_tokens: int | None = None) -> float:
        """Return modeled USD cost for one call to regime_id."""
        profile = self.profiles[regime_id]
        if (
            regime_id == "R3_LARGE_CONTEXT_ORGANIZER"
            and self.cell["organizer_backend_mode"] == "hierarchical_map_reduce_local"
        ):
            return 0.0
        return profile.estimate_modeled_cost_usd(
            tokens_per_k=float(self.math_cfg["tokens_per_k"]),
            input_tokens=input_tokens,
        )

    def maybe_trigger_organizer(
        self,
        query_id: str,
        records: list[ContextRecord],
        manifold: ConsolidatedManifold,
    ) -> tuple[ConsolidatedManifold, bool]:
        """Trigger periodic R3 consolidation when rolling local confidence indicates drift."""
        if not self.allow_dynamic_r3_refresh or manifold.is_organized:
            return manifold, False
        window_size = int(self.cell["organizer_drift_window_queries"])
        trigger_floor = float(self.cell["organizer_freshness_trigger_0_100"])
        if len(self._rolling_r0_confidences) < window_size:
            return manifold, False
        recent_slice = self._rolling_r0_confidences[-window_size:]
        mean_recent = sum(recent_slice) / float(len(recent_slice))
        if mean_recent >= trigger_floor:
            return manifold, False

        r3_cost = self.estimate_regime_cost(
            "R3_LARGE_CONTEXT_ORGANIZER",
            input_tokens=manifold.estimated_corpus_tokens,
        )
        if not self.cost_ledger.can_afford(r3_cost):
            self.cost_ledger.record_shed(
                query_id=query_id,
                requested_regime="R3_LARGE_CONTEXT_ORGANIZER",
                fallback_regime="R0_DETERMINISTIC_LOCAL",
                requested_cost_usd=r3_cost,
                reason="organizer_budget_ceiling_reached",
            )
            return manifold, False

        prev_state = self.state
        if prev_state != "BUDGET_SHED_CLOSED":
            self._transition_state("ORGANIZER_REFRESHING", query_id, "drift_below_freshness_trigger")
        new_manifold = self.organizer.consolidate(
            records=records,
            generation_id=manifold.generation_id + 1,
        )
        if r3_cost > 0.0:
            self.cost_ledger.commit_spend(
                query_id=query_id,
                regime_id="R3_LARGE_CONTEXT_ORGANIZER",
                modeled_cost_usd=r3_cost,
                measurement_kind="modeled_4m_cloud",
            )
        self.organizer_refresh_count += 1
        self.organizer_measured_cpu_ms_total += new_manifold.measured_organizer_cpu_ms
        self.organizer_modeled_cost_usd_total += r3_cost
        self._rolling_r0_confidences.clear()
        if self.state == "ORGANIZER_REFRESHING":
            next_state = (
                "BUDGET_CONSERVE" if self.cost_ledger.in_conservation_band() else "CALM_LOCAL"
            )
            self._transition_state(next_state, query_id, "organizer_refresh_complete")
        return new_manifold, True

    def route_query(
        self,
        query_id: str,
        query_text: str,
        manifold: ConsolidatedManifold,
        requires_multi_hop: bool = False,
        target_entities_hint: tuple[str, ...] = (),
        raw_records_for_refresh: list[ContextRecord] | None = None,
    ) -> tuple[RoutingDecision, ConsolidatedManifold]:
        """Route one query through the configured policy and return decision + active manifold."""
        state_before = self.state
        dec_ms = int(self.math_cfg["decimal_places_ms"])
        dec_usd = int(self.math_cfg["decimal_places_usd"])
        dec_score = int(self.math_cfg["decimal_places_score"])
        score_floor = float(self.math_cfg["score_floor"])

        usable_floor = float(self.cell["usable_confidence_floor_0_100"])
        r0_direct_floor = float(self.cell["r0_direct_confidence_floor_0_100"])
        hyst_margin = float(self.cell["hysteresis_margin_0_100"])
        cooldown_steps = int(self.cell["hysteresis_cooldown_steps"])
        contra_floor = float(self.tuning["contradiction_escalation_floor_0_100"])
        conserve_extra_drop = float(self.tuning["budget_conserve_extra_drop_0_100"])
        static_cut = float(self.tuning["static_threshold_confidence_0_100"])
        shed_penalty = float(self.tuning["shed_confidence_penalty_0_100"])

        # Always start with sub-millisecond deterministic R0 telemetry probe
        r0_outcome = self.retriever.execute_r0_local(
            query_text=query_text,
            manifold=manifold,
            requires_multi_hop=requires_multi_hop,
        )
        self._rolling_r0_confidences.append(r0_outcome.confidence_0_100)

        organizer_triggered = False
        active_manifold = manifold
        if (
            self.policy_id == "pacer_adaptive_4regime"
            and raw_records_for_refresh is not None
        ):
            active_manifold, organizer_triggered = self.maybe_trigger_organizer(
                query_id=query_id,
                records=raw_records_for_refresh,
                manifold=manifold,
            )
            if organizer_triggered:
                r0_outcome = self.retriever.execute_r0_local(
                    query_text=query_text,
                    manifold=active_manifold,
                    requires_multi_hop=requires_multi_hop,
                )

        regimes_executed: list[str] = ["R0_DETERMINISTIC_LOCAL"]
        total_cpu_ms = r0_outcome.measured_cpu_ms
        total_net_ms = self.profiles["R0_DETERMINISTIC_LOCAL"].modeled_network_overhead_ms
        total_cost_usd = 0.0
        final_outcome: RetrievalOutcome = r0_outcome
        budget_shed_applied = False
        reason = "r0_direct_sufficient"

        if self.policy_id == "always_local_r0":
            reason = "policy_always_local_r0"

        elif self.policy_id == "always_frontier_r2":
            r2_cost = self.estimate_regime_cost("R2_BURST_FRONTIER_REASONER")
            if self.cost_ledger.can_afford(r2_cost):
                r2_out = self.retriever.execute_r2_burst_verifier(
                    query_text=query_text,
                    manifold=active_manifold,
                    prior_outcome=r0_outcome,
                    target_entities_hint=target_entities_hint,
                    requires_multi_hop=requires_multi_hop,
                )
                self.cost_ledger.commit_spend(
                    query_id=query_id,
                    regime_id="R2_BURST_FRONTIER_REASONER",
                    modeled_cost_usd=r2_cost,
                    measurement_kind="modeled_frontier_cloud",
                )
                regimes_executed.append("R2_BURST_FRONTIER_REASONER")
                total_cpu_ms += r2_out.measured_cpu_ms
                total_net_ms += self.profiles["R2_BURST_FRONTIER_REASONER"].modeled_network_overhead_ms
                total_cost_usd += r2_cost
                final_outcome = r2_out
                reason = "policy_always_frontier_r2"
            else:
                budget_shed_applied = True
                self.cost_ledger.record_shed(
                    query_id=query_id,
                    requested_regime="R2_BURST_FRONTIER_REASONER",
                    fallback_regime="R0_DETERMINISTIC_LOCAL",
                    requested_cost_usd=r2_cost,
                    reason="always_frontier_budget_exhausted",
                )
                self._transition_state("BUDGET_SHED_CLOSED", query_id, "budget_ceiling_hit")
                reason = "budget_shed_to_r0"

        elif self.policy_id == "static_threshold":
            needs_r2 = (
                r0_outcome.confidence_0_100 < static_cut
                or r0_outcome.contention_0_100 >= contra_floor
                or (requires_multi_hop and not r0_outcome.multi_hop_covered)
            )
            if needs_r2:
                r2_cost = self.estimate_regime_cost("R2_BURST_FRONTIER_REASONER")
                if self.cost_ledger.can_afford(r2_cost):
                    r2_out = self.retriever.execute_r2_burst_verifier(
                        query_text=query_text,
                        manifold=active_manifold,
                        prior_outcome=r0_outcome,
                        target_entities_hint=target_entities_hint,
                        requires_multi_hop=requires_multi_hop,
                    )
                    self.cost_ledger.commit_spend(
                        query_id=query_id,
                        regime_id="R2_BURST_FRONTIER_REASONER",
                        modeled_cost_usd=r2_cost,
                        measurement_kind="modeled_frontier_cloud",
                    )
                    regimes_executed.append("R2_BURST_FRONTIER_REASONER")
                    total_cpu_ms += r2_out.measured_cpu_ms
                    total_net_ms += self.profiles["R2_BURST_FRONTIER_REASONER"].modeled_network_overhead_ms
                    total_cost_usd += r2_cost
                    final_outcome = r2_out
                    reason = "static_threshold_escalated_r2"
                else:
                    budget_shed_applied = True
                    self.cost_ledger.record_shed(
                        query_id=query_id,
                        requested_regime="R2_BURST_FRONTIER_REASONER",
                        fallback_regime="R0_DETERMINISTIC_LOCAL",
                        requested_cost_usd=r2_cost,
                        reason="static_threshold_budget_exhausted",
                    )
                    self._transition_state("BUDGET_SHED_CLOSED", query_id, "budget_ceiling_hit")
                    reason = "static_budget_shed_to_r0"
            else:
                reason = "static_threshold_stayed_r0"

        elif self.policy_id == "pacer_adaptive_4regime":
            # Step A: Determine if R0 alone clears the high-confidence direct bar
            r0_clear = (
                r0_outcome.confidence_0_100 >= r0_direct_floor
                and r0_outcome.contention_0_100 < contra_floor
                and r0_outcome.active_revision_selected
                and (not requires_multi_hop or r0_outcome.multi_hop_covered)
            )
            if r0_clear:
                self._update_calm_hysteresis(
                    confidence_0_100=r0_outcome.confidence_0_100,
                    usable_floor=usable_floor,
                    hyst_margin=hyst_margin,
                    cooldown_steps=cooldown_steps,
                    query_id=query_id,
                )
                reason = "pacer_r0_direct_high_confidence"
            else:
                # Step B: Escalate to ultra-low-cost R1 CPU Edge Micro-Worker first
                r1_cost = self.estimate_regime_cost("R1_CPU_EDGE_MICRO")
                if self.cost_ledger.can_afford(r1_cost):
                    r1_out = self.retriever.execute_r1_cpu_edge(
                        query_text=query_text,
                        manifold=active_manifold,
                        r0_outcome=r0_outcome,
                        requires_multi_hop=requires_multi_hop,
                    )
                    self.cost_ledger.commit_spend(
                        query_id=query_id,
                        regime_id="R1_CPU_EDGE_MICRO",
                        modeled_cost_usd=r1_cost,
                        measurement_kind="modeled_cpu_edge",
                    )
                    regimes_executed.append("R1_CPU_EDGE_MICRO")
                    total_cpu_ms += r1_out.measured_cpu_ms
                    total_net_ms += self.profiles["R1_CPU_EDGE_MICRO"].modeled_network_overhead_ms
                    total_cost_usd += r1_cost
                    final_outcome = r1_out
                else:
                    budget_shed_applied = True
                    self.cost_ledger.record_shed(
                        query_id=query_id,
                        requested_regime="R1_CPU_EDGE_MICRO",
                        fallback_regime="R0_DETERMINISTIC_LOCAL",
                        requested_cost_usd=r1_cost,
                        reason="r1_budget_exhausted",
                    )
                    self._transition_state("BUDGET_SHED_CLOSED", query_id, "r1_budget_exhausted")
                    reason = "pacer_budget_shed_to_r0"

                # Step C: Hysteresis-governed selective escalation to R2 Burst Frontier Reasoner
                effective_r2_floor = usable_floor
                if self.state == "ELEVATED_BURST":
                    effective_r2_floor = usable_floor + hyst_margin
                elif self.state == "BUDGET_CONSERVE":
                    effective_r2_floor = max(score_floor, usable_floor - conserve_extra_drop)

                r1_needs_r2 = (
                    final_outcome.confidence_0_100 < effective_r2_floor
                    or (requires_multi_hop and not final_outcome.multi_hop_covered)
                    or (not final_outcome.active_revision_selected)
                )

                if r1_needs_r2 and not budget_shed_applied:
                    r2_cost = self.estimate_regime_cost("R2_BURST_FRONTIER_REASONER")
                    if self.state != "BUDGET_SHED_CLOSED" and self.cost_ledger.can_afford(r2_cost):
                        if self.cost_ledger.in_conservation_band():
                            self._transition_state(
                                "BUDGET_CONSERVE", query_id, "entered_budget_reserve_band"
                            )
                        elif self.state == "CALM_LOCAL":
                            self._transition_state(
                                "ELEVATED_BURST", query_id, "confidence_below_usable_floor"
                            )
                        self._calm_streak = 0
                        r2_out = self.retriever.execute_r2_burst_verifier(
                            query_text=query_text,
                            manifold=active_manifold,
                            prior_outcome=final_outcome,
                            target_entities_hint=target_entities_hint,
                            requires_multi_hop=requires_multi_hop,
                        )
                        self.cost_ledger.commit_spend(
                            query_id=query_id,
                            regime_id="R2_BURST_FRONTIER_REASONER",
                            modeled_cost_usd=r2_cost,
                            measurement_kind="modeled_frontier_cloud",
                        )
                        regimes_executed.append("R2_BURST_FRONTIER_REASONER")
                        total_cpu_ms += r2_out.measured_cpu_ms
                        total_net_ms += self.profiles["R2_BURST_FRONTIER_REASONER"].modeled_network_overhead_ms
                        total_cost_usd += r2_cost
                        final_outcome = r2_out
                        reason = "pacer_selective_r2_burst"
                        if self.cost_ledger.in_conservation_band() and self.state != "BUDGET_CONSERVE":
                            self._transition_state(
                                "BUDGET_CONSERVE", query_id, "post_r2_reserve_band_entered"
                            )
                    else:
                        budget_shed_applied = True
                        fallback = regimes_executed[-1]
                        self.cost_ledger.record_shed(
                            query_id=query_id,
                            requested_regime="R2_BURST_FRONTIER_REASONER",
                            fallback_regime=fallback,
                            requested_cost_usd=r2_cost,
                            reason="hard_spend_ceiling_circuit_breaker",
                        )
                        self._transition_state(
                            "BUDGET_SHED_CLOSED", query_id, "hard_spend_ceiling_tripped"
                        )
                        reason = "pacer_r2_shed_to_r1_by_spend_brake"
                elif not budget_shed_applied:
                    self._update_calm_hysteresis(
                        confidence_0_100=final_outcome.confidence_0_100,
                        usable_floor=usable_floor,
                        hyst_margin=hyst_margin,
                        cooldown_steps=cooldown_steps,
                        query_id=query_id,
                    )
                    reason = "pacer_r1_edge_resolved_without_r2"
        else:
            raise ValueError(f"Unsupported routing policy_id: {self.policy_id}")

        final_conf = final_outcome.confidence_0_100
        if budget_shed_applied:
            final_conf = round(max(score_floor, final_conf - shed_penalty), dec_score)

        decision = RoutingDecision(
            query_id=query_id,
            policy_id=self.policy_id,
            selected_regime_id=regimes_executed[-1],
            regimes_executed=tuple(regimes_executed),
            router_state_before=state_before,
            router_state_after=self.state,
            r0_confidence_0_100=r0_outcome.confidence_0_100,
            final_confidence_0_100=final_conf,
            contention_0_100=final_outcome.contention_0_100,
            relevance_0_100=final_outcome.relevance_0_100,
            reliability_0_100=final_outcome.reliability_0_100,
            novelty_0_100=final_outcome.novelty_0_100,
            matched_entities=final_outcome.matched_entities,
            selected_record_ids=final_outcome.selected_record_ids,
            active_revision_selected=final_outcome.active_revision_selected,
            multi_hop_covered=final_outcome.multi_hop_covered,
            measured_local_cpu_ms=round(total_cpu_ms, dec_ms),
            modeled_network_ms=round(total_net_ms, dec_ms),
            total_effective_ms=round(total_cpu_ms + total_net_ms, dec_ms),
            modeled_cost_usd=round(total_cost_usd, dec_usd),
            budget_shed_applied=budget_shed_applied,
            organizer_triggered=organizer_triggered,
            decision_reason=reason,
        )
        return decision, active_manifold

    def _update_calm_hysteresis(
        self,
        confidence_0_100: float,
        usable_floor: float,
        hyst_margin: float,
        cooldown_steps: int,
        query_id: str,
    ) -> None:
        """Advance anti-flapping hysteresis cooldown when observations remain calmly above floor."""
        if self.state == "ELEVATED_BURST":
            if confidence_0_100 >= (usable_floor + hyst_margin):
                self._calm_streak += 1
                if self._calm_streak >= cooldown_steps:
                    self._calm_streak = 0
                    self._transition_state(
                        "CALM_LOCAL", query_id, "hysteresis_cooldown_satisfied"
                    )
            else:
                self._calm_streak = 0
