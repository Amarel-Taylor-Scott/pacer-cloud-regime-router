"""Verification suite for PACER 4-regime router, spend brake, hysteresis, and grid runtime."""

from __future__ import annotations

import json
import pytest

from src import DEFAULT_GRID_PATH, DEFAULT_RESULTS_PATH
from src.context_organizer import LargeContextOrganizer
from src.experiment_runner import ControlledExperimentRunner, WorkloadGenerator
from src.grid_runtime import GridLedger, NodeGrid, OperationCostLedger
from src.regime_router import AdaptiveRegimeRouter


def test_node_grid_bounds_constraints_expansion_and_ledger() -> None:
    """Verify ParameterBounds clamping, constraint checks, auto-expansion, and monotonic GridLedger."""
    grid = NodeGrid.from_file(DEFAULT_GRID_PATH)
    default_cell = grid.default_cell()
    assert default_cell["usable_confidence_floor_0_100"] == 70.0
    assert default_cell["r0_direct_confidence_floor_0_100"] > default_cell["usable_confidence_floor_0_100"]

    # Boundary clamping works deterministically
    clamped = grid.resolve_cell({"hysteresis_cooldown_steps": 999})
    assert clamped["hysteresis_cooldown_steps"] == 10

    # Cross-parameter constraint fails closed
    with pytest.raises(ValueError, match="r0_above_usable_floor"):
        grid.resolve_cell(
            {
                "usable_confidence_floor_0_100": 85.0,
                "r0_direct_confidence_floor_0_100": 80.0,
            }
        )

    # Boundary auto-expansion increments grid generation and widens high bound
    orig_high = grid.axes["burst_budget_ceiling_usd"].bounds.high  # type: ignore[union-attr]
    gen2 = grid.auto_expand_axis("burst_budget_ceiling_usd", "high")
    assert gen2.generation == 2
    assert gen2.axes["burst_budget_ceiling_usd"].bounds.high > orig_high  # type: ignore[union-attr]

    # GridLedger enforces strict monotonic promotion (cannot skip straight to promoted)
    ledger = GridLedger(grid)
    cid = ledger.register(default_cell)
    assert ledger.get(cid).stage == "represented"
    with pytest.raises(ValueError, match="Illegal GridLedger transition"):
        ledger.advance(cid, "promoted")
    for stage in grid.ledger_lifecycle[1:]:
        ledger.advance(cid, stage)
    assert ledger.get(cid).stage == "promoted"


def test_all_four_regimes_active_and_pacer_beats_local_and_frontier_cost() -> None:
    """Verify all 4 regimes run, PACER beats R0 quality with non-overlapping CIs and cuts R2 cost."""
    runner = ControlledExperimentRunner()
    results = runner.run_all(write_artifacts=False)
    pol = results["policy_comparison"]

    pacer = pol["pacer_adaptive_4regime"]
    local_r0 = pol["always_local_r0"]
    frontier_r2 = pol["always_frontier_r2"]
    static_pol = pol["static_threshold"]

    # All 4 regimes actively executed in PACER
    counts = pacer["telemetry"]["regime_counts"]
    assert counts["R0_DETERMINISTIC_LOCAL"] > 0
    assert counts["R1_CPU_EDGE_MICRO"] > 0
    assert counts["R2_BURST_FRONTIER_REASONER"] > 0
    assert counts["R3_LARGE_CONTEXT_ORGANIZER"] >= 1

    # PACER beats always_local_r0 on Quality and Fresh-Phrasing Recall with non-overlapping 95% CIs
    assert pacer["metrics"]["quality_0_100"]["ci_low"] > local_r0["metrics"]["quality_0_100"]["ci_high"]
    assert (
        pacer["metrics"]["fresh_phrasing_recall_0_100"]["ci_low"]
        > local_r0["metrics"]["fresh_phrasing_recall_0_100"]["ci_high"]
    )

    # PACER drastically cuts modeled cost vs always_frontier_r2 (>75%) and vs static_threshold
    assert pacer["telemetry"]["modeled_savings_vs_always_frontier_pct"] >= 75.0
    assert pacer["telemetry"]["modeled_total_usd"] < static_pol["telemetry"]["modeled_total_usd"]
    assert pacer["telemetry"]["modeled_total_usd"] < frontier_r2["telemetry"]["modeled_total_usd"]

    # PACER leads Composite Utility over all three baseline policies
    pacer_comp = pacer["metrics"]["composite_utility_0_100"]["mean"]
    assert pacer_comp > local_r0["metrics"]["composite_utility_0_100"]["mean"]
    assert pacer_comp > static_pol["metrics"]["composite_utility_0_100"]["mean"]
    assert pacer_comp > frontier_r2["metrics"]["composite_utility_0_100"]["mean"]


def test_hard_spend_brake_fail_closed_shedding_and_zero_overruns() -> None:
    """Verify OperationCostLedger prevents any spend overrun and transitions to BUDGET_SHED_CLOSED."""
    grid = NodeGrid.from_file(DEFAULT_GRID_PATH)
    gen = WorkloadGenerator(grid)
    records = gen.build_corpus()
    workloads = gen.build_workloads()
    manifold = LargeContextOrganizer(grid).consolidate(records)

    tight_ceiling = 0.08
    router = AdaptiveRegimeRouter(
        grid=grid,
        policy_id="pacer_adaptive_4regime",
        budget_ceiling_override_usd=tight_ceiling,
    )

    shed_decisions = 0
    for wl in workloads:
        dec, manifold = router.route_query(
            query_id=wl.query_id,
            query_text=wl.query_text,
            manifold=manifold,
            requires_multi_hop=wl.requires_multi_hop,
            target_entities_hint=wl.target_entities,
        )
        if dec.budget_shed_applied:
            shed_decisions += 1
            assert dec.selected_regime_id != "R2_BURST_FRONTIER_REASONER"

    snap = router.cost_ledger.snapshot()
    assert snap["spent_usd"] <= tight_ceiling
    assert shed_decisions > 0
    assert snap["shed_event_count"] == shed_decisions
    assert router.state == "BUDGET_SHED_CLOSED"

    # Direct ledger commit beyond ceiling must fail closed with RuntimeError
    ledger = OperationCostLedger(budget_ceiling_usd=0.05, reserve_ratio=0.2, decimal_places_usd=6)
    ledger.commit_spend("q1", "R2_BURST_FRONTIER_REASONER", 0.03, "modeled")
    with pytest.raises(RuntimeError, match="Hard spend circuit breaker"):
        ledger.commit_spend("q2", "R2_BURST_FRONTIER_REASONER", 0.03, "modeled")

    # Explicit budget window reset cleanly restores CALM_LOCAL
    router.reset_budget_window(new_ceiling_usd=1.0)
    assert router.state == "CALM_LOCAL"
    assert router.cost_ledger.snapshot()["spent_usd"] == 0.0


def test_hysteresis_anti_flapping_and_declarative_state_machine() -> None:
    """Verify ELEVATED_BURST requires cooldown_steps calm observations before cooling to CALM_LOCAL."""
    grid = NodeGrid.from_file(DEFAULT_GRID_PATH)
    gen = WorkloadGenerator(grid)
    records = gen.build_corpus()
    workloads = gen.build_workloads()
    manifold = LargeContextOrganizer(grid).consolidate(records)

    router = AdaptiveRegimeRouter(
        grid=grid,
        policy_id="pacer_adaptive_4regime",
        cell_overrides={"hysteresis_cooldown_steps": 3, "hysteresis_margin_0_100": 6.0},
    )
    assert router.state == "CALM_LOCAL"

    # Illegal direct transition fails closed
    with pytest.raises(ValueError, match="Illegal router state transition"):
        router._transition_state("UNKNOWN_STATE", "q_bad", "illegal")

    # Route one hard transitive multi-hop query -> enters ELEVATED_BURST
    hard_wl = next(w for w in workloads if w.subfamily == "fresh_multihop_transitive")
    dec_hard, manifold = router.route_query(
        query_id=hard_wl.query_id,
        query_text=hard_wl.query_text,
        manifold=manifold,
        requires_multi_hop=True,
        target_entities_hint=hard_wl.target_entities,
    )
    assert dec_hard.selected_regime_id == "R2_BURST_FRONTIER_REASONER"
    assert router.state == "ELEVATED_BURST"

    # Two calm standing queries are insufficient to exit ELEVATED_BURST (cooldown_steps=3)
    calm_wls = [w for w in workloads if w.subfamily == "standing_direct"][:3]
    for idx, cwl in enumerate(calm_wls):
        dec_calm, manifold = router.route_query(
            query_id=cwl.query_id,
            query_text=cwl.query_text,
            manifold=manifold,
            requires_multi_hop=False,
            target_entities_hint=cwl.target_entities,
        )
        assert dec_calm.selected_regime_id == "R0_DETERMINISTIC_LOCAL"
        if idx < 2:
            assert router.state == "ELEVATED_BURST"
        else:
            assert router.state == "CALM_LOCAL"


def test_dynamic_r3_drift_trigger_and_saved_report_integrity() -> None:
    """Verify drift-triggered R3 consolidation fires on unorganized index and saved report matches."""
    assert DEFAULT_RESULTS_PATH.is_file()
    saved = json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))
    dyn = saved["organizer_ab_experiment"]["pacer_dynamic_r3_refresh"]
    assert dyn["telemetry"]["organizer_refresh_triggers"] >= 1
    assert dyn["metrics"]["quality_0_100"]["mean"] >= 90.0
    assert saved["source_grounding"]["savant_live_api_available"] is False
