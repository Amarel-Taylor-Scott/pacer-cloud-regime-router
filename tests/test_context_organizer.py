"""Verification suite for the deterministic R3 Large-Context Organizer and A/B recall lift."""

from __future__ import annotations

from src import DEFAULT_GRID_PATH
from src.context_organizer import LargeContextOrganizer, canonicalize_text
from src.experiment_runner import ControlledExperimentRunner, WorkloadGenerator
from src.grid_runtime import NodeGrid


def test_organizer_determinism_canonicalization_and_zero_deletion() -> None:
    """Verify bit-exact organizer digests, stealth-char canonicalization, and full history retention."""
    grid = NodeGrid.from_file(DEFAULT_GRID_PATH)
    records = WorkloadGenerator(grid).build_corpus()
    organizer = LargeContextOrganizer(grid)

    m1 = organizer.consolidate(records, generation_id=1)
    m2 = organizer.consolidate(records, generation_id=1)

    assert m1.manifold_digest_sha256 == m2.manifold_digest_sha256
    assert len(m1.records_by_id) == len(records)  # Nothing deleted (NS-07)
    assert len(m1.contradictions) == 24
    assert len(m1.superseded_ids) == 24
    assert len(m1.alias_bridge_index) > 100
    assert len(m1.summary_nodes) == 24

    # Stealth invisible chars and fullwidth NFKC characters normalize identically
    obfuscated = "Ｓｈｒｉｎｋｉｎｇ\u200b old\u200c disk\ufeff logs"
    assert canonicalize_text(obfuscated) == "shrinking old disk logs"

    # Commodity distractors receive lower novelty than unique active specifications
    dist_novelties = [
        m1.novelty_by_record_id[r.record_id]
        for r in records
        if r.record_kind == "commodity_distractor"
    ]
    spec_novelties = [
        m1.novelty_by_record_id[r.record_id]
        for r in records
        if r.record_kind == "canonical_spec"
    ]
    assert (sum(spec_novelties) / len(spec_novelties)) > (sum(dist_novelties) / len(dist_novelties))


def test_organizer_ab_significant_fresh_phrasing_lift_without_standing_degradation() -> None:
    """Prove R3 organizer significantly boosts fresh-phrasing recall (non-overlapping CIs) and preserves standing recall."""
    runner = ControlledExperimentRunner()
    results = runner.run_all(write_artifacts=False)
    ab = results["organizer_ab_experiment"]

    r0_without = ab["local_r0_without_organizer"]["metrics"]
    r0_with = ab["local_r0_with_organizer"]["metrics"]

    # Non-overlapping 95% CIs on fresh-phrasing recall lift
    assert r0_with["fresh_phrasing_recall_0_100"]["ci_low"] > r0_without["fresh_phrasing_recall_0_100"]["ci_high"]
    assert (
        r0_with["fresh_phrasing_recall_0_100"]["mean"]
        - r0_without["fresh_phrasing_recall_0_100"]["mean"]
    ) >= 35.0

    # Zero degradation on standing queries (improves due to DAG supersession resolution)
    assert r0_with["standing_recall_0_100"]["mean"] >= r0_without["standing_recall_0_100"]["mean"]
    assert r0_with["standing_recall_0_100"]["mean"] == 100.0

    # Non-overlapping 95% CIs on overall local R0 quality
    assert r0_with["quality_0_100"]["ci_low"] > r0_without["quality_0_100"]["ci_high"]

    # On full PACER cascade, R3 organizer cuts expensive R2 burst escalations by >50%
    lifts = ab["headline_lifts"]
    assert lifts["pacer_r2_calls_with_organizer"] < lifts["pacer_r2_calls_without_organizer"]
    assert lifts["pacer_r2_escalation_reduction_pct"] >= 50.0
    assert (
        ab["pacer_with_organizer"]["metrics"]["fresh_phrasing_recall_0_100"]["mean"]
        > ab["pacer_without_organizer"]["metrics"]["fresh_phrasing_recall_0_100"]["mean"]
    )
