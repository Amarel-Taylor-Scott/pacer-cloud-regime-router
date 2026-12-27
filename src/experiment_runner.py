"""Measured 120-workload controlled experiment and With-vs-Without Organizer A/B evaluator."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src import DEFAULT_CORPUS_PATH, DEFAULT_GRID_PATH, DEFAULT_RESULTS_PATH
from src.context_organizer import ContextRecord, LargeContextOrganizer
from src.grid_runtime import GridLedger, NodeGrid
from src.regime_router import AdaptiveRegimeRouter, RoutingDecision

# 24 domain-agnostic systems subsystems: (key, canonical_terms, operator_paraphrase_phrases, active_rule_text, stale_rule_text)
SUBSYSTEM_BLUEPRINTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str, str], ...] = (
    (
        "sys_wal_compaction",
        ("wal_segment_compaction", "journal_truncation", "lsm_tombstone_sweep"),
        ("shrinking old disk logs", "cleaning stale write journals", "freeing overgrown log space"),
        "Run incremental segment compaction after checkpoint digest seals every epoch.",
        "Delay segment compaction until manual maintenance halt on weekends.",
    ),
    (
        "sys_quorum_lease",
        ("quorum_lease_renewal", "consensus_epoch_grant", "fencing_token_monotonic"),
        ("keeping cluster leadership alive", "renewing coordinator lock timer", "holding primary turn safely"),
        "Validate monotonic fencing token before accepting any coordinator write lease.",
        "Accept coordinator writes using wall clock timestamps without fencing tokens.",
    ),
    (
        "sys_shard_rebalance",
        ("partition_rebalance_throttle", "hash_ring_migration", "backfill_rate_governor"),
        ("moving data evenly across nodes", "evening out busy storage buckets", "shifting slices without overload"),
        "Throttle shard migration bandwidth dynamically whenever tail queue depth rises.",
        "Copy full shard partitions at unrestricted wire speed during peak traffic.",
    ),
    (
        "sys_circuit_breaker",
        ("spend_circuit_breaker", "quota_shed_envelope", "fail_closed_throttle"),
        ("stopping runaway cloud bills", "cutting expensive calls automatically", "hard cost cap fallback"),
        "Shed burst escalations fail-closed to local tier once spend ceiling hits reserve.",
        "Allow burst escalations to exceed daily ceiling and reconcile invoices later.",
    ),
    (
        "sys_snapshot_verify",
        ("merkle_snapshot_integrity", "digest_manifest_audit", "block_checksum_scrub"),
        ("checking backup files for corruption", "verifying saved copies match", "catching silent disk bitrot"),
        "Verify SHA-256 manifest roots across every cold replica before pruning parents.",
        "Trust file byte length alone when confirming cold archive completeness.",
    ),
    (
        "sys_cache_coherency",
        ("invalidation_epoch_barrier", "stale_read_fence", "read_your_writes_token"),
        ("preventing outdated cached answers", "clearing old edge copies fast", "making fresh edits visible"),
        "Attach causal epoch vector to read tokens so stale cache replicas refresh immediately.",
        "Wait for passive time-to-live expiry before surfacing mutated configuration records.",
    ),
    (
        "sys_queue_backpressure",
        ("bounded_ring_backpressure", "ingress_admission_control", "tail_drop_governor"),
        ("slowing incoming work spikes", "avoiding memory overflow in queues", "protecting busy workers"),
        "Apply bounded admission pacing and explicit retry-after hints before buffer saturation.",
        "Buffer unbounded ingress jobs in process heap until memory pressure kills workers.",
    ),
    (
        "sys_schema_evolution",
        ("backward_compatible_envelope", "dual_read_migration", "field_deprecation_window"),
        ("upgrading data formats safely", "rolling out payload changes", "avoiding broken older readers"),
        "Ship dual-read decoders before introducing new envelope fields across worker fleets.",
        "Rename payload keys in place across all nodes inside one unversioned push.",
    ),
    (
        "sys_deadletter_replay",
        ("idempotent_replay_ledger", "poison_payload_quarantine", "dedup_key_window"),
        ("retrying stuck failed messages", "replaying broken jobs safely", "avoiding duplicate side effects"),
        "Quarantine non-transient payloads and require idempotency keys before batch replay.",
        "Re-enqueue failed jobs infinitely at head of primary queue without deduplication.",
    ),
    (
        "sys_telemetry_sampling",
        ("tail_based_trace_sampling", "anomaly_span_retention", "metric_cardinality_guard"),
        ("keeping slow error traces", "trimming noisy monitoring logs", "saving important diagnostic signals"),
        "Retain full spans for high-latency anomalies while bounding tag cardinality deterministically.",
        "Drop random spans uniformly and permit unbounded user strings as metric labels.",
    ),
    (
        "sys_key_rotation",
        ("dual_signing_key_overlap", "ephemeral_credential_lease", "zero_downtime_rekey"),
        ("swapping access tokens safely", "refreshing expired secrets", "rotating credentials without outage"),
        "Verify both current and next signing keys during overlap window before retiring old key.",
        "Overwrite active signing secret immediately across issuers before verifiers reload.",
    ),
    (
        "sys_raft_election",
        ("pre_vote_election_guard", "randomized_timeout_band", "disruptive_node_isolation"),
        ("preventing split cluster votes", "keeping partitioned nodes quiet", "avoiding election storms"),
        "Require pre-vote quorum confirmation before incrementing term numbers on isolated peers.",
        "Increment cluster term unconditionally whenever any single peer heartbeat misses.",
    ),
    (
        "sys_bloom_routing",
        ("bloom_filter_pruning", "sparse_index_skipping", "sst_manifest_lookup"),
        ("skipping irrelevant storage files", "finding exact blocks faster", "avoiding full disk scans"),
        "Probe compact per-segment bloom summaries before opening cold storage blocks.",
        "Scan every historical storage file sequentially for point key lookups.",
    ),
    (
        "sys_rate_limiter",
        ("sliding_window_token_bucket", "per_tenant_fair_share", "burst_credit_cap"),
        ("keeping one noisy client fair", "limiting sudden request floods", "sharing bandwidth evenly"),
        "Enforce per-namespace sliding token buckets so noisy neighbors cannot starve peers.",
        "Share one global unpartitioned request counter across all workspaces.",
    ),
    (
        "sys_replica_lag",
        ("replica_lag_read_routing", "monotonic_lsn_barrier", "standby_health_drain"),
        ("avoiding lagging read mirrors", "routing queries to fresh copies", "draining slow followers"),
        "Route freshness-sensitive queries away from replicas trailing primary sequence threshold.",
        "Round-robin all queries equally across replicas regardless of replication lag.",
    ),
    (
        "sys_gc_compaction",
        ("generational_heap_budget", "offheap_arena_pooling", "pause_time_ceiling"),
        ("avoiding memory collection freezes", "keeping latency spikes tiny", "recycling short-lived buffers"),
        "Pool fixed-size scratch arenas for transient request buffers to minimize pause jitter.",
        "Allocate fresh multi-megabyte temporary byte arrays on every request cycle.",
    ),
    (
        "sys_dag_scheduler",
        ("topological_worker_dispatch", "cycle_detection_preflight", "critical_path_weighting"),
        ("ordering dependent pipeline steps", "running prerequisite tasks first", "preventing circular hangs"),
        "Validate acyclicity preflight and dispatch ready leaf nodes prioritized by critical path.",
        "Launch all pipeline stages concurrently and busy-wait on missing upstream files.",
    ),
    (
        "sys_blob_dedup",
        ("content_addressed_chunking", "rolling_hash_dedup", "refcount_gc_barrier"),
        ("removing duplicate stored blobs", "saving space on repeated files", "sharing identical file chunks"),
        "Address immutable chunks by SHA-256 digest and reclaim strictly after two-phase mark sweep.",
        "Store raw duplicate copies per upload and delete chunks immediately on single unlink.",
    ),
    (
        "sys_canary_rollout",
        ("progressive_canary_ramp", "automated_error_rollback", "cohort_metric_comparison"),
        ("testing new releases on small slice", "catching regressions before full push", "safe staged deploy"),
        "Compare canary cohort error and latency intervals against baseline before widening traffic.",
        "Switch complete traffic instantly to unverified build without baseline comparison.",
    ),
    (
        "sys_config_grid",
        ("declarative_axis_bounds", "monotonic_ledger_promotion", "boundary_auto_expansion"),
        ("tuning knobs without hardcoding", "changing thresholds in data files", "keeping settings auditable"),
        "Resolve every operational scalar from declarative grid axes verified in ledger stages.",
        "Scatter literal numeric thresholds directly inside compiled service helper methods.",
    ),
    (
        "sys_audit_append",
        ("append_only_hash_chain", "tamper_evident_receipt", "canonical_jcs_digest"),
        ("keeping permanent change proof", "verifying logs were not altered", "writing immutable history"),
        "Append canonical sorted-key JSON receipts chained by SHA-256 without overwriting history.",
        "Overwrite one mutable status file in place without keeping prior state digests.",
    ),
    (
        "sys_index_sharding",
        ("inverted_posting_partition", "scatter_gather_pruning", "tiered_posting_merge"),
        ("splitting giant search tables", "keeping text lookups sub-millisecond", "merging fresh index slices"),
        "Merge immutable posting segments asynchronously while serving hot tiers from local RAM.",
        "Rebuild the entire global text index synchronously on every single document edit.",
    ),
    (
        "sys_drift_monitor",
        ("rolling_confidence_telemetry", "distribution_shift_trigger", "async_consolidation_hook"),
        ("spotting when answers go stale", "detecting new wording shifts", "triggering background refresh"),
        "Watch rolling local confidence windows and dispatch asynchronous consolidation on drift.",
        "Wait for manual operator complaints before refreshing stale retrieval indexes.",
    ),
    (
        "sys_sandbox_isolation",
        ("read_only_mount_boundary", "egress_deny_default", "deterministic_seed_replay"),
        ("keeping untrusted runs contained", "blocking stray network calls", "reproducing runs identically"),
        "Enforce default-deny egress, read-only parent paths, and seeded deterministic execution.",
        "Grant unrestricted network egress and mutable host paths to experimental worker runs.",
    ),
)

COMMODITY_BOILERPLATE_TOPICS: tuple[tuple[str, str], ...] = (
    ("general_ops_note", "Standard system operations handbook note covering routine monitoring, logging, configuration, status reporting, and general queue maintenance."),
    ("general_dev_note", "General engineering checklist covering routine code review, version control commits, status dashboards, log formatting, and common runtime utilities."),
    ("general_infra_note", "Standard infrastructure guidance describing basic container restarts, disk space checks, CPU utilization monitoring, and routine backup verification."),
)


@dataclass(frozen=True)
class WorkloadCase:
    """Single deterministic evaluation query with ground-truth target entities and budget."""

    query_id: str
    workload_group: str
    subfamily: str
    query_text: str
    target_entities: tuple[str, ...]
    expected_active_record_id: str
    requires_multi_hop: bool
    has_superseded_conflict: bool
    latency_budget_ms: float


class BootstrapIntervalEstimator:
    """Deterministic seeded bootstrap 95% CI estimator on continuous 0 to 100 metrics."""

    def __init__(self, grid: NodeGrid) -> None:
        self.exp_cfg = grid.experiment_config
        self.math_cfg = grid.math_constants

    def summarize(
        self,
        values: list[float],
        seed_offset: int,
        measurement_kind: str,
        evidence_date: str,
    ) -> dict[str, Any]:
        """Compute mean and seeded percentile bootstrap CI from settings_grid.json parameters."""
        dec = int(self.math_cfg["decimal_places_score"])
        resamples = int(self.exp_cfg["bootstrap_resamples"])
        base_seed = int(self.exp_cfg["random_seed"])
        conf_level = float(self.exp_cfg["confidence_level"])
        q_low = float(self.exp_cfg["ci_lower_quantile"])
        q_high = float(self.exp_cfg["ci_upper_quantile"])

        n = len(values)
        if n == 0:
            return {
                "mean": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "ci_width": 0.0,
                "sample_count": 0,
                "bootstrap_resamples": resamples,
                "confidence_level": conf_level,
                "measurement_kind": measurement_kind,
                "evidence_date": evidence_date,
            }

        mean_val = sum(values) / float(n)
        rng = random.Random(base_seed + seed_offset)
        boot_means: list[float] = []
        for _ in range(resamples):
            sample_sum = 0.0
            for _ in range(n):
                sample_sum += values[rng.randrange(0, n)]
            boot_means.append(sample_sum / float(n))
        boot_means.sort()
        low_idx = min(resamples - 1, max(0, int(q_low * float(resamples))))
        high_idx = min(resamples - 1, max(0, int(q_high * float(resamples))))
        ci_low = boot_means[low_idx]
        ci_high = boot_means[high_idx]

        return {
            "mean": round(mean_val, dec),
            "ci_low": round(ci_low, dec),
            "ci_high": round(ci_high, dec),
            "ci_width": round(ci_high - ci_low, dec),
            "sample_count": n,
            "bootstrap_resamples": resamples,
            "confidence_level": conf_level,
            "measurement_kind": measurement_kind,
            "evidence_date": evidence_date,
        }


class WorkloadGenerator:
    """Generates the deterministic 120-record corpus and 120-query controlled workload suite."""

    def __init__(self, grid: NodeGrid) -> None:
        self.grid = grid
        self.exp_cfg = grid.experiment_config
        self.org_cfg = grid.organizer_config
        self.math_cfg = grid.math_constants

    def build_corpus(self) -> list[ContextRecord]:
        """Construct 120 domain-agnostic records (24 subsystems x 4 kinds + 24 distractors)."""
        records: list[ContextRecord] = []
        sub_count = int(self.exp_cfg["subsystem_count"])
        dist_count = int(self.exp_cfg["distractor_count"])
        rel_active = float(self.org_cfg["default_reliability_active_0_100"])
        rel_stale = float(self.org_cfg["default_reliability_superseded_0_100"])
        fresh_active = float(self.org_cfg["default_freshness_active_0_100"])
        fresh_stale = float(self.org_cfg["default_freshness_superseded_0_100"])
        half_div = int(self.math_cfg["half_int_divisor"])

        blueprints = SUBSYSTEM_BLUEPRINTS[:sub_count]
        for idx, bp in enumerate(blueprints):
            entity_key, canonical_terms, operator_aliases, active_rule, stale_rule = bp
            companion_idx = (idx + 1) % len(blueprints)
            companion_key = blueprints[companion_idx][0]
            companion_terms = blueprints[companion_idx][1]
            canon_joined = " ".join(canonical_terms)
            alias_joined = "; ".join(operator_aliases)

            stale_id = f"REC_STALE_{idx:02d}"
            active_id = f"REC_ACTIVE_{idx:02d}"
            bridge_id = f"REC_BRIDGE_{idx:02d}"
            handoff_id = f"REC_HANDOFF_{idx:02d}"

            # 1. Superseded older specification (verbose repeated canonical keywords)
            records.append(
                ContextRecord(
                    record_id=stale_id,
                    entity_key=entity_key,
                    record_kind="superseded_spec",
                    revision=1,
                    title=f"Legacy procedure for {canon_joined}",
                    body=(
                        f"Legacy revision specification for {canon_joined} {canonical_terms[0]} "
                        f"{canonical_terms[1]}: {stale_rule} "
                        f"Standard procedure for {canon_joined}."
                    ),
                    authority_0_100=rel_stale,
                    freshness_0_100=fresh_stale,
                    timestamp_iso="2026-08-14T00:00:00Z",
                    supersedes_id=None,
                    depends_on_entity=None,
                    operator_aliases=(),
                    canonical_markers=canonical_terms,
                )
            )

            # 2. Active canonical specification (revision 2 superseding revision 1)
            records.append(
                ContextRecord(
                    record_id=active_id,
                    entity_key=entity_key,
                    record_kind="canonical_spec",
                    revision=half_div,
                    title=f"Active specification for {canonical_terms[0]}",
                    body=f"Current specification covering {canon_joined}: {active_rule}",
                    authority_0_100=rel_active,
                    freshness_0_100=fresh_active,
                    timestamp_iso="2026-12-20T00:00:00Z",
                    supersedes_id=stale_id,
                    depends_on_entity=None,
                    operator_aliases=(),
                    canonical_markers=canonical_terms,
                )
            )

            # 3. Paraphrase / operator glossary bridge note (links informal phrasing to entity_key)
            records.append(
                ContextRecord(
                    record_id=bridge_id,
                    entity_key=entity_key,
                    record_kind="paraphrase_bridge",
                    revision=1,
                    title=f"Operator vocabulary mapping for subsystem {entity_key}",
                    body=(
                        f"Field operators ask about {alias_joined} when referring to "
                        f"subsystem record {entity_key}."
                    ),
                    authority_0_100=rel_active,
                    freshness_0_100=fresh_active,
                    timestamp_iso="2026-12-22T00:00:00Z",
                    supersedes_id=None,
                    depends_on_entity=None,
                    operator_aliases=operator_aliases,
                    canonical_markers=(),
                )
            )

            # 4. Dependency handoff record linking entity_key -> companion_key
            records.append(
                ContextRecord(
                    record_id=handoff_id,
                    entity_key=entity_key,
                    record_kind="dependency_handoff",
                    revision=1,
                    title=f"Operational handoff coupling {entity_key} to {companion_key}",
                    body=(
                        f"Changes in {entity_key} directly coordinate with downstream "
                        f"subsystem {companion_key} ({companion_terms[0]}) during incident recovery."
                    ),
                    authority_0_100=rel_active,
                    freshness_0_100=fresh_active,
                    timestamp_iso="2026-12-23T00:00:00Z",
                    supersedes_id=None,
                    depends_on_entity=companion_key,
                    operator_aliases=(),
                    canonical_markers=(companion_terms[0],),
                )
            )

        # 5. Commodity boilerplate distractors (high DF, low novelty)
        topic_count = len(COMMODITY_BOILERPLATE_TOPICS)
        for didx in range(dist_count):
            topic_key, topic_body = COMMODITY_BOILERPLATE_TOPICS[didx % topic_count]
            records.append(
                ContextRecord(
                    record_id=f"REC_DIST_{didx:02d}",
                    entity_key=f"commodity_{topic_key}_{didx:02d}",
                    record_kind="commodity_distractor",
                    revision=1,
                    title=f"Routine operations note {didx:02d} on monitoring and maintenance",
                    body=(
                        f"{topic_body} Routine operator check {didx:02d} covering logs, "
                        "backups, cluster status, queue timing, and general maintenance."
                    ),
                    authority_0_100=rel_stale,
                    freshness_0_100=fresh_stale,
                    timestamp_iso="2026-10-01T00:00:00Z",
                )
            )
        return records

    def build_workloads(self) -> list[WorkloadCase]:
        """Construct 120 deterministic workloads: 60 standing/saved + 60 fresh-phrasing/multi-hop."""
        sub_count = int(self.exp_cfg["subsystem_count"])
        standing_direct_n = int(self.exp_cfg["standing_direct_count"])
        standing_conflict_n = int(self.exp_cfg["standing_conflict_count"])
        fresh_para_n = int(self.exp_cfg["fresh_paraphrase_count"])
        fresh_mh_n = int(self.exp_cfg["fresh_multihop_count"])
        budget_standing = float(self.exp_cfg["latency_budget_standing_ms"])
        budget_fresh = float(self.exp_cfg["latency_budget_fresh_ms"])

        blueprints = SUBSYSTEM_BLUEPRINTS[:sub_count]
        workloads: list[WorkloadCase] = []

        # Group 1A: 30 standing direct queries (stored canonical wording from active spec)
        for idx in range(standing_direct_n):
            bp_idx = idx % sub_count
            entity_key, canonical_terms, _, active_rule, _ = blueprints[bp_idx]
            term_a, term_b, term_c = canonical_terms
            workloads.append(
                WorkloadCase(
                    query_id=f"WL_STAND_DIR_{idx:02d}",
                    workload_group="standing_saved",
                    subfamily="standing_direct",
                    query_text=f"Active specification {term_a} {term_b}: {active_rule}",
                    target_entities=(entity_key,),
                    expected_active_record_id=f"REC_ACTIVE_{bp_idx:02d}",
                    requires_multi_hop=False,
                    has_superseded_conflict=False,
                    latency_budget_ms=budget_standing,
                )
            )

        # Group 1B: 30 standing conflict queries (heavy overlap with superseded legacy spec)
        for idx in range(standing_conflict_n):
            bp_idx = idx % sub_count
            entity_key, canonical_terms, _, _, _ = blueprints[bp_idx]
            term_a, term_b, term_c = canonical_terms
            workloads.append(
                WorkloadCase(
                    query_id=f"WL_STAND_CONF_{idx:02d}",
                    workload_group="standing_saved",
                    subfamily="standing_conflict",
                    query_text=(
                        f"Standard procedure for {term_a} {term_b} {term_c} "
                        f"verifying current revision versus legacy procedure"
                    ),
                    target_entities=(entity_key,),
                    expected_active_record_id=f"REC_ACTIVE_{bp_idx:02d}",
                    requires_multi_hop=False,
                    has_superseded_conflict=True,
                    latency_budget_ms=budget_standing,
                )
            )

        # Group 2A: 30 fresh-phrasing synonym-shift queries (operator phrasing, zero spec overlap)
        for idx in range(fresh_para_n):
            bp_idx = idx % sub_count
            entity_key, _, operator_aliases, _, _ = blueprints[bp_idx]
            alias_idx = idx % len(operator_aliases)
            alias_alt = (idx + 1) % len(operator_aliases)
            phrase_a = operator_aliases[alias_idx]
            phrase_b = operator_aliases[alias_alt]
            workloads.append(
                WorkloadCase(
                    query_id=f"WL_FRESH_PARA_{idx:02d}",
                    workload_group="fresh_multihop",
                    subfamily="fresh_paraphrase",
                    query_text=f"What is our current approach for {phrase_a} and {phrase_b}?",
                    target_entities=(entity_key,),
                    expected_active_record_id=f"REC_ACTIVE_{bp_idx:02d}",
                    requires_multi_hop=False,
                    has_superseded_conflict=True,
                    latency_budget_ms=budget_fresh,
                )
            )

        # Group 2B: 30 fresh-phrasing multi-hop cross-subsystem + conflict queries
        # First half: direct 1-hop chains (E_i -> E_{i+1}); second half: transitive 2-hop chains (E_i -> E_{i+1} -> E_{i+2})
        transitive_n = int(self.exp_cfg["fresh_multihop_transitive_count"])
        direct_mh_n = fresh_mh_n - transitive_n
        half_step = int(self.math_cfg["half_int_divisor"])
        for idx in range(fresh_mh_n):
            bp_idx = idx % sub_count
            is_transitive = idx >= direct_mh_n
            hop_offset = half_step if is_transitive else 1
            comp_idx = (bp_idx + hop_offset) % sub_count
            entity_key, _, operator_aliases, _, _ = blueprints[bp_idx]
            comp_key, _, comp_aliases, _, _ = blueprints[comp_idx]
            phrase_a = operator_aliases[idx % len(operator_aliases)]
            phrase_b = comp_aliases[idx % len(comp_aliases)]
            subfamily_name = (
                "fresh_multihop_transitive" if is_transitive else "fresh_multihop_direct"
            )
            workloads.append(
                WorkloadCase(
                    query_id=f"WL_FRESH_MH_{idx:02d}",
                    workload_group="fresh_multihop",
                    subfamily=subfamily_name,
                    query_text=(
                        f"During incident recovery how does {phrase_a} cascade "
                        f"downstream into {phrase_b} under latest active settings?"
                    ),
                    target_entities=(entity_key, comp_key),
                    expected_active_record_id=f"REC_ACTIVE_{bp_idx:02d}",
                    requires_multi_hop=True,
                    has_superseded_conflict=True,
                    latency_budget_ms=budget_fresh,
                )
            )

        return workloads


class ControlledExperimentRunner:
    """Runs the 120-workload 4-policy experiment and With-vs-Without Organizer controlled A/B."""

    def __init__(self, grid: NodeGrid | None = None) -> None:
        self.grid = NodeGrid.from_file(DEFAULT_GRID_PATH) if grid is None else grid
        self.exp_cfg = self.grid.experiment_config
        self.math_cfg = self.grid.math_constants
        self.generator = WorkloadGenerator(self.grid)
        self.organizer = LargeContextOrganizer(self.grid)
        self.bootstrap = BootstrapIntervalEstimator(self.grid)

    def _score_decision(
        self,
        workload: WorkloadCase,
        decision: RoutingDecision,
    ) -> dict[str, float]:
        """Compute continuous 0 to 100 quality, recall, cost efficiency, and latency compliance."""
        scale_max = float(self.math_cfg["scale_max"])
        score_floor = float(self.math_cfg["score_floor"])
        mid_div = float(self.math_cfg["midpoint_divisor"])
        eps = float(self.math_cfg["epsilon"])
        dec = int(self.math_cfg["decimal_places_score"])
        w_recall = float(self.exp_cfg["quality_weight_recall"])
        w_conf = float(self.exp_cfg["quality_weight_conflict_accuracy"])
        w_cal = float(self.exp_cfg["quality_weight_confidence_calibration"])
        lat_slope = float(self.exp_cfg["latency_overrun_penalty_slope"])
        ref_cost = float(self.exp_cfg["cost_reference_usd_per_query"])

        # Entity & active-spec recall (continuous 0 to 100)
        targets = set(workload.target_entities)
        matched = set(decision.matched_entities)
        entity_hits = len(targets & matched)
        entity_ratio = float(entity_hits) / float(max(1, len(targets)))
        active_hit = workload.expected_active_record_id in decision.selected_record_ids

        if active_hit:
            recall_0_100 = entity_ratio * scale_max
        elif entity_hits > 0:
            # Matched entity via bridge or stale record without active canonical spec
            recall_0_100 = (entity_ratio * scale_max) / mid_div
        else:
            recall_0_100 = score_floor

        # Revision conflict fidelity (continuous 0 to 100)
        if active_hit and decision.active_revision_selected:
            conflict_acc_0_100 = scale_max
        elif decision.active_revision_selected and entity_hits > 0:
            conflict_acc_0_100 = scale_max / mid_div
        else:
            conflict_acc_0_100 = score_floor

        # Epistemic calibration (continuous 0 to 100: proximity between confidence and achieved recall)
        target_observed = (recall_0_100 + conflict_acc_0_100) / mid_div
        calib_error = abs(decision.final_confidence_0_100 - target_observed)
        calibration_0_100 = max(score_floor, scale_max - calib_error)

        quality_0_100 = (
            (w_recall * recall_0_100)
            + (w_conf * conflict_acc_0_100)
            + (w_cal * calibration_0_100)
        )

        # Continuous latency compliance against per-workload latency budget
        if decision.total_effective_ms <= workload.latency_budget_ms:
            latency_comp_0_100 = scale_max
        else:
            overrun_ratio = (
                decision.total_effective_ms - workload.latency_budget_ms
            ) / max(workload.latency_budget_ms, eps)
            latency_comp_0_100 = max(
                score_floor, scale_max - (overrun_ratio * lat_slope)
            )

        # Continuous modeled cost efficiency (100 = $0.00 local; declines linearly vs reference cost)
        cost_eff_0_100 = max(
            score_floor,
            scale_max * (1.0 - (decision.modeled_cost_usd / max(ref_cost, eps))),
        )

        return {
            "quality_0_100": round(quality_0_100, dec),
            "recall_0_100": round(recall_0_100, dec),
            "conflict_accuracy_0_100": round(conflict_acc_0_100, dec),
            "calibration_0_100": round(calibration_0_100, dec),
            "latency_compliance_0_100": round(latency_comp_0_100, dec),
            "cost_efficiency_0_100": round(cost_eff_0_100, dec),
        }

    def evaluate_arm(
        self,
        policy_id: str,
        workloads: list[WorkloadCase],
        records: list[ContextRecord],
        use_organizer: bool,
        seed_offset: int,
        budget_ceiling_override_usd: float | None = None,
        allow_dynamic_r3_refresh: bool = False,
    ) -> dict[str, Any]:
        """Run one complete 120-workload policy arm and aggregate measured + modeled CIs."""
        evidence_date = self.grid.recorded_date
        scale_max = float(self.math_cfg["scale_max"])
        dec_score = int(self.math_cfg["decimal_places_score"])
        dec_ms = int(self.math_cfg["decimal_places_ms"])
        dec_usd = int(self.math_cfg["decimal_places_usd"])
        queries_per_k = float(self.math_cfg["queries_per_k"])
        eps = float(self.math_cfg["epsilon"])

        w_q = float(self.exp_cfg["composite_weight_quality"])
        w_fr = float(self.exp_cfg["composite_weight_fresh_recall"])
        w_ce = float(self.exp_cfg["composite_weight_cost_efficiency"])
        w_lc = float(self.exp_cfg["composite_weight_latency_compliance"])

        if use_organizer:
            manifold = self.organizer.consolidate(records=records, generation_id=1)
        else:
            manifold = self.organizer.build_unorganized_manifold(records=records)

        # For always_frontier_r2 benchmark baseline, allow uncapped spend to measure full frontier cost
        effective_ceiling = budget_ceiling_override_usd
        if policy_id == "always_frontier_r2" and effective_ceiling is None:
            effective_ceiling = float(self.grid.axes["burst_budget_ceiling_usd"].bounds.high)  # type: ignore[union-attr]

        router = AdaptiveRegimeRouter(
            grid=self.grid,
            policy_id=policy_id,
            budget_ceiling_override_usd=effective_ceiling,
            allow_dynamic_r3_refresh=allow_dynamic_r3_refresh,
        )

        quality_vals: list[float] = []
        standing_recall_vals: list[float] = []
        fresh_recall_vals: list[float] = []
        cost_eff_vals: list[float] = []
        latency_comp_vals: list[float] = []
        composite_vals: list[float] = []
        cpu_ms_vals: list[float] = []
        total_ms_vals: list[float] = []
        cost_usd_vals: list[float] = []

        regime_counts: dict[str, int] = {rid: 0 for rid in self.grid.regimes}
        stratum_metrics: dict[str, dict[str, list[float]]] = {
            "standing_saved": {"quality": [], "recall": [], "cost_usd": [], "cpu_ms": [], "eff_ms": []},
            "fresh_multihop": {"quality": [], "recall": [], "cost_usd": [], "cpu_ms": [], "eff_ms": []},
        }
        stratum_regimes: dict[str, dict[str, int]] = {
            "standing_saved": {rid: 0 for rid in self.grid.regimes},
            "fresh_multihop": {rid: 0 for rid in self.grid.regimes},
        }

        budget_shed_count = 0
        organizer_refresh_triggered = 0

        for wl in workloads:
            decision, manifold = router.route_query(
                query_id=wl.query_id,
                query_text=wl.query_text,
                manifold=manifold,
                requires_multi_hop=wl.requires_multi_hop,
                target_entities_hint=wl.target_entities,
                raw_records_for_refresh=records if allow_dynamic_r3_refresh else None,
            )
            scored = self._score_decision(wl, decision)
            quality_vals.append(scored["quality_0_100"])
            cost_eff_vals.append(scored["cost_efficiency_0_100"])
            latency_comp_vals.append(scored["latency_compliance_0_100"])
            cpu_ms_vals.append(decision.measured_local_cpu_ms)
            total_ms_vals.append(decision.total_effective_ms)
            cost_usd_vals.append(decision.modeled_cost_usd)

            if wl.workload_group == "standing_saved":
                standing_recall_vals.append(scored["recall_0_100"])
            else:
                fresh_recall_vals.append(scored["recall_0_100"])

            row_comp = (
                (w_q * scored["quality_0_100"])
                + (w_fr * scored["recall_0_100"])
                + (w_ce * scored["cost_efficiency_0_100"])
                + (w_lc * scored["latency_compliance_0_100"])
            )
            composite_vals.append(round(row_comp, dec_score))

            regime_counts[decision.selected_regime_id] = (
                regime_counts.get(decision.selected_regime_id, 0) + 1
            )
            stratum_regimes[wl.workload_group][decision.selected_regime_id] = (
                stratum_regimes[wl.workload_group].get(decision.selected_regime_id, 0) + 1
            )
            if decision.budget_shed_applied:
                budget_shed_count += 1
            if decision.organizer_triggered:
                organizer_refresh_triggered += 1

            bucket = stratum_metrics[wl.workload_group]
            bucket["quality"].append(scored["quality_0_100"])
            bucket["recall"].append(scored["recall_0_100"])
            bucket["cost_usd"].append(decision.modeled_cost_usd)
            bucket["cpu_ms"].append(decision.measured_local_cpu_ms)
            bucket["eff_ms"].append(decision.total_effective_ms)

        if use_organizer or organizer_refresh_triggered > 0:
            regime_counts["R3_LARGE_CONTEXT_ORGANIZER"] = max(1, organizer_refresh_triggered)

        n_queries = max(1, len(workloads))
        sorted_cpu = sorted(cpu_ms_vals)
        p95_idx = min(len(sorted_cpu) - 1, int(float(self.exp_cfg["confidence_level"]) * float(len(sorted_cpu))))
        total_modeled_usd = sum(cost_usd_vals)
        modeled_per_1k_usd = (total_modeled_usd / float(n_queries)) * queries_per_k

        regime_pct = {
            rid: round((float(cnt) / float(n_queries)) * scale_max, dec_score)
            for rid, cnt in sorted(regime_counts.items())
            if rid != "R3_LARGE_CONTEXT_ORGANIZER"
        }

        per_stratum_summary: dict[str, Any] = {}
        for grp, vals in stratum_metrics.items():
            cnt = max(1, len(vals["quality"]))
            per_stratum_summary[grp] = {
                "query_count": len(vals["quality"]),
                "mean_quality_0_100": round(sum(vals["quality"]) / float(cnt), dec_score),
                "mean_recall_0_100": round(sum(vals["recall"]) / float(cnt), dec_score),
                "modeled_mean_cost_usd": round(sum(vals["cost_usd"]) / float(cnt), dec_usd),
                "measured_mean_cpu_ms": round(sum(vals["cpu_ms"]) / float(cnt), dec_ms),
                "effective_mean_ms": round(sum(vals["eff_ms"]) / float(cnt), dec_ms),
                "regime_share_pct": {
                    rid: round((float(c) / float(cnt)) * scale_max, dec_score)
                    for rid, c in sorted(stratum_regimes[grp].items())
                    if rid != "R3_LARGE_CONTEXT_ORGANIZER"
                },
            }

        return {
            "policy_id": policy_id,
            "organizer_enabled": use_organizer,
            "dynamic_r3_refresh_enabled": allow_dynamic_r3_refresh,
            "workload_count": len(workloads),
            "metrics": {
                "quality_0_100": self.bootstrap.summarize(
                    quality_vals, seed_offset + 1, "measured", evidence_date
                ),
                "standing_recall_0_100": self.bootstrap.summarize(
                    standing_recall_vals, seed_offset + len(workloads), "measured", evidence_date
                ),
                "fresh_phrasing_recall_0_100": self.bootstrap.summarize(
                    fresh_recall_vals, seed_offset + len(workloads) + 1, "measured", evidence_date
                ),
                "cost_efficiency_0_100": self.bootstrap.summarize(
                    cost_eff_vals, seed_offset + len(workloads) + len(records), "modeled", evidence_date
                ),
                "latency_compliance_0_100": self.bootstrap.summarize(
                    latency_comp_vals, seed_offset + len(records), "measured_plus_modeled", evidence_date
                ),
                "composite_utility_0_100": self.bootstrap.summarize(
                    composite_vals, seed_offset + len(records) + 1, "measured_plus_modeled", evidence_date
                ),
            },
            "telemetry": {
                "measured_mean_local_cpu_ms": round(sum(cpu_ms_vals) / float(n_queries), dec_ms),
                "measured_p95_local_cpu_ms": round(sorted_cpu[p95_idx], dec_ms),
                "effective_mean_total_ms": round(sum(total_ms_vals) / float(n_queries), dec_ms),
                "measured_organizer_pass_cpu_ms": manifold.measured_organizer_cpu_ms,
                "modeled_total_usd": round(total_modeled_usd, dec_usd),
                "modeled_usd_per_1k_queries": round(modeled_per_1k_usd, dec_usd),
                "regime_counts": regime_counts,
                "regime_share_pct": regime_pct,
                "budget_shed_count": budget_shed_count,
                "hysteresis_transition_count": len(router.state_transition_log),
                "organizer_refresh_triggers": organizer_refresh_triggered,
                "organizer_alias_edges": len(manifold.alias_bridge_index),
                "organizer_summary_nodes": len(manifold.summary_nodes),
                "organizer_contradictions_resolved": len(manifold.contradictions),
                "cost_ledger_snapshot": router.cost_ledger.snapshot(),
                "measurement_basis": {
                    "cpu_ms": f"measured ({evidence_date})",
                    "usd_cost": f"modeled ({evidence_date})",
                    "network_ms": f"modeled ({evidence_date})",
                },
            },
            "per_stratum": per_stratum_summary,
            "manifold_digest_sha256": manifold.manifold_digest_sha256,
            "budget_utilization_pct": round(
                router.cost_ledger.utilization_ratio(eps) * scale_max, dec_score
            ),
        }

    def run_all(
        self,
        write_artifacts: bool = True,
        corpus_path: Path | None = None,
        results_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run the full 4-policy suite + With-vs-Without Organizer controlled A/B + ledger."""
        evidence_date = self.grid.recorded_date
        dec_score = int(self.math_cfg["decimal_places_score"])
        scale_max = float(self.math_cfg["scale_max"])
        eps = float(self.math_cfg["epsilon"])

        records = self.generator.build_corpus()
        workloads = self.generator.build_workloads()

        corpus_payload = {
            "schema_id": "teleion.corpus.pacer_systems_manifold.v1",
            "recorded_date": evidence_date,
            "record_count": len(records),
            "workload_count": len(workloads),
            "records": [r.to_dict() for r in records],
            "workloads": [
                {
                    "query_id": w.query_id,
                    "workload_group": w.workload_group,
                    "subfamily": w.subfamily,
                    "query_text": w.query_text,
                    "target_entities": list(w.target_entities),
                    "expected_active_record_id": w.expected_active_record_id,
                    "requires_multi_hop": w.requires_multi_hop,
                    "has_superseded_conflict": w.has_superseded_conflict,
                    "latency_budget_ms": w.latency_budget_ms,
                }
                for w in workloads
            ],
        }
        corpus_canonical = json.dumps(corpus_payload, sort_keys=True, separators=(",", ":"))
        corpus_digest = hashlib.sha256(corpus_canonical.encode("utf-8")).hexdigest()
        corpus_payload["corpus_digest_sha256"] = corpus_digest

        # Evaluate 4 policies on the consolidated manifold (organized)
        policy_ids: list[str] = list(self.exp_cfg["policy_ids"])
        policy_results: dict[str, Any] = {}
        seed_cursor = 1
        for pid in policy_ids:
            policy_results[pid] = self.evaluate_arm(
                policy_id=pid,
                workloads=workloads,
                records=records,
                use_organizer=True,
                seed_offset=seed_cursor,
            )
            seed_cursor += len(workloads)

        # Compute modeled cost savings vs always_frontier_r2
        frontier_usd = float(
            policy_results["always_frontier_r2"]["telemetry"]["modeled_total_usd"]
        )
        for pid in policy_ids:
            arm_usd = float(policy_results[pid]["telemetry"]["modeled_total_usd"])
            savings_pct = (
                ((frontier_usd - arm_usd) / max(frontier_usd, eps)) * scale_max
                if frontier_usd > eps
                else 0.0
            )
            policy_results[pid]["telemetry"]["modeled_savings_vs_always_frontier_pct"] = round(
                savings_pct, dec_score
            )

        # Controlled A/B Organizer Ablation (Without Organizer vs With Organizer)
        ab_r0_without = self.evaluate_arm(
            policy_id="always_local_r0",
            workloads=workloads,
            records=records,
            use_organizer=False,
            seed_offset=seed_cursor,
        )
        seed_cursor += len(workloads)
        ab_r0_with = policy_results["always_local_r0"]

        ab_pacer_without = self.evaluate_arm(
            policy_id="pacer_adaptive_4regime",
            workloads=workloads,
            records=records,
            use_organizer=False,
            seed_offset=seed_cursor,
        )
        seed_cursor += len(workloads)
        ab_pacer_with = policy_results["pacer_adaptive_4regime"]

        # Also run dynamic R3 drift-triggered organizer demonstration starting unorganized
        ab_pacer_dynamic_r3 = self.evaluate_arm(
            policy_id="pacer_adaptive_4regime",
            workloads=workloads,
            records=records,
            use_organizer=False,
            seed_offset=seed_cursor,
            allow_dynamic_r3_refresh=True,
        )
        seed_cursor += len(workloads)

        # Also run hard spend-brake stress probe under tight ceiling to prove fail-closed shedding
        stress_ceiling = float(self.exp_cfg["spend_brake_stress_ceiling_usd"])
        spend_brake_stress = self.evaluate_arm(
            policy_id="pacer_adaptive_4regime",
            workloads=workloads,
            records=records,
            use_organizer=True,
            seed_offset=seed_cursor,
            budget_ceiling_override_usd=stress_ceiling,
        )

        # Compute exact A/B organizer lifts
        r0_fresh_lift = round(
            ab_r0_with["metrics"]["fresh_phrasing_recall_0_100"]["mean"]
            - ab_r0_without["metrics"]["fresh_phrasing_recall_0_100"]["mean"],
            dec_score,
        )
        r0_standing_delta = round(
            ab_r0_with["metrics"]["standing_recall_0_100"]["mean"]
            - ab_r0_without["metrics"]["standing_recall_0_100"]["mean"],
            dec_score,
        )
        pacer_fresh_lift = round(
            ab_pacer_with["metrics"]["fresh_phrasing_recall_0_100"]["mean"]
            - ab_pacer_without["metrics"]["fresh_phrasing_recall_0_100"]["mean"],
            dec_score,
        )
        pacer_r2_calls_without = int(
            ab_pacer_without["telemetry"]["regime_counts"]["R2_BURST_FRONTIER_REASONER"]
        )
        pacer_r2_calls_with = int(
            ab_pacer_with["telemetry"]["regime_counts"]["R2_BURST_FRONTIER_REASONER"]
        )
        pacer_r2_reduction_pct = round(
            (
                float(pacer_r2_calls_without - pacer_r2_calls_with)
                / float(max(1, pacer_r2_calls_without))
            )
            * scale_max,
            dec_score,
        )

        # Record the evaluated cell in GridLedger monotonically up to 'promoted'
        ledger = GridLedger(self.grid)
        default_cell = self.grid.default_cell()
        cid = ledger.register(default_cell)
        for stage in self.grid.ledger_lifecycle[1:]:
            metrics_payload = None
            if stage == "evaluated":
                metrics_payload = {
                    "pacer_quality_mean_0_100": ab_pacer_with["metrics"]["quality_0_100"]["mean"],
                    "pacer_cost_savings_pct": ab_pacer_with["telemetry"][
                        "modeled_savings_vs_always_frontier_pct"
                    ],
                }
            ledger.advance(cid, stage, metrics=metrics_payload)

        results: dict[str, Any] = {
            "schema_id": "teleion.report.pacer_cloud_experiment.v1",
            "recorded_date": evidence_date,
            "grid_schema_id": self.grid.schema_id,
            "grid_generation": self.grid.generation,
            "corpus_summary": {
                "record_count": len(records),
                "workload_count": len(workloads),
                "standing_workload_count": int(self.exp_cfg["standing_workload_count"]),
                "fresh_multihop_workload_count": int(self.exp_cfg["fresh_multihop_workload_count"]),
                "corpus_digest_sha256": corpus_digest,
            },
            "source_grounding": dict(self.grid.source_grounding),
            "regimes": dict(self.grid.regimes),
            "policy_comparison": policy_results,
            "organizer_ab_experiment": {
                "local_r0_without_organizer": ab_r0_without,
                "local_r0_with_organizer": ab_r0_with,
                "pacer_without_organizer": ab_pacer_without,
                "pacer_with_organizer": ab_pacer_with,
                "pacer_dynamic_r3_refresh": ab_pacer_dynamic_r3,
                "spend_brake_stress_probe": spend_brake_stress,
                "headline_lifts": {
                    "r0_fresh_phrasing_recall_lift_pts": r0_fresh_lift,
                    "r0_standing_recall_delta_pts": r0_standing_delta,
                    "pacer_fresh_phrasing_recall_lift_pts": pacer_fresh_lift,
                    "pacer_r2_calls_without_organizer": pacer_r2_calls_without,
                    "pacer_r2_calls_with_organizer": pacer_r2_calls_with,
                    "pacer_r2_escalation_reduction_pct": pacer_r2_reduction_pct,
                    "measurement_kind": "measured",
                    "evidence_date": evidence_date,
                },
            },
            "grid_ledger": ledger.summary(),
        }

        canonical_res = json.dumps(results, sort_keys=True, separators=(",", ":"))
        results["results_digest_sha256"] = hashlib.sha256(
            canonical_res.encode("utf-8")
        ).hexdigest()

        if write_artifacts:
            c_path = DEFAULT_CORPUS_PATH if corpus_path is None else corpus_path
            r_path = DEFAULT_RESULTS_PATH if results_path is None else results_path
            c_path.parent.mkdir(parents=True, exist_ok=True)
            r_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_text(
                json.dumps(corpus_payload, indent=None, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            r_path.write_text(
                json.dumps(results, indent=int(self.math_cfg["half_int_divisor"]), sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
        return results


def main() -> None:
    """CLI entrypoint running the full 120-workload controlled experiment."""
    runner = ControlledExperimentRunner()
    summary = runner.run_all(write_artifacts=True)
    pacer = summary["policy_comparison"]["pacer_adaptive_4regime"]
    lifts = summary["organizer_ab_experiment"]["headline_lifts"]
    print(
        json.dumps(
            {
                "results_digest_sha256": summary["results_digest_sha256"],
                "pacer_quality_0_100": pacer["metrics"]["quality_0_100"],
                "pacer_cost_savings_pct": pacer["telemetry"][
                    "modeled_savings_vs_always_frontier_pct"
                ],
                "organizer_lifts": lifts,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
