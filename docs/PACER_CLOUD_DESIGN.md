# PACER Four-Regime Cloud Compute & Large-Context Organizer Design

Date: 2026-12-26 (offline verified repository `pacer-cloud-regime-router`).
Every quantitative claim in this document carries an explicit evidence class (`recorded`, `measured`, `modeled`, or `published`) and date. All scoring dimensions use continuous `0 to 100` analog scales with 95% bootstrap confidence intervals.

## 1. Read-Only Source Grounding & Historical Priors

This architecture was grounded read-only against primary local program records before writing code:

1. **PACER Core Program Map** (`./adaptive-models/PACER_MAP.md`, `recorded 2026-11-29`):
   - Defines PACER as one shared loop across three architectures: Way A (in-model recurrent MoE picking 2 of 8 experts with stop head and short/long prefill memory), Way B (harness MoE routing across tools, skills, solvers, checkers, and small models with task re-anchoring), and Hybrid (shared task profile and compute budget), plus a slower `+1` outer learning loop.
2. **PACER Local Queue & Cloud State Priors** (`./pacer/README.md`, `recorded 2026-11-29`; `./pacer/CLOUD_STATE_2026-11-30.md`, `recorded 2026-11-30`, preliminary cloud priors):
   - Way B harness MoE (5 seeds, cloud preliminary): learned router with plan-following scored `0.858` at `0.22 ms/item` versus fixed chain `HB3` at `0.747` and `0.49 ms/item` (`+0.111 [+0.099, +0.122]`); a simple plan-following rule scored `0.839` at `0.19 ms/item`.
   - Way B MIP solver lane (`360` generated instances, 3 fold seeds, cloud preliminary): millisecond routing closed `78%` of the single-solver-to-oracle gap on familiar types (`27%` held-out), and escalating only the `9%` of failed instances to a projected `30 s` agent achieved `3.64 s` mean latency versus `35.86 s` asking the agent first (oracle `2.67 s`).
   - Operational constraints recorded on `2026-11-30`: cloud shared storage hit its `10.24 GB` (`10,737,422,693` bytes) ceiling, and local host CPU load made cloud offloading and strict receipt/budget accounting mandatory.
3. **Selective Escalation Proof on Live A100 Patch Critic** (`v13_v2_live_a100_critic_savant4m_and_multi_pool_report.md`, `recorded 2026-11-24`):
   - Unconditional frontier/critic invocation across `43` strictly held-out unseen tasks reduced completed repairs from `15/43` (`34.88%`) to `11/43` (`25.58%`).
   - Selective tie-only routing (`Arm 7`) lifted held-out repairs to `16/43` (`37.21%`, `0` regressions) while cutting critic calls by `72.3%` (`138` vs `498`). This directly motivates PACER's selective confidence-gated escalation rather than unconditional frontier routing.
4. **Fresh-Phrasing Retrieval Collapse** (`NORTH_STAR_EXPERIMENT.md`, `recorded 2026-12-26`; `idea303_savant_4m_decision_catalog_record.json`, `recorded 2026-11-24`):
   - Public searches recorded `20/20` (`100%`) hits on stored wording (`queries-fresh.jsonl`) but `0/20` (`0%`) hits on fresh phrasing from someone who had not seen the stored wording; offline retrieval found `43/66` (`65.2%`) first answers (`scoped.json`).
   - In `IDEA-303` (`496` catalog records, `recorded 2026-11-24`), hybrid retrieval alone scored `25.0%` and missed zero-lexical-overlap (`nolima_zero_lexical_overlap`) tasks.

## 2. Honest Savant 4M Live Access Audit (`recorded 2026-12-26`)

| Dimension | Evidence Class & Date | Exact Verified Status |
|---|---|---|
| Historical live Savant 1.4 synthesis | `recorded 2026-11-23` | `savant_4m_full_workspace_and_30usd_santa_vs_squares.md` packed `547` shimmed workspace files (`585,912` prompt tokens, `16,384` completion tokens, `74.2 s` wall time) via `subq-savant-1.4`. |
| Historical `$30` Modal ROI figures | `modeled 2026-11-23` (partially calibrated `recorded 2026-11-24`) | Savant itself explicitly labeled Santa (`-220` steps realistic = `10.2%` of `2,166` gap) and Squares (`-0.00030` realistic = `0.57%` of `0.05254` gap) as **modeled** planning numbers; free TPU/CPU compute later matched Squares at `-0.000296` (`recorded 2026-11-24`). |
| Live Savant 4M API access today | `recorded 2026-12-26` | **Not available in this offline session.** `SUBQ_API_KEY` is intentionally kept ephemeral (`subq_savant_4m_frontier_architect.py` never persists it) and is absent from both `os.environ` and `.env` files. Zero live paid APIs were called. |
| Active R3 Organizer backend today | `measured 2026-12-26` | `LargeContextOrganizer` runs deterministically on local CPU (`hierarchical_map_reduce_local`) at `$0.00` marginal API spend (`3.162 ms` measured consolidation over `120` records) while exposing the exact pluggable contract and modeled cost ledger for `long_context_4m_cloud` whenever ephemeral API access is provisioned. |

## 3. Four-Regime Cloud Compute & Context Architecture

Every threshold, token rate, latency budget, hysteresis margin, and state transition is declared inside `config/settings_grid.json` (`NodeGrid`, `ParameterBounds`, `GridLedger`) and resolved through `src/grid_runtime.py` with zero hardcoded operational literals.

| Regime | Execution Mode | Modeled Unit Cost (2026-12-26) | Latency Budget | Context Limit | Role in PACER Cascade |
|---|---|---:|---:|---:|---|
| `R0_DETERMINISTIC_LOCAL` | `measured_local_cpu` | `$0.00000 / req` (`recorded` zero API) | `15.0 ms` | `8,192` tok | Pure-stdlib BM25 + bigram alias postings + active revision lookup. Answers high-confidence queries (`>= 82/100`, contention `< 35/100`) directly in `< 2 ms` local CPU. |
| `R1_CPU_EDGE_MICRO` | `measured_cpu_plus_modeled_edge` | `$0.00044 / req` (`modeled`) | `120.0 ms` | `32,768` tok | Ultra-low-cost CPU micro-worker (`AWS_PROFILE=baltor-grant` CPU credits or local CPU pool) performing orthogonal 4-axis reranking (`Relevance`, `Reliability`, `Freshness`, `Novelty`), explicit supersession filtering, and 1-hop dependency walk. |
| `R2_BURST_FRONTIER_REASONER` | `measured_verifier_plus_modeled_cloud` | `$0.02830 / req` (`modeled`) | `1,800.0 ms` | `128,000` tok | Selective deep lineage & transitive 2-hop BFS cross-verification escalated strictly when post-R1 confidence falls below the grid-configured usable floor (`default 70.0/100`, adjusted by hysteresis) AND `OperationCostLedger` budget allows. |
| `R3_LARGE_CONTEXT_ORGANIZER` | `measured_local_mapreduce_or_modeled_4m` | `$0.00` local map-reduce (`measured`); `$0.10750 / 36K-tok pass` (`modeled` 4M cloud) | `8,500.0 ms` async | `4,000,000` tok | Asynchronous consolidation pass resolving revision supersession DAGs (retaining history without deletion), constructing unigram+bigram cross-record alias bridges, materializing 1-hop structural summaries, and tagging corpus-wide novelty so R0/R1 handle fresh phrasings accurately. |

### Declarative State Machine, Hysteresis & Hard Spend Brake

All router states (`CALM_LOCAL`, `ELEVATED_BURST`, `BUDGET_CONSERVE`, `BUDGET_SHED_CLOSED`, `ORGANIZER_REFRESHING`) and every permitted transition live in `config/settings_grid.json["state_machine"]` and are enforced fail-closed by `AdaptiveRegimeRouter._transition_state()`:

- **Hysteresis Anti-Flapping:** Once an escalation enters `ELEVATED_BURST`, the router requires `hysteresis_cooldown_steps = 3` consecutive calm observations above `usable_confidence_floor_0_100 + hysteresis_margin_0_100` (`70.0 + 6.0 = 76.0/100`) before cooling down back to `CALM_LOCAL`.
- **Budget Conservation & Hard Circuit Breaker (`OperationCostLedger`):** Exact `Decimal` spend accounting checks `can_afford(cost_usd)` before every R1, R2, or cloud R3 call. Inside the final `burst_reserve_ratio = 15%` reserve band, the router transitions to `BUDGET_CONSERVE` and tightens the escalation floor by `14.0` points. Once remaining budget cannot cover the next R2 call, the router trips fail-closed into `BUDGET_SHED_CLOSED`, refuses all R2 calls (`0` overruns), sheds cleanly to R1/R0, logs a shed event, and reflects the degraded confidence transparently (`-8.0` pts).
- **Drift-Triggered R3 Refresh:** When rolling local R0 confidence over `organizer_drift_window_queries = 16` queries drops below `organizer_freshness_trigger_0_100 = 66.0/100`, PACER dispatches an asynchronous `R3_LARGE_CONTEXT_ORGANIZER` pass automatically.

## 4. Controlled 120-Workload Experiment Results (`measured` + `modeled`, `2026-12-26`)

To enforce single-factor isolation (preventing Organizer gains from confounding Router attribution), the primary 4-policy comparison evaluates all four routing policies on the identical consolidated `120`-record manifold across `120` workloads (`60` standing queries: `30` direct + `30` superseded-conflict; `60` fresh-phrasing/multi-hop queries: `30` synonym-shift paraphrases + `15` direct 1-hop + `15` transitive 2-hop chains). A separate controlled A/B experiment then isolates the exact contribution of `R3_LARGE_CONTEXT_ORGANIZER` on both `always_local_r0` and `pacer_adaptive_4regime`.

### 4.1 Four-Policy Controlled Comparison (`n = 120`, 1,000 bootstrap resamples, 95% CI)

| Policy | Quality (`measured`, 0-100) | Standing Recall (`measured`, 0-100) | Fresh-Phrasing Recall (`measured`, 0-100) | Mean CPU ms (`measured`) | USD / 1K Queries (`modeled`) | Savings vs R2 (`modeled`) | Latency Compliance (`measured+modeled`) | Composite Utility (`measured+modeled`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pacer_adaptive_4regime`** | **`97.25 [94.89, 99.15]`** | **`100.00 [100.00, 100.00]`** | **`95.83 [90.83, 100.00]`** | `2.048 ms` | **`$3.9485`** | **`86.05%`** | **`100.00`** | **`96.02 [93.85, 97.69]`** |
| `always_local_r0` | `90.59 [87.30, 93.49]` | `100.00 [100.00, 100.00]` | `81.25 [73.33, 88.33]` | `1.870 ms` | `$0.0000` | `100.00%` | `100.00` | `93.42 [90.94, 95.43]` |
| `static_threshold` | `96.48 [93.96, 98.41]` | `100.00 [100.00, 100.00]` | `94.58 [89.17, 98.75]` | `2.032 ms` | `$11.3200` | `60.00%` | `75.62` | `88.44 [85.51, 91.17]` |
| `always_frontier_r2` | `97.28 [95.20, 98.84]` | `100.00 [100.00, 100.00]` | `96.25 [91.25, 100.00]` | `2.135 ms` | `$28.3000` | `0.00%` | `51.23` | `76.54 [74.90, 77.98]` |

- **PACER 4-Regime Traffic Split (`measured 2026-12-26`):** `R0 = 72` (`60.0%`), `R1 = 32` (`26.7%`), `R2 = 16` (`13.3%`), `R3 = 1` offline consolidation pass (`3.162 ms` local CPU).
- **Non-Overlapping Confidence Separation:** `pacer_adaptive_4regime` exceeds `always_local_r0` on Quality (`97.25 [94.89, 99.15]` vs `90.59 [87.30, 93.49]`) and Fresh-Phrasing Recall (`95.83 [90.83, 100.00]` vs `81.25 [73.33, 88.33]`) with strictly non-overlapping 95% CIs while matching `always_frontier_r2` at `86.05%` lower modeled cost and `65.12%` lower modeled cost than `static_threshold`.

### 4.2 Controlled With-Organizer vs Without-Organizer A/B Study (`measured 2026-12-26`)

| Arm | Standing Recall (`measured`, 0-100) | Fresh-Phrasing Recall (`measured`, 0-100) | Quality (`measured`, 0-100) | R2 Burst Calls | Modeled Total USD (`120` q) |
|---|---:|---:|---:|---:|---:|
| `local_r0_without_organizer` | `75.00 [69.17, 81.67]` | `37.50 [34.17, 40.83]` | `51.41 [46.96, 55.94]` | `0` | `$0.00000` |
| **`local_r0_with_organizer`** | **`100.00 [100.00, 100.00]`** | **`81.25 [73.33, 88.33]`** | **`90.59 [87.30, 93.49]`** | `0` | `$0.00000` |
| `pacer_without_organizer` | `100.00 [100.00, 100.00]` | `87.50 [80.00, 93.75]` | `93.84 [90.19, 96.70]` | `59` | `$1.72226` |
| **`pacer_with_organizer`** | **`100.00 [100.00, 100.00]`** | **`95.83 [90.83, 100.00]`** | **`97.25 [94.89, 99.15]`** | **`16`** | **`$0.47382`** |
| `pacer_dynamic_r3_refresh` | `100.00 [100.00, 100.00]` | `95.83 [91.25, 100.00]` | `97.58 [95.15, 99.45]` | `21` (`1` R3 trigger) | `$0.63065` |
| `spend_brake_stress_probe` (`$0.15` cap) | `100.00 [100.00, 100.00]` | `83.33 [75.00, 90.42]` | `93.01 [89.72, 95.96]` | `4` (`12` shed, `0` overruns) | `$0.13422` |

- **Headline Organizer Lifts (`measured 2026-12-26`):**
  - Pure local `R0` Fresh-Phrasing Recall jumps **`+43.75` points** (`37.50 [34.17, 40.83]` -> `81.25 [73.33, 88.33]`, strictly non-overlapping 95% CIs) while Standing Recall improves **`+25.00` points** (`75.00` -> `100.00`, zero degradation).
  - Full `pacer_adaptive_4regime` cuts R2 burst escalations by **`72.88%`** (`59` -> `16` calls) and modeled cloud cost by **`72.49%`** (`$1.72226` -> `$0.47382`) while lifting Fresh-Phrasing Recall **`+8.33` points** (`87.50` -> `95.83`).
  - All `24` supersession conflicts are resolved while preserving superseded history, `440` unigram/bigram alias bridge edges and `24` structural summaries are materialized in `3.162 ms` local CPU.
