# pacer-cloud-regime-router

Standalone four-regime PACER adaptive compute router and offline large-context organizer with declarative configuration grids, exact Decimal spend-ceiling circuit breakers, hysteresis anti-flapping, controlled 120-workload evaluation, and an offline interactive HTML dashboard.

## Architecture Overview

- **Grid-First Configuration (`config/settings_grid.json`, `src/grid_runtime.py`)**: Declares every numeric threshold, token/cost rate, spend-brake cap, latency budget, bootstrap sample count, and state transition via `NodeGrid`, `ParameterBounds` (with boundary auto-expansion), `GridLedger`, and `OperationCostLedger`. Mechanically verified by `ZeroHardcodedValuesAstGate`.
- **Large-Context Organizer & Retrieval (`src/context_organizer.py`)**: Executes an offline deterministic consolidation pass (`R3_LARGE_CONTEXT_ORGANIZER`) building revision supersession DAGs (retaining older records without deletion), unigram and bigram cross-record alias bridges, 1-hop structural summaries, and corpus-wide novelty calibration, paired with real local CPU `R0`, `R1`, and `R2` execution engines.
- **Four-Regime Adaptive Router (`src/regime_router.py`)**: Cascades queries across `R0_DETERMINISTIC_LOCAL`, `R1_CPU_EDGE_MICRO`, `R2_BURST_FRONTIER_REASONER`, and drift-triggered `R3_LARGE_CONTEXT_ORGANIZER` under declarative state transitions, hysteresis cooldown, and a hard `OperationCostLedger` spend brake.
- **Controlled 120-Workload Experiment (`src/experiment_runner.py` -> `reports/experiment_results.json`)**: Evaluates 4 routing policies plus an explicit With-Organizer vs Without-Organizer controlled A/B comparison across 60 standing queries and 60 fresh-phrasing/multi-hop queries using continuous `0 to 100` metrics with seeded 95% bootstrap confidence intervals (`1,000` resamples).
- **Offline Interactive Dashboard (`src/dashboard_builder.py` -> `views/REGIME_DASHBOARD.html`)**: Zero-CDN responsive dashboard verified via headless Playwright at `1280x900` and `390x844` with zero console errors, zero external requests, and zero horizontal overflow.

## Key Verified Results (`2026-12-26`)

| Metric | Value | Evidence Class |
|---|---|---|
| PACER Adaptive 4-Regime Quality | `97.25 / 100 [95% CI: 94.89, 99.15]` | `measured (2026-12-26)` |
| Always-Local R0 Quality (same organized index) | `90.59 / 100 [95% CI: 87.30, 93.49]` | `measured (2026-12-26)` |
| PACER Modeled Cost Savings vs Always-Frontier R2 | `86.05%` (`$3.9485` vs `$28.3000` per 1K queries) | `modeled (2026-12-26)` |
| R3 Organizer Lift on Local R0 Fresh-Phrasing Recall | `+43.75 pts` (`37.50 [34.17, 40.83]` -> `81.25 [73.33, 88.33]`) | `measured (2026-12-26)` |
| R3 Organizer Standing Recall Impact on Local R0 | `+25.00 pts` (`75.00` -> `100.00`, zero degradation) | `measured (2026-12-26)` |
| R3 Organizer Reduction in PACER R2 Escalations | `-72.88%` (`59` -> `16` calls across 120 queries) | `measured (2026-12-26)` |
| Hard Spend-Brake Stress Probe (`$0.15` cap) | `$0.13422` spent, `12` fail-closed sheds, `0` overruns | `measured + modeled (2026-12-26)` |
| Savant 4M Live API Status | Offline (`SUBQ_API_KEY` absent; local hierarchical organizer active) | `recorded (2026-12-26)` |

## Quickstart

```bash
python3 -m src.experiment_runner
python3 -m src.dashboard_builder
pytest -v
```

See [docs/PACER_CLOUD_DESIGN.md](docs/PACER_CLOUD_DESIGN.md) for complete read-only source grounding, Savant 4M audit notes, and architectural details.
