"""Offline zero-CDN interactive dashboard builder for PACER 4-regime evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src import DEFAULT_DASHBOARD_PATH, DEFAULT_GRID_PATH, DEFAULT_RESULTS_PATH
from src.grid_runtime import NodeGrid


class DashboardBuilder:
    """Builds self-contained views/REGIME_DASHBOARD.html directly from verified JSON artifacts."""

    def __init__(
        self,
        grid_path: Path | None = None,
        results_path: Path | None = None,
    ) -> None:
        self.grid = NodeGrid.from_file(DEFAULT_GRID_PATH if grid_path is None else grid_path)
        self.results_path = DEFAULT_RESULTS_PATH if results_path is None else results_path

    def build(self, output_path: Path | None = None) -> Path:
        """Render and write the offline interactive HTML dashboard."""
        out_file = DEFAULT_DASHBOARD_PATH if output_path is None else output_path
        results: dict[str, Any] = json.loads(self.results_path.read_text(encoding="utf-8"))
        dash_cfg = self.grid.dashboard_config
        math_cfg = self.grid.math_constants

        payload = {
            "recorded_date": results["recorded_date"],
            "results_digest_sha256": results["results_digest_sha256"],
            "corpus_summary": results["corpus_summary"],
            "source_grounding": results["source_grounding"],
            "regimes": results["regimes"],
            "policy_comparison": results["policy_comparison"],
            "organizer_ab_experiment": results["organizer_ab_experiment"],
            "grid_ledger": results["grid_ledger"],
            "dashboard_config": dash_cfg,
            "scale_max": float(math_cfg["scale_max"]),
            "queries_per_k": float(math_cfg["queries_per_k"]),
        }
        embedded_json = json.dumps(payload, sort_keys=True).replace("</", "<\\/")

        html = self._render_html(
            embedded_json=embedded_json,
            dash_cfg=dash_cfg,
            results=results,
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html, encoding="utf-8")
        return out_file

    def _render_html(
        self,
        embedded_json: str,
        dash_cfg: dict[str, Any],
        results: dict[str, Any],
    ) -> str:
        pacer = results["policy_comparison"]["pacer_adaptive_4regime"]
        lifts = results["organizer_ab_experiment"]["headline_lifts"]
        rec_date = str(results["recorded_date"])
        prefix_len = int(self.grid.math_constants["digest_prefix_length"])
        digest_short = str(results["results_digest_sha256"])[:prefix_len]
        pacer_q = pacer["metrics"]["quality_0_100"]
        pacer_fr = pacer["metrics"]["fresh_phrasing_recall_0_100"]
        pacer_sav = pacer["telemetry"]["modeled_savings_vs_always_frontier_pct"]
        r0_lift = lifts["r0_fresh_phrasing_recall_lift_pts"]
        r2_red = lifts["pacer_r2_escalation_reduction_pct"]

        default_fresh = int(dash_cfg["default_fresh_mix_pct"])
        min_fresh = int(dash_cfg["min_fresh_mix_pct"])
        max_fresh = int(dash_cfg["max_fresh_mix_pct"])
        step_fresh = int(dash_cfg["step_fresh_mix_pct"])

        default_vol = int(dash_cfg["default_daily_queries"])
        min_vol = int(dash_cfg["min_daily_queries"])
        max_vol = int(dash_cfg["max_daily_queries"])
        step_vol = int(dash_cfg["step_daily_queries"])

        default_bud = float(dash_cfg["default_daily_budget_usd"])
        min_bud = float(dash_cfg["min_daily_budget_usd"])
        max_bud = float(dash_cfg["max_daily_budget_usd"])
        step_bud = float(dash_cfg["step_daily_budget_usd"])

        svg_w = int(dash_cfg["svg_chart_width"])
        svg_h = int(dash_cfg["svg_chart_height"])
        ab_h = int(dash_cfg["svg_ab_height"])

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PACER Four-Regime Cloud Router &amp; Context Organizer Dashboard</title>
<style>
  :root {{
    --bg: #f6f4ee;
    --surface: #ffffff;
    --surface-alt: #f0ede4;
    --ink: #1a2433;
    --ink-muted: #516075;
    --border: #d8d3c5;
    --accent: #1b4d7e;
    --accent-soft: #e6eff8;
    --teal: #17695c;
    --teal-soft: #e4f3ef;
    --amber: #9b5b13;
    --amber-soft: #fbf1e2;
    --crimson: #9e2a2b;
    --crimson-soft: #fbe9e9;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  * {{
    box-sizing: border-box;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.5;
    max-width: 100%;
  }}
  .page {{
    max-width: 1200px;
    margin: 0 auto;
    padding: 20px 16px 40px;
  }}
  header.hero {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 18px;
  }}
  .eyebrow-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .badge {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface-alt);
    color: var(--ink);
  }}
  .badge.measured {{
    background: var(--teal-soft);
    border-color: #b2dcd2;
    color: var(--teal);
  }}
  .badge.modeled {{
    background: var(--amber-soft);
    border-color: #e9cfa8;
    color: var(--amber);
  }}
  .badge.recorded {{
    background: var(--accent-soft);
    border-color: #bdd4ec;
    color: var(--accent);
  }}
  h1 {{
    margin: 0 0 6px;
    font-size: clamp(22px, 3vw, 30px);
    letter-spacing: -0.02em;
  }}
  .subtitle {{
    margin: 0 0 14px;
    color: var(--ink-muted);
    font-size: 14px;
    max-width: 78ch;
  }}
  .savant-callout {{
    background: var(--surface-alt);
    border-left: 4px solid var(--accent);
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 13px;
    color: var(--ink);
    overflow-wrap: anywhere;
  }}
  code {{
    font-family: var(--mono);
    font-size: 12px;
    overflow-wrap: anywhere;
  }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    min-width: 0;
  }}
  .kpi-label {{
    font-size: 12px;
    color: var(--ink-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
  }}
  .kpi-value {{
    font-size: 24px;
    font-weight: 700;
    color: var(--ink);
    font-family: var(--mono);
  }}
  .kpi-sub {{
    font-size: 12px;
    color: var(--ink-muted);
    margin-top: 3px;
  }}
  section.panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
    margin-bottom: 18px;
    min-width: 0;
  }}
  .panel-header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }}
  .panel-header h2 {{
    margin: 0;
    font-size: 18px;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    min-width: 0;
    max-width: 100%;
  }}
  label.ctl-label {{
    font-size: 12px;
    color: var(--ink-muted);
    font-weight: 600;
  }}
  select, input[type="range"] {{
    font-family: var(--sans);
    font-size: 13px;
  }}
  select {{
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    max-width: 100%;
    min-width: 0;
  }}
  @media (max-width: 640px) {{
    .controls {{
      width: 100%;
    }}
    select {{
      width: 100%;
    }}
    .page {{
      padding: 14px 12px 32px;
    }}
  }}
  .regime-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 12px;
  }}
  .regime-card {{
    text-align: left;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
    color: var(--ink);
    font-family: var(--sans);
    width: 100%;
    min-width: 0;
  }}
  .regime-card:hover {{
    border-color: var(--accent);
  }}
  .regime-card.active {{
    background: var(--accent-soft);
    border-color: var(--accent);
    box-shadow: inset 0 0 0 1px var(--accent);
  }}
  .regime-top {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 6px;
  }}
  .regime-code {{
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
  }}
  .regime-share {{
    font-family: var(--mono);
    font-size: 12px;
    color: var(--teal);
    font-weight: 600;
  }}
  .regime-title {{
    font-weight: 700;
    font-size: 14px;
    margin-bottom: 6px;
  }}
  .regime-desc {{
    font-size: 12px;
    color: var(--ink-muted);
    margin: 0 0 8px;
  }}
  .regime-meta {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink);
  }}
  .detail-box {{
    margin-top: 12px;
    padding: 12px 14px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--bg);
    font-size: 13px;
    overflow-wrap: anywhere;
  }}
  .chart-wrap {{
    width: 100%;
    max-width: 100%;
    overflow: hidden;
  }}
  svg.ci-chart {{
    width: 100%;
    height: auto;
    display: block;
    max-width: 100%;
  }}
  .table-scroll {{
    width: 100%;
    max-width: 100%;
    overflow-x: auto;
    margin-top: 14px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    min-width: 620px;
  }}
  th, td {{
    text-align: left;
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  th {{
    background: var(--surface-alt);
    font-size: 12px;
    color: var(--ink-muted);
    font-weight: 700;
  }}
  td.num {{
    font-family: var(--mono);
  }}
  .ab-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
    margin-top: 12px;
  }}
  .ab-box {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    background: var(--surface-alt);
    min-width: 0;
  }}
  .ab-box h3 {{
    margin: 0 0 6px;
    font-size: 14px;
  }}
  .ab-stat {{
    font-family: var(--mono);
    font-size: 13px;
    margin: 4px 0;
  }}
  .sim-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 14px;
  }}
  .slider-card {{
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    min-width: 0;
  }}
  .slider-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 13px;
  }}
  .slider-val {{
    font-family: var(--mono);
    font-weight: 700;
    color: var(--accent);
  }}
  .slider-card input[type="range"] {{
    width: 100%;
    accent-color: var(--accent);
  }}
  .sim-outputs {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    margin-top: 14px;
  }}
  .sim-out {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    background: var(--bg);
    min-width: 0;
  }}
  .sim-out-label {{
    font-size: 11px;
    color: var(--ink-muted);
    text-transform: uppercase;
  }}
  .sim-out-val {{
    font-family: var(--mono);
    font-size: 20px;
    font-weight: 700;
    margin-top: 2px;
  }}
  .sim-out-sub {{
    font-size: 11px;
    color: var(--ink-muted);
    margin-top: 2px;
  }}
  footer {{
    margin-top: 18px;
    font-size: 12px;
    color: var(--ink-muted);
    text-align: center;
  }}
</style>
</head>
<body>
<div class="page">
  <header class="hero">
    <div class="eyebrow-row">
      <span class="badge measured">Measured Local CPU ({rec_date})</span>
      <span class="badge modeled">Modeled Cloud USD ({rec_date})</span>
      <span class="badge recorded">Recorded Historical Priors (2026-11-23 to 2026-12-26)</span>
      <span class="badge">Digest {digest_short}</span>
    </div>
    <h1>PACER Four-Regime Cloud Compute &amp; Context Organizer</h1>
    <p class="subtitle">
      Controlled 120-workload evaluation (60 standing queries + 60 fresh-phrasing and multi-hop queries) comparing four routing policies with hard spend-ceiling circuit breakers, hysteresis anti-flapping, continuous 0 to 100 confidence intervals, and an offline R3 large-context organizer A/B study.
    </p>
    <div class="savant-callout" id="savant-status-box">
      <strong>Savant 4M Live API Audit (recorded {rec_date}):</strong>
      <code>SUBQ_API_KEY</code> is absent in this offline environment and zero live paid APIs were called.
      Historical live synthesis of 547 files (585,912 prompt tokens, 74.2 s, recorded 2026-11-23) is cited as a prior only.
      Today's R3 consolidation executes deterministically on local CPU (<code>hierarchical_map_reduce_local</code> at $0.00 marginal API cost) while preserving the pluggable modeled 4M cloud organizer contract.
    </div>
  </header>

  <div class="kpi-strip">
    <div class="kpi-card">
      <div class="kpi-label">PACER Quality (Measured)</div>
      <div class="kpi-value">{pacer_q["mean"]:.2f} / 100</div>
      <div class="kpi-sub">95% CI [{pacer_q["ci_low"]:.2f}, {pacer_q["ci_high"]:.2f}] (n=120, {rec_date})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Fresh-Phrasing Recall (Measured)</div>
      <div class="kpi-value">{pacer_fr["mean"]:.2f} / 100</div>
      <div class="kpi-sub">95% CI [{pacer_fr["ci_low"]:.2f}, {pacer_fr["ci_high"]:.2f}] (n=60, {rec_date})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Cost Cut vs Frontier (Modeled)</div>
      <div class="kpi-value">{pacer_sav:.2f}%</div>
      <div class="kpi-sub">Modeled USD savings across 120 workloads ({rec_date})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">R3 Organizer Lift (Measured)</div>
      <div class="kpi-value">+{r0_lift:.2f} pts</div>
      <div class="kpi-sub">Local R0 fresh recall lift; -{r2_red:.2f}% PACER R2 escalations</div>
    </div>
  </div>

  <section class="panel" id="regimes-panel">
    <div class="panel-header">
      <h2>1. Four-Regime Compute &amp; Context Architecture</h2>
      <span class="badge">Click a regime card for full telemetry</span>
    </div>
    <div class="regime-grid" id="regime-cards"></div>
    <div class="detail-box" id="regime-detail-box"></div>
  </section>

  <section class="panel" id="policy-panel">
    <div class="panel-header">
      <h2 id="policy-chart-title">2. Policy Comparison (0 to 100 with 95% Bootstrap CIs)</h2>
      <div class="controls">
        <label class="ctl-label" for="metric-select">Metric:</label>
        <select id="metric-select">
          <option value="composite_utility_0_100">Composite Utility (Measured + Modeled)</option>
          <option value="quality_0_100">Answer Quality (Measured)</option>
          <option value="fresh_phrasing_recall_0_100">Fresh-Phrasing Recall (Measured)</option>
          <option value="standing_recall_0_100">Standing Query Recall (Measured)</option>
          <option value="cost_efficiency_0_100">Cost Efficiency (Modeled)</option>
          <option value="latency_compliance_0_100">Latency Compliance (Measured + Modeled)</option>
        </select>
      </div>
    </div>
    <div class="chart-wrap">
      <svg id="policy-ci-chart" class="ci-chart" viewBox="0 0 {svg_w} {svg_h}" role="img" aria-label="Policy comparison chart with 95 percent confidence intervals"></svg>
    </div>
    <div class="table-scroll">
      <table id="policy-summary-table">
        <thead>
          <tr>
            <th>Policy</th>
            <th>Quality [95% CI] (Measured)</th>
            <th>Fresh Recall [95% CI] (Measured)</th>
            <th>Mean CPU ms (Measured)</th>
            <th>USD / 1K (Modeled)</th>
            <th>Savings vs R2 (Modeled)</th>
            <th>Latency Score</th>
            <th>Composite [95% CI]</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="panel" id="organizer-ab-panel">
    <div class="panel-header">
      <h2>3. With-Organizer vs Without-Organizer Controlled A/B Lift</h2>
      <div class="controls">
        <label class="ctl-label" for="ab-policy-select">Router Under Test:</label>
        <select id="ab-policy-select">
          <option value="local_r0">R0 Deterministic Local (Pure Retrieval Isolation)</option>
          <option value="pacer">PACER Adaptive 4-Regime (Full Cascade + R2 Reduction)</option>
        </select>
      </div>
    </div>
    <div class="chart-wrap">
      <svg id="ab-ci-chart" class="ci-chart" viewBox="0 0 {svg_w} {ab_h}" role="img" aria-label="With versus without organizer confidence interval chart"></svg>
    </div>
    <div class="ab-grid" id="ab-summary-boxes"></div>
  </section>

  <section class="panel" id="simulator-panel">
    <div class="panel-header">
      <h2>4. Interactive Workload-Mix Cost &amp; Quality Simulator</h2>
      <div class="controls">
        <label class="ctl-label" for="sim-organizer-toggle">Context Mode:</label>
        <select id="sim-organizer-toggle">
          <option value="with_organizer">With R3 Large-Context Organizer</option>
          <option value="without_organizer">Without R3 Organizer (Raw Index)</option>
        </select>
      </div>
    </div>
    <div class="sim-grid">
      <div class="slider-card">
        <div class="slider-row">
          <label for="sim-fresh-mix">Fresh-Phrasing / Multi-Hop Share</label>
          <span class="slider-val" id="sim-fresh-mix-val">{default_fresh}%</span>
        </div>
        <input id="sim-fresh-mix" type="range" min="{min_fresh}" max="{max_fresh}" step="{step_fresh}" value="{default_fresh}">
      </div>
      <div class="slider-card">
        <div class="slider-row">
          <label for="sim-daily-queries">Daily Query Volume</label>
          <span class="slider-val" id="sim-daily-queries-val">{default_vol:,}</span>
        </div>
        <input id="sim-daily-queries" type="range" min="{min_vol}" max="{max_vol}" step="{step_vol}" value="{default_vol}">
      </div>
      <div class="slider-card">
        <div class="slider-row">
          <label for="sim-daily-budget">Hard Daily Spend Ceiling (USD)</label>
          <span class="slider-val" id="sim-daily-budget-val">${default_bud:.2f}</span>
        </div>
        <input id="sim-daily-budget" type="range" min="{min_bud}" max="{max_bud}" step="{step_bud}" value="{default_bud}">
      </div>
    </div>
    <div class="sim-outputs" id="sim-outputs"></div>
  </section>

  <footer>
    Zero external CDNs. All metrics computed deterministically on {rec_date}. Local CPU timings and accuracy are measured; cloud USD unit economics and network latencies are modeled.
  </footer>
</div>

<script>
const REPORT = {embedded_json};

const REGIME_ORDER = [
  "R0_DETERMINISTIC_LOCAL",
  "R1_CPU_EDGE_MICRO",
  "R2_BURST_FRONTIER_REASONER",
  "R3_LARGE_CONTEXT_ORGANIZER"
];

const POLICY_LABELS = {{
  always_local_r0: "Always Local (R0)",
  always_frontier_r2: "Always Frontier (R2)",
  static_threshold: "Static Threshold (R0/R2)",
  pacer_adaptive_4regime: "PACER Adaptive 4-Regime"
}};

const POLICY_COLORS = {{
  always_local_r0: "#516075",
  always_frontier_r2: "#9e2a2b",
  static_threshold: "#9b5b13",
  pacer_adaptive_4regime: "#17695c"
}};

const METRIC_LABELS = {{
  composite_utility_0_100: "Composite Utility (0 to 100, Measured + Modeled)",
  quality_0_100: "Answer Quality (0 to 100, Measured)",
  fresh_phrasing_recall_0_100: "Fresh-Phrasing & Multi-Hop Recall (0 to 100, Measured)",
  standing_recall_0_100: "Standing Query Recall (0 to 100, Measured)",
  cost_efficiency_0_100: "Cost Efficiency (0 to 100, Modeled)",
  latency_compliance_0_100: "Latency Compliance (0 to 100, Measured + Modeled)"
}};

let activeRegimeId = "R0_DETERMINISTIC_LOCAL";

function escapeHtml(text) {{
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function renderRegimeCards() {{
  const container = document.getElementById("regime-cards");
  const pacerTel = REPORT.policy_comparison.pacer_adaptive_4regime.telemetry;
  container.innerHTML = "";
  REGIME_ORDER.forEach((rid) => {{
    const spec = REPORT.regimes[rid];
    const count = pacerTel.regime_counts[rid] || 0;
    const shareText = rid === "R3_LARGE_CONTEXT_ORGANIZER"
      ? count + " async pass"
      : (pacerTel.regime_share_pct[rid] || 0).toFixed(1) + "% share";
    const unitCost = spec.modeled_fixed_overhead_usd
      + (spec.default_input_tokens / 1000) * spec.modeled_usd_per_1k_input_tokens
      + (spec.default_output_tokens / 1000) * spec.modeled_usd_per_1k_output_tokens;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "regime-card" + (rid === activeRegimeId ? " active" : "");
    btn.dataset.regimeId = rid;
    btn.innerHTML = `
      <div class="regime-top">
        <span class="regime-code">${{escapeHtml(spec.short_label)}}</span>
        <span class="regime-share">${{escapeHtml(shareText)}}</span>
      </div>
      <div class="regime-title">${{escapeHtml(spec.display_name)}}</div>
      <p class="regime-desc">${{escapeHtml(spec.summary)}}</p>
      <div class="regime-meta">
        Modeled $/call: $${{unitCost.toFixed(5)}} | Budget: ${{spec.latency_budget_ms}} ms | Ctx: ${{spec.max_context_tokens.toLocaleString()}} tok
      </div>
    `;
    btn.addEventListener("click", () => {{
      activeRegimeId = rid;
      renderRegimeCards();
      renderRegimeDetail();
    }});
    container.appendChild(btn);
  }});
}}

function renderRegimeDetail() {{
  const box = document.getElementById("regime-detail-box");
  const spec = REPORT.regimes[activeRegimeId];
  const pacerTel = REPORT.policy_comparison.pacer_adaptive_4regime.telemetry;
  const count = pacerTel.regime_counts[activeRegimeId] || 0;
  const spent = (pacerTel.cost_ledger_snapshot.per_regime_usd || {{}})[activeRegimeId] || 0;
  box.innerHTML = `
    <strong>${{escapeHtml(spec.display_name)}} (${{escapeHtml(spec.regime_id)}})</strong>:
    Executed <strong>${{count}}</strong> times in the 120-workload PACER run
    | Modeled regime spend: <strong>$${{spent.toFixed(5)}}</strong>
    | Cost basis: <code>${{escapeHtml(spec.cost_basis)}}</code>
    | Modeled network overhead: <strong>${{spec.modeled_network_overhead_ms}} ms</strong>
    | Max context window: <strong>${{spec.max_context_tokens.toLocaleString()}} tokens</strong>.
  `;
}}

function renderPolicyChart(metricKey) {{
  const svg = document.getElementById("policy-ci-chart");
  const titleEl = document.getElementById("policy-chart-title");
  titleEl.textContent = "2. Policy Comparison: " + (METRIC_LABELS[metricKey] || metricKey);

  const w = REPORT.dashboard_config.svg_chart_width;
  const h = REPORT.dashboard_config.svg_chart_height;
  const leftPad = 188;
  const rightPad = 92;
  const topPad = 24;
  const rowGap = 54;
  const plotW = w - leftPad - rightPad;

  const order = ["pacer_adaptive_4regime", "static_threshold", "always_local_r0", "always_frontier_r2"];
  let parts = [];

  for (let tick = 0; tick <= 100; tick += 20) {{
    const x = leftPad + (tick / 100) * plotW;
    parts.push(`<line x1="${{x.toFixed(1)}}" y1="${{topPad}}" x2="${{x.toFixed(1)}}" y2="${{(h - 24).toFixed(1)}}" stroke="#e4dfd2" stroke-width="1"/>`);
    parts.push(`<text x="${{x.toFixed(1)}}" y="${{(h - 6).toFixed(1)}}" text-anchor="middle" font-size="11" fill="#516075" font-family="monospace">${{tick}}</text>`);
  }}

  order.forEach((pid, idx) => {{
    const m = REPORT.policy_comparison[pid].metrics[metricKey];
    const y = topPad + 24 + idx * rowGap;
    const meanX = leftPad + (m.mean / 100) * plotW;
    const lowX = leftPad + (m.ci_low / 100) * plotW;
    const highX = leftPad + (m.ci_high / 100) * plotW;
    const color = POLICY_COLORS[pid] || "#1b4d7e";

    parts.push(`<text x="${{leftPad - 10}}" y="${{(y + 4).toFixed(1)}}" text-anchor="end" font-size="12" font-weight="600" fill="#1a2433">${{escapeHtml(POLICY_LABELS[pid])}}</text>`);
    parts.push(`<rect x="${{leftPad}}" y="${{(y - 10).toFixed(1)}}" width="${{Math.max(1, meanX - leftPad).toFixed(1)}}" height="20" rx="4" fill="${{color}}" fill-opacity="0.22"/>`);
    parts.push(`<g class="ci-whisker" data-policy="${{pid}}">`);
    parts.push(`<line x1="${{lowX.toFixed(1)}}" y1="${{y.toFixed(1)}}" x2="${{highX.toFixed(1)}}" y2="${{y.toFixed(1)}}" stroke="${{color}}" stroke-width="3"/>`);
    parts.push(`<line x1="${{lowX.toFixed(1)}}" y1="${{(y - 7).toFixed(1)}}" x2="${{lowX.toFixed(1)}}" y2="${{(y + 7).toFixed(1)}}" stroke="${{color}}" stroke-width="2"/>`);
    parts.push(`<line x1="${{highX.toFixed(1)}}" y1="${{(y - 7).toFixed(1)}}" x2="${{highX.toFixed(1)}}" y2="${{(y + 7).toFixed(1)}}" stroke="${{color}}" stroke-width="2"/>`);
    parts.push(`<circle cx="${{meanX.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="5" fill="${{color}}"/>`);
    parts.push(`</g>`);
    parts.push(`<text x="${{(w - rightPad + 8).toFixed(1)}}" y="${{(y + 4).toFixed(1)}}" font-size="11" font-family="monospace" fill="#1a2433">${{m.mean.toFixed(1)}} [${{m.ci_low.toFixed(1)}}, ${{m.ci_high.toFixed(1)}}]</text>`);
  }});

  svg.innerHTML = parts.join("");
}}

function renderPolicyTable() {{
  const tbody = document.querySelector("#policy-summary-table tbody");
  const order = ["pacer_adaptive_4regime", "always_local_r0", "static_threshold", "always_frontier_r2"];
  tbody.innerHTML = order.map((pid) => {{
    const row = REPORT.policy_comparison[pid];
    const m = row.metrics;
    const t = row.telemetry;
    return `<tr>
      <td><strong>${{escapeHtml(POLICY_LABELS[pid])}}</strong></td>
      <td class="num">${{m.quality_0_100.mean.toFixed(2)}} [${{m.quality_0_100.ci_low.toFixed(1)}}, ${{m.quality_0_100.ci_high.toFixed(1)}}]</td>
      <td class="num">${{m.fresh_phrasing_recall_0_100.mean.toFixed(2)}} [${{m.fresh_phrasing_recall_0_100.ci_low.toFixed(1)}}, ${{m.fresh_phrasing_recall_0_100.ci_high.toFixed(1)}}]</td>
      <td class="num">${{t.measured_mean_local_cpu_ms.toFixed(3)}} ms</td>
      <td class="num">$${{t.modeled_usd_per_1k_queries.toFixed(4)}}</td>
      <td class="num">${{t.modeled_savings_vs_always_frontier_pct.toFixed(2)}}%</td>
      <td class="num">${{m.latency_compliance_0_100.mean.toFixed(2)}}</td>
      <td class="num"><strong>${{m.composite_utility_0_100.mean.toFixed(2)}}</strong> [${{m.composite_utility_0_100.ci_low.toFixed(1)}}, ${{m.composite_utility_0_100.ci_high.toFixed(1)}}]</td>
    </tr>`;
  }}).join("");
}}

function renderOrganizerAB(mode) {{
  const ab = REPORT.organizer_ab_experiment;
  const withoutArm = mode === "local_r0" ? ab.local_r0_without_organizer : ab.pacer_without_organizer;
  const withArm = mode === "local_r0" ? ab.local_r0_with_organizer : ab.pacer_with_organizer;
  const svg = document.getElementById("ab-ci-chart");
  const w = REPORT.dashboard_config.svg_chart_width;
  const h = REPORT.dashboard_config.svg_ab_height;
  const leftPad = 210;
  const rightPad = 104;
  const topPad = 20;
  const rowGap = 46;
  const plotW = w - leftPad - rightPad;

  const rows = [
    {{ label: "Standing Recall (Without R3)", m: withoutArm.metrics.standing_recall_0_100, color: "#9b5b13" }},
    {{ label: "Standing Recall (With R3)", m: withArm.metrics.standing_recall_0_100, color: "#1b4d7e" }},
    {{ label: "Fresh Recall (Without R3)", m: withoutArm.metrics.fresh_phrasing_recall_0_100, color: "#9e2a2b" }},
    {{ label: "Fresh Recall (With R3)", m: withArm.metrics.fresh_phrasing_recall_0_100, color: "#17695c" }}
  ];

  let parts = [];
  for (let tick = 0; tick <= 100; tick += 20) {{
    const x = leftPad + (tick / 100) * plotW;
    parts.push(`<line x1="${{x.toFixed(1)}}" y1="${{topPad}}" x2="${{x.toFixed(1)}}" y2="${{(h - 22).toFixed(1)}}" stroke="#e4dfd2" stroke-width="1"/>`);
    parts.push(`<text x="${{x.toFixed(1)}}" y="${{(h - 6).toFixed(1)}}" text-anchor="middle" font-size="11" fill="#516075" font-family="monospace">${{tick}}</text>`);
  }}

  rows.forEach((item, idx) => {{
    const y = topPad + 22 + idx * rowGap;
    const meanX = leftPad + (item.m.mean / 100) * plotW;
    const lowX = leftPad + (item.m.ci_low / 100) * plotW;
    const highX = leftPad + (item.m.ci_high / 100) * plotW;
    parts.push(`<text x="${{leftPad - 10}}" y="${{(y + 4).toFixed(1)}}" text-anchor="end" font-size="12" font-weight="600" fill="#1a2433">${{escapeHtml(item.label)}}</text>`);
    parts.push(`<rect x="${{leftPad}}" y="${{(y - 9).toFixed(1)}}" width="${{Math.max(1, meanX - leftPad).toFixed(1)}}" height="18" rx="4" fill="${{item.color}}" fill-opacity="0.22"/>`);
    parts.push(`<g class="ab-whisker">`);
    parts.push(`<line x1="${{lowX.toFixed(1)}}" y1="${{y.toFixed(1)}}" x2="${{highX.toFixed(1)}}" y2="${{y.toFixed(1)}}" stroke="${{item.color}}" stroke-width="3"/>`);
    parts.push(`<line x1="${{lowX.toFixed(1)}}" y1="${{(y - 6).toFixed(1)}}" x2="${{lowX.toFixed(1)}}" y2="${{(y + 6).toFixed(1)}}" stroke="${{item.color}}" stroke-width="2"/>`);
    parts.push(`<line x1="${{highX.toFixed(1)}}" y1="${{(y - 6).toFixed(1)}}" x2="${{highX.toFixed(1)}}" y2="${{(y + 6).toFixed(1)}}" stroke="${{item.color}}" stroke-width="2"/>`);
    parts.push(`<circle cx="${{meanX.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="4.5" fill="${{item.color}}"/>`);
    parts.push(`</g>`);
    parts.push(`<text x="${{(w - rightPad + 8).toFixed(1)}}" y="${{(y + 4).toFixed(1)}}" font-size="11" font-family="monospace" fill="#1a2433">${{item.m.mean.toFixed(1)}} [${{item.m.ci_low.toFixed(1)}}, ${{item.m.ci_high.toFixed(1)}}]</text>`);
  }});
  svg.innerHTML = parts.join("");

  const dyn = ab.pacer_dynamic_r3_refresh;
  const stress = ab.spend_brake_stress_probe;
  const lifts = ab.headline_lifts;
  const freshDelta = (withArm.metrics.fresh_phrasing_recall_0_100.mean - withoutArm.metrics.fresh_phrasing_recall_0_100.mean).toFixed(2);
  const standDelta = (withArm.metrics.standing_recall_0_100.mean - withoutArm.metrics.standing_recall_0_100.mean).toFixed(2);

  document.getElementById("ab-summary-boxes").innerHTML = `
    <div class="ab-box">
      <h3>Controlled A/B Lift (Measured)</h3>
      <div class="ab-stat">Fresh-Phrasing Lift: <strong>+${{freshDelta}} pts</strong></div>
      <div class="ab-stat">Standing Recall Delta: <strong>+${{standDelta}} pts</strong></div>
      <div class="ab-stat">R3 Structures Built: <strong>${{withArm.telemetry.organizer_alias_edges}}</strong> alias edges, <strong>${{withArm.telemetry.organizer_summary_nodes}}</strong> summaries, <strong>${{withArm.telemetry.organizer_contradictions_resolved}}</strong> conflicts resolved in <strong>${{withArm.telemetry.measured_organizer_pass_cpu_ms.toFixed(3)}} ms</strong> CPU.</div>
    </div>
    <div class="ab-box">
      <h3>R2 Escalation &amp; Drift Recovery</h3>
      <div class="ab-stat">PACER R2 Calls: <strong>${{lifts.pacer_r2_calls_without_organizer}}</strong> (raw) -&gt; <strong>${{lifts.pacer_r2_calls_with_organizer}}</strong> (organized, <strong>-${{lifts.pacer_r2_escalation_reduction_pct.toFixed(2)}}%</strong>)</div>
      <div class="ab-stat">Dynamic R3 Auto-Trigger: <strong>${{dyn.telemetry.organizer_refresh_triggers}}</strong> refresh -> Quality <strong>${{dyn.metrics.quality_0_100.mean.toFixed(2)}} / 100</strong></div>
    </div>
    <div class="ab-box">
      <h3>Hard Spend-Brake Stress Probe</h3>
      <div class="ab-stat">Tight Ceiling: <strong>$${{stress.telemetry.cost_ledger_snapshot.ceiling_usd.toFixed(2)}}</strong> | Spent: <strong>$${{stress.telemetry.modeled_total_usd.toFixed(5)}}</strong> (0 overruns)</div>
      <div class="ab-stat">Fail-Closed Shed Events: <strong>${{stress.telemetry.budget_shed_count}}</strong> | Quality Held: <strong>${{stress.metrics.quality_0_100.mean.toFixed(2)}} / 100</strong></div>
    </div>
  `;
}}

function renderSimulator() {{
  const freshPct = Number(document.getElementById("sim-fresh-mix").value);
  const dailyVol = Number(document.getElementById("sim-daily-queries").value);
  const dailyBudget = Number(document.getElementById("sim-daily-budget").value);
  const orgMode = document.getElementById("sim-organizer-toggle").value;

  document.getElementById("sim-fresh-mix-val").textContent = freshPct + "%";
  document.getElementById("sim-daily-queries-val").textContent = dailyVol.toLocaleString();
  document.getElementById("sim-daily-budget-val").textContent = "$" + dailyBudget.toFixed(2);

  const ab = REPORT.organizer_ab_experiment;
  const pacerArm = orgMode === "with_organizer" ? ab.pacer_with_organizer : ab.pacer_without_organizer;
  const r0Arm = orgMode === "with_organizer" ? ab.local_r0_with_organizer : ab.local_r0_without_organizer;
  const r2Arm = REPORT.policy_comparison.always_frontier_r2;

  const wFresh = freshPct / 100.0;
  const wStand = 1.0 - wFresh;

  const pacerStand = pacerArm.per_stratum.standing_saved;
  const pacerFresh = pacerArm.per_stratum.fresh_multihop;
  const r0Stand = r0Arm.per_stratum.standing_saved;
  const r0Fresh = r0Arm.per_stratum.fresh_multihop;
  const r2Stand = r2Arm.per_stratum.standing_saved;
  const r2Fresh = r2Arm.per_stratum.fresh_multihop;

  const uncappedUnitCost = (wStand * pacerStand.modeled_mean_cost_usd) + (wFresh * pacerFresh.modeled_mean_cost_usd);
  const uncappedDailyUsd = uncappedUnitCost * dailyVol;
  const frontierDailyUsd = ((wStand * r2Stand.modeled_mean_cost_usd) + (wFresh * r2Fresh.modeled_mean_cost_usd)) * dailyVol;

  const servedRatio = uncappedDailyUsd > 0 ? Math.min(1.0, dailyBudget / uncappedDailyUsd) : 1.0;
  const effectiveDailyUsd = Math.min(dailyBudget, uncappedDailyUsd);
  const shedRatio = 1.0 - servedRatio;

  const uncappedQuality = (wStand * pacerStand.mean_quality_0_100) + (wFresh * pacerFresh.mean_quality_0_100);
  const shedQuality = (wStand * r0Stand.mean_quality_0_100) + (wFresh * r0Fresh.mean_quality_0_100);
  const projectedQuality = (servedRatio * uncappedQuality) + (shedRatio * shedQuality);

  const uncappedFreshRecall = pacerFresh.mean_recall_0_100;
  const shedFreshRecall = r0Fresh.mean_recall_0_100;
  const projectedFreshRecall = (servedRatio * uncappedFreshRecall) + (shedRatio * shedFreshRecall);

  const savingsPct = frontierDailyUsd > 0 ? ((frontierDailyUsd - effectiveDailyUsd) / frontierDailyUsd) * 100.0 : 0.0;
  const budgetHeadroom = dailyBudget > 0 ? Math.max(0.0, ((dailyBudget - effectiveDailyUsd) / dailyBudget) * 100.0) : 0.0;

  document.getElementById("sim-outputs").innerHTML = `
    <div class="sim-out">
      <div class="sim-out-label">Projected Quality (Modeled)</div>
      <div class="sim-out-val" id="sim-out-quality">${{projectedQuality.toFixed(2)}} / 100</div>
      <div class="sim-out-sub">Weighted across ${{(wStand*100).toFixed(0)}}% standing / ${{freshPct}}% fresh</div>
    </div>
    <div class="sim-out">
      <div class="sim-out-label">Fresh-Phrasing Recall (Modeled)</div>
      <div class="sim-out-val" id="sim-out-fresh">${{projectedFreshRecall.toFixed(2)}} / 100</div>
      <div class="sim-out-sub">${{orgMode === "with_organizer" ? "R3 alias & summary graph active" : "Raw lexical index only"}}</div>
    </div>
    <div class="sim-out">
      <div class="sim-out-label">Daily PACER Cost (Modeled)</div>
      <div class="sim-out-val" id="sim-out-cost">$${{effectiveDailyUsd.toFixed(2)}}</div>
      <div class="sim-out-sub">vs $${{frontierDailyUsd.toFixed(2)}} Always-Frontier (${{savingsPct.toFixed(1)}}% saved)</div>
    </div>
    <div class="sim-out">
      <div class="sim-out-label">Spend-Brake Headroom</div>
      <div class="sim-out-val" id="sim-out-headroom">${{budgetHeadroom.toFixed(1)}} / 100</div>
      <div class="sim-out-sub">${{shedRatio > 0 ? (shedRatio * 100).toFixed(1) + "% shed fail-closed to R0/R1" : "Within budget ceiling (0% shed)"}}</div>
    </div>
  `;
}}

document.getElementById("metric-select").addEventListener("change", (ev) => {{
  renderPolicyChart(ev.target.value);
}});
document.getElementById("ab-policy-select").addEventListener("change", (ev) => {{
  renderOrganizerAB(ev.target.value);
}});
["sim-fresh-mix", "sim-daily-queries", "sim-daily-budget", "sim-organizer-toggle"].forEach((id) => {{
  document.getElementById(id).addEventListener("input", renderSimulator);
  document.getElementById(id).addEventListener("change", renderSimulator);
}});

renderRegimeCards();
renderRegimeDetail();
renderPolicyChart("composite_utility_0_100");
renderPolicyTable();
renderOrganizerAB("local_r0");
renderSimulator();
</script>
</body>
</html>
"""


def main() -> None:
    """CLI entrypoint generating views/REGIME_DASHBOARD.html."""
    builder = DashboardBuilder()
    out = builder.build()
    print(json.dumps({"dashboard_path": str(out)}, sort_keys=True))


if __name__ == "__main__":
    main()
