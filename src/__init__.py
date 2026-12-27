"""PACER four-regime cloud compute router and large-context organizer package."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GRID_PATH = REPO_ROOT / "config" / "settings_grid.json"
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "corpus_manifest.json"
DEFAULT_RESULTS_PATH = REPO_ROOT / "reports" / "experiment_results.json"
DEFAULT_DASHBOARD_PATH = REPO_ROOT / "views" / "REGIME_DASHBOARD.html"
DEFAULT_RECEIPT_PATH = REPO_ROOT / "VERIFICATION_RECEIPT.json"
