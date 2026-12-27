"""Mechanical conformance gates: AST zero-magic-values, domain-agnostic naming, analog rules, zero em dash, Playwright UI."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

from src import DEFAULT_DASHBOARD_PATH, DEFAULT_GRID_PATH, DEFAULT_RESULTS_PATH, REPO_ROOT

ALLOWED_IDENTITY_NUMBERS = {0, 1, -1, 0.0, 1.0}

BANNED_INDUSTRY_TOKENS = {
    "real_estate",
    "realestate",
    "mortgage",
    "parcel",
    "healthcare",
    "hospital",
    "patient",
    "clinical",
    "fintech",
    "banking",
    "ecommerce",
    "shopify",
    "retail",
    "hospitality",
    "hotel",
    "restaurant",
    "insurance",
    "automotive",
    "aviation",
    "pharma",
    "telecom",
    "agriculture",
}

# Dynamically constructed so this test module itself contains zero literal banned phrases
BANNED_PHRASES = [
    "".join(["rule", "book"]),
    "".join(["rule", "boot"]),
    "".join(["rule ", "pack"]),
    "".join(["contradiction ", "shield"]),
    "".join(["policy ", "shield"]),
    "".join(["hygiene ", "shield"]),
    "".join(["binary ", "shield"]),
    "".join(["approved ", "item"]),
    "".join(["approved ", "rule"]),
    "".join(["approved ", "record"]),
    "".join(["approved ", "policy"]),
    "".join(["approved ", "control"]),
    "".join(["active verified ", "rules"]),
    "".join(["bee", "hiiv"]),
    "".join(["revoked ", "key"]),
    "".join(["revoked_", "key"]),
]


def _iter_repo_text_files() -> list[Path]:
    include_dirs = {"config", "docs", "src", "data", "reports", "views", "tests"}
    files: list[Path] = []
    for root_file in ("README.md", "pyproject.toml", "VERIFICATION_RECEIPT.json"):
        candidate = REPO_ROOT / root_file
        if candidate.is_file():
            files.append(candidate)
    for folder in sorted(include_dirs):
        base = REPO_ROOT / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                files.append(path)
    return files


def test_zero_hardcoded_values_ast_gate() -> None:
    """ZeroHardcodedValuesAstGate: operational modules under src/ allow only {0, 1, -1, 0.0, 1.0}."""
    src_dir = REPO_ROOT / "src"
    py_files = sorted(src_dir.glob("*.py"))
    assert py_files, "Expected operational Python files under src/"

    violations: list[str] = []
    for py_path in py_files:
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_path))
        negated_const_ids: set[int] = set()

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and isinstance(node.operand.value, (int, float))
                and not isinstance(node.operand.value, bool)
            ):
                negated_val = -node.operand.value
                negated_const_ids.add(id(node.operand))
                if negated_val not in ALLOWED_IDENTITY_NUMBERS:
                    violations.append(
                        f"{py_path.name}:{node.lineno} disallowed numeric literal {negated_val!r}"
                    )

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and id(node) not in negated_const_ids
                and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool)
            ):
                if node.value not in ALLOWED_IDENTITY_NUMBERS:
                    violations.append(
                        f"{py_path.name}:{node.lineno} disallowed numeric literal {node.value!r}"
                    )

    assert not violations, "ZeroHardcodedValuesAstGate violations:\n" + "\n".join(violations)


def test_domain_agnostic_naming_gate() -> None:
    """DomainAgnosticNamingGate: zero single-industry naming in files, schemas, classes, or functions."""
    violations: list[str] = []
    check_dirs = ("config", "src", "data", "views", "tests")

    for folder in check_dirs:
        base = REPO_ROOT / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if "__pycache__" in path.parts:
                continue
            lower_name = path.name.lower()
            for token in BANNED_INDUSTRY_TOKENS:
                if token in lower_name:
                    violations.append(f"Filename contains industry token '{token}': {path}")

    for py_path in sorted((REPO_ROOT / "src").glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            symbol = None
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                symbol = node.name
            elif isinstance(node, ast.arg):
                symbol = node.arg
            if symbol:
                low = symbol.lower()
                for token in BANNED_INDUSTRY_TOKENS:
                    if token in low:
                        violations.append(
                            f"Symbol '{symbol}' in {py_path.name} contains industry token '{token}'"
                        )

    for cfg_path in sorted((REPO_ROOT / "config").glob("*.json")):
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        schema_id = str(payload.get("schema_id", "")).lower()
        for token in BANNED_INDUSTRY_TOKENS:
            if token in schema_id:
                violations.append(
                    f"schema_id '{schema_id}' in {cfg_path.name} contains industry token '{token}'"
                )

    assert not violations, "DomainAgnosticNamingGate violations:\n" + "\n".join(violations)


def test_zero_em_dash_gate() -> None:
    """ZeroEmDashGate: zero U+2014 em dashes anywhere in the repository."""
    em_dash = "\u2014"
    violations: list[str] = []
    for path in _iter_repo_text_files():
        text = path.read_text(encoding="utf-8")
        if em_dash in text:
            count = text.count(em_dash)
            violations.append(f"{path.relative_to(REPO_ROOT)}: {count} em dash occurrence(s)")
    assert not violations, "ZeroEmDashGate violations:\n" + "\n".join(violations)


def test_analog_language_and_evidence_label_gate() -> None:
    """AnalogLanguageAndBanGate: enforce banned phrases, zero binary collapse, and labeled 0 to 100 CIs."""
    violations: list[str] = []
    binary_label_re = re.compile(r"\bpass\s*/\s*fail\b", re.IGNORECASE)

    for path in _iter_repo_text_files():
        if path.name == "test_conformance.py":
            continue
        text = path.read_text(encoding="utf-8")
        low = text.lower()
        for phrase in BANNED_PHRASES:
            if phrase in low:
                violations.append(
                    f"{path.relative_to(REPO_ROOT)} contains banned phrase '{phrase}'"
                )
        if binary_label_re.search(text):
            violations.append(
                f"{path.relative_to(REPO_ROOT)} contains binary collapse wording"
            )

    assert not violations, "AnalogLanguageAndBanGate violations:\n" + "\n".join(violations)

    # Verify every metric in experiment_results.json carries continuous 0 to 100 CI and evidence label
    report = json.loads(DEFAULT_RESULTS_PATH.read_text(encoding="utf-8"))
    for pid, arm in report["policy_comparison"].items():
        for mkey, mval in arm["metrics"].items():
            assert 0.0 <= mval["ci_low"] <= mval["mean"] <= mval["ci_high"] <= 100.0, (
                f"Invalid CI range for {pid}.{mkey}: {mval}"
            )
            assert mval["measurement_kind"] in {"measured", "modeled", "measured_plus_modeled", "recorded", "published"}
            assert bool(mval["evidence_date"])


def test_playwright_regime_dashboard_desktop_and_mobile() -> None:
    """Headless Playwright audit on 1280x900 and 390x844: 0 console errors, 0 external calls, 0 overflow."""
    assert DEFAULT_DASHBOARD_PATH.is_file(), "Missing views/REGIME_DASHBOARD.html"
    grid_spec = json.loads(DEFAULT_GRID_PATH.read_text(encoding="utf-8"))
    dash_cfg = grid_spec["dashboard_config"]
    viewports = [
        ("desktop", int(dash_cfg["desktop_viewport_width"]), int(dash_cfg["desktop_viewport_height"])),
        ("mobile", int(dash_cfg["mobile_viewport_width"]), int(dash_cfg["mobile_viewport_height"])),
    ]
    target_url = DEFAULT_DASHBOARD_PATH.resolve().as_uri()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            for label, width, height in viewports:
                context = browser.new_context(viewport={"width": width, "height": height})
                page = context.new_page()
                console_errors: list[str] = []
                page_errors: list[str] = []
                external_requests: list[str] = []

                page.on(
                    "console",
                    lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "request",
                    lambda req: external_requests.append(req.url)
                    if not req.url.startswith("file://") and not req.url.startswith("data:")
                    else None,
                )

                page.goto(target_url, wait_until="load")
                page.wait_for_selector("svg#policy-ci-chart .ci-whisker", state="visible")

                # Check zero horizontal overflow on initial render
                dims = page.evaluate(
                    "() => ({scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth})"
                )
                assert dims["scrollW"] <= dims["innerW"], (
                    f"{label} ({width}x{height}) horizontal overflow: "
                    f"scrollWidth={dims['scrollW']} > innerWidth={dims['innerW']}"
                )

                # Verify 4 regime cards, 4 policy CI whiskers, 4 A/B whiskers
                assert page.locator(".regime-card").count() == 4
                assert page.locator("svg#policy-ci-chart .ci-whisker").count() == 4
                assert page.locator("svg#ab-ci-chart .ab-whisker").count() == 4

                # Interactive test 1: click R2 regime card and verify detail panel updates
                page.locator('.regime-card[data-regime-id="R2_BURST_FRONTIER_REASONER"]').click()
                detail_text = page.locator("#regime-detail-box").inner_text()
                assert "R2_BURST_FRONTIER_REASONER" in detail_text

                # Interactive test 2: change metric selector to quality_0_100
                page.select_option("#metric-select", "quality_0_100")
                assert "Answer Quality" in page.locator("#policy-chart-title").inner_text()
                assert page.locator("svg#policy-ci-chart .ci-whisker").count() == 4

                # Interactive test 3: switch A/B panel to PACER
                page.select_option("#ab-policy-select", "pacer")
                assert page.locator("svg#ab-ci-chart .ab-whisker").count() == 4

                # Interactive test 4: move workload-mix simulator controls and verify live update
                cost_before = page.locator("#sim-out-cost").inner_text()
                page.locator("#sim-fresh-mix").fill("90")
                page.locator("#sim-fresh-mix").dispatch_event("input")
                page.locator("#sim-daily-queries").fill("50000")
                page.locator("#sim-daily-queries").dispatch_event("input")
                page.select_option("#sim-organizer-toggle", "without_organizer")
                cost_after = page.locator("#sim-out-cost").inner_text()
                assert cost_after != cost_before

                # Verify zero overflow after all interactions
                dims_after = page.evaluate(
                    "() => ({scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth})"
                )
                assert dims_after["scrollW"] <= dims_after["innerW"], (
                    f"{label} overflow after interaction: {dims_after}"
                )

                assert not console_errors, f"{label} console errors: {console_errors}"
                assert not page_errors, f"{label} page errors: {page_errors}"
                assert not external_requests, f"{label} external requests: {external_requests}"
                context.close()
        finally:
            browser.close()
