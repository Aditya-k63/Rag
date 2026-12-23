"""Regression gate for the RAG eval suite.

Compares a candidate run against a committed baseline and enforces absolute
floors from ``evals/config.json``. Exit code 0 means the gate passed (a PR may
merge), exit code 1 means a regression or a floor breach (block the merge).

The comparison itself is a pure function so it can be tested without a
database, an LLM or a network connection.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

DEFAULT_TOLERANCE = 0.05

# Bookkeeping keys that must never be treated as scores.
NON_METRIC_KEYS = {"count", "latency_ms", "latency_s", "chunks_used"}


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _fmt(value: Any) -> str:
    return "  n/a " if not _is_number(value) else f"{value:.4f}"


def compare(
    baseline: dict[str, Any] | None,
    candidate: dict[str, Any],
    thresholds: dict[str, float] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    fail_on_nan: bool = False,
) -> tuple[bool, list[str]]:
    """Return ``(passed, report_lines)`` for one candidate run."""
    baseline_metrics = (baseline or {}).get("metrics", {}) or {}
    candidate_metrics = candidate.get("metrics", {}) or {}
    thresholds = thresholds or {}
    lines: list[str] = []
    passed = True

    names = sorted(set(baseline_metrics) | set(candidate_metrics))
    for name in names:
        if name in NON_METRIC_KEYS:
            continue

        before = baseline_metrics.get(name)
        after = candidate_metrics.get(name)

        if after is not None and not _is_number(after):
            # A non-numeric score means the report is malformed, not that the
            # judge was flaky: never let that pass silently.
            lines.append(f"{name:>18}: {_fmt(before)} -> {after!r} [FAIL, not a number]")
            passed = False
            continue

        if after is None:
            lines.append(f"{name:>18}: {_fmt(before)} ->   n/a  [WARN, not evaluated]")
            continue

        if isinstance(after, float) and math.isnan(after):
            lines.append(f"{name:>18}: {_fmt(before)} ->   NaN  [{'FAIL' if fail_on_nan else 'WARN'}]")
            if fail_on_nan:
                passed = False
            continue

        delta = after - before if _is_number(before) else None
        verdict = "PASS"
        if delta is not None and delta < -tolerance:
            verdict = "FAIL"
            passed = False

        floor = thresholds.get(name)
        floor_note = ""
        if _is_number(floor):
            floor_note = f", floor {floor:.2f}"
            if after < floor:
                verdict = "FAIL"
                passed = False

        delta_note = "" if delta is None else f" (delta {delta:+.4f})"
        lines.append(
            f"{name:>18}: {_fmt(before)} -> {_fmt(after)}{delta_note} "
            f"[{verdict}, tolerance -{tolerance:.2f}{floor_note}]"
        )

    return passed, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval regression gate (baseline vs candidate)")
    parser.add_argument("--baseline", default="evals/baseline.json")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--config", default="evals/config.json")
    parser.add_argument("--tolerance", type=float, default=None)
    args = parser.parse_args(argv)

    candidate = load_json(args.candidate)
    baseline_path = Path(args.baseline)
    baseline = load_json(baseline_path) if baseline_path.exists() else None

    config: dict[str, Any] = {}
    config_path = Path(args.config)
    if config_path.exists():
        config = load_json(config_path)

    tolerance = (
        args.tolerance
        if args.tolerance is not None
        else float(config.get("regression_tolerance", DEFAULT_TOLERANCE))
    )

    passed, lines = compare(
        baseline,
        candidate,
        thresholds=config.get("thresholds"),
        tolerance=tolerance,
        fail_on_nan=bool(config.get("fail_on_nan", False)),
    )

    print("=" * 66)
    print("RAG EVAL REGRESSION GATE")
    print("=" * 66)
    print(f"baseline : {args.baseline} ({'found' if baseline else 'missing - floors only'})")
    print(f"candidate: {args.candidate}")
    print("-" * 66)
    for line in lines:
        print(f"  {line}")
    print("=" * 66)
    if passed:
        print("Gate PASSED: no metric regressed beyond tolerance and all floors hold.")
        return 0
    print("Gate FAILED: fix the regression or update the baseline deliberately.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
