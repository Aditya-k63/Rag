"""Run the RAG eval suite and gate it against the committed baseline.

Usage:
    python -m evals.run_evals                 # full run (DB + GROQ_API_KEY)
    python -m evals.run_evals --skip-ragas    # retrieval metrics only, no judge
    python -m evals.run_evals --update-baseline

Exit code 0 = gate passed, 1 = gate failed, 2 = run could not be evaluated.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # allow `python evals/run_evals.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals import pipeline, ragas_metrics, retrieval_metrics
from evals.gate import compare, load_json

EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = EVALS_DIR / "config.json"
DEFAULT_DATASET = EVALS_DIR / "golden_dataset.json"
DEFAULT_BASELINE = EVALS_DIR / "baseline.json"
DEFAULT_OUT = EVALS_DIR / "results.json"

REFUSAL_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "cannot answer",
    "not in the context",
    "no relevant documents",
)


def _git_sha() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def _looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def _print_report(metrics: dict[str, float]) -> None:
    print("-" * 60)
    for name, value in sorted(metrics.items()):
        print(f"  {name:>18}: {value:.4f}")
    print("-" * 60)


def run(args: argparse.Namespace) -> tuple[dict, dict]:
    config = load_json(args.config)
    settings = config.get("settings", {})
    dataset = load_json(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]
    top_k = args.top_k or int(settings.get("top_k", 5))

    if args.seed:
        pipeline.init_schema()
        inserted = pipeline.seed_kb(force=args.force_seed)
        print(f"[seed] inserted {inserted} new chunks from evals/fixtures/kb.json")

    rows: list[dict] = []
    for item in dataset:
        if args.skip_generation:
            result = pipeline.retrieve(item["question"], top_k=top_k)
            result["answer"] = ""
        else:
            result = pipeline.run_question(item["question"], top_k=top_k)
        row = {**item, **result}
        if item.get("expected_sources"):
            row["retrieval"] = retrieval_metrics.score_question(
                result["sources"], item["expected_sources"], k=top_k
            )
        if item.get("answerable", True) is False:
            row["refused"] = _looks_like_refusal(result["answer"])
        rows.append(row)
        retrieval_note = (
            f" hit_rate={row['retrieval']['hit_rate']:.2f}" if "retrieval" in row else ""
        )
        print(f"Q: {item['question']}\n   sources={result['sources']}{retrieval_note}")

    metrics: dict[str, float] = {}
    metrics.update(retrieval_metrics.aggregate([row["retrieval"] for row in rows if "retrieval" in row]))

    unanswerable = [row for row in rows if row.get("answerable", True) is False]
    if unanswerable:
        metrics["refusal_rate"] = round(
            sum(1 for row in unanswerable if row.get("refused")) / len(unanswerable), 4
        )

    ragas_scores: dict[str, float] = {}
    if not args.skip_ragas and not args.skip_generation:
        samples = [
            ragas_metrics.Sample(
                question=row["question"],
                answer=row["answer"],
                contexts=row["contexts"],
                ground_truth=row.get("ground_truth", ""),
            )
            for row in rows
            if row.get("answerable", True) and row.get("ground_truth")
        ]
        ragas_scores = ragas_metrics.evaluate_samples(
            samples,
            judge_model=settings.get("judge_model"),
            metric_names=config.get("ragas_metrics"),
        )
        if not ragas_scores:
            print(
                "[ragas] no scores produced - install eval requirements and set "
                "GROQ_API_KEY, or rerun with --skip-ragas"
            )
        metrics.update(ragas_scores)
        if ragas_scores:
            metrics["overall_score"] = ragas_metrics.overall_score(
                ragas_scores, config.get("weights", {})
            )

    payload = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "judge_model": settings.get("judge_model"),
        "metrics": metrics,
        "per_question": rows,
    }
    return payload, config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run RAG evals and the regression gate")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-ragas", action="store_true", help="Retrieval metrics only")
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Retrieval only: no LLM calls at all (implies --skip-ragas)",
    )
    parser.add_argument("--no-seed", dest="seed", action="store_false", help="Do not seed the fixture KB")
    parser.add_argument("--force-seed", action="store_true", help="Reinsert fixture chunks")
    parser.add_argument("--update-baseline", action="store_true", help="Overwrite the baseline with this run")
    parser.add_argument("--skip-gate", action="store_true")
    args = parser.parse_args(argv)

    payload, config = run(args)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nResults written to {out_path}")
    _print_report(payload["metrics"])

    if args.update_baseline:
        baseline = {
            "version": 1,
            "updated_at": payload["generated_at"],
            "git_sha": payload["git_sha"],
            "metrics": payload["metrics"],
        }
        Path(args.baseline).write_text(json.dumps(baseline, indent=2), encoding="utf-8")
        print(f"Baseline updated: {args.baseline}")
        return 0

    if args.skip_gate:
        return 0

    baseline_path = Path(args.baseline)
    baseline = load_json(baseline_path) if baseline_path.exists() else None
    passed, lines = compare(
        baseline,
        payload,
        thresholds=config.get("thresholds"),
        tolerance=float(config.get("regression_tolerance", 0.05)),
        fail_on_nan=bool(config.get("fail_on_nan", False)),
    )
    print("=" * 66)
    print("RAG EVAL REGRESSION GATE")
    print("=" * 66)
    print(f"baseline : {args.baseline} ({'found' if baseline else 'missing - floors only'})")
    for line in lines:
        print(f"  {line}")
    print("=" * 66)
    print("Gate PASSED" if passed else "Gate FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
