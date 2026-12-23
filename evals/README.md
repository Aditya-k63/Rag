# Evals

Quality gates for the RAG pipeline: retrieval ranking metrics plus RAGAS answer
quality, compared against a committed baseline.

## What is measured

| Metric | Source | What it tells you |
|---|---|---|
| `faithfulness` | RAGAS | Are the answer's claims supported by the retrieved context? |
| `answer_relevance` | RAGAS | Does the answer address the question? |
| `context_precision` | RAGAS | Are the retrieved chunks actually useful? |
| `context_recall` | RAGAS | Did retrieval find everything needed for the ground truth? |
| `factual_correctness` | RAGAS | Does the answer match the reference answer? |
| `overall_score` | weighted mean | Single number for the gate (weights in `config.json`) |
| `hit_rate`, `mrr`, `recall_at_k`, `precision_at_k` | local | Ranking quality of the returned sources |
| `refusal_rate` | local | Share of unanswerable questions that were correctly refused |

`evals/fixtures/kb.json` is a small fixture knowledge base, so the suite runs
the same way locally and in CI without needing your own documents.
`evals/golden_dataset.json` holds questions with reference answers and the
source that should be retrieved.

## Run it

```bash
pip install -r requirements-evals.txt
# .env needs DB_* and GROQ_API_KEY

python -m evals.run_evals                    # seed KB, run evals, apply the gate
python -m evals.run_evals --skip-generation  # retrieval only: zero LLM calls
python -m evals.run_evals --skip-ragas       # generation + retrieval, no judge
python -m evals.run_evals --limit 3          # cheaper RAGAS run
python -m evals.run_evals --update-baseline  # accept the current run as baseline
```

Model names are configurable because Groq retires them: `GROQ_MODEL` for answer
generation (default `openai/gpt-oss-20b`) and `EVAL_JUDGE_MODEL` for the RAGAS
judge (default `openai/gpt-oss-20b`).

### Free-tier budget

RAGAS makes roughly 10 judge calls per question, so a full run is expensive.
On a free plan:

- `--skip-generation` costs nothing (no API calls) - use it while iterating.
- `--limit 3` plus `ragas_metrics` in `config.json` keeps a judged run small.
- The judge runs with `max_workers=1` and retries, to stay under rate limits.
- CI runs the retrieval gate on every push and the RAGAS gate with `--limit 3`.

Exit code `0` means the gate passed, `1` means a metric regressed or fell below
its floor. Reports are written to `evals/results.json` and
`evals/results-retrieval.json` (both gitignored).

## The gate

`evals/gate.py` compares a candidate run against `evals/baseline.json`:

- **regression**: any metric may drop by at most `regression_tolerance` (0.05)
- **floors**: absolute minimums from `thresholds` in `evals/config.json`
- a metric missing from the run only warns; a malformed (non-numeric) score fails
- NaN scores warn by default (`fail_on_nan` flips that)

## CI

`.github/workflows/evals.yml` runs the offline tests on every push/PR, then the
retrieval gate (zero API calls). The RAGAS gate runs only when `GROQ_API_KEY` is
configured as a repository secret, with `--limit 3` to stay inside free-tier
limits, and uploads the reports as artifacts. Protect `main` with a branch rule
requiring the eval checks so a failing eval blocks the merge.

To refresh the baseline after an intentional improvement, run
`python -m evals.run_evals --update-baseline` locally and commit the change in
its own PR.
