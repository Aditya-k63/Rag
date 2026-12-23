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
python -m evals.run_evals --skip-ragas       # retrieval metrics only (no judge)
python -m evals.run_evals --update-baseline  # accept the current run as baseline
```

Exit code `0` means the gate passed, `1` means a metric regressed or fell below
its floor. The full report is written to `evals/results.json` (gitignored).

Model names are configurable because Groq retires them: `GROQ_MODEL` for answer
generation (default `openai/gpt-oss-20b`) and `EVAL_JUDGE_MODEL` for the RAGAS
judge (default `openai/gpt-oss-120b`).

## The gate

`evals/gate.py` compares a candidate run against `evals/baseline.json`:

- **regression**: any metric may drop by at most `regression_tolerance` (0.05)
- **floors**: absolute minimums from `thresholds` in `evals/config.json`
- a metric missing from the run only warns; a malformed (non-numeric) score fails
- NaN scores warn by default (`fail_on_nan` flips that)

## CI

`.github/workflows/evals.yml` runs the offline tests on every push/PR. The RAGAS
gate runs only when `GROQ_API_KEY` is configured as a repository secret, then
uploads `evals/results.json` as an artifact. Protect `main` with a branch rule
requiring the `Evals / RAGAS eval gate` check so a failing eval blocks the merge.

To refresh the baseline after an intentional improvement, run
`python -m evals.run_evals --update-baseline` locally and commit the change in
its own PR.
