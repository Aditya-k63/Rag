"""Ranking metrics for retrieval quality.

Pure functions: no database, no LLM, no model download. They take the ranked
list of document sources returned for one question and the set of sources that
actually contain the answer, and return a score in [0, 1].
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence


def _normalize(sources: Iterable[str]) -> list[str]:
    return [str(source).strip().lower() for source in sources if str(source).strip()]


def hit_rate(ranked: Sequence[str], expected: Iterable[str]) -> float:
    """1.0 when at least one expected source appears anywhere in the ranking."""
    expected_set = set(_normalize(expected))
    if not expected_set:
        return 0.0
    return 1.0 if expected_set & set(_normalize(ranked)) else 0.0


def reciprocal_rank(ranked: Sequence[str], expected: Iterable[str]) -> float:
    """1/rank of the first relevant source (0.0 when nothing relevant was found)."""
    expected_set = set(_normalize(expected))
    if not expected_set:
        return 0.0
    for rank, source in enumerate(_normalize(ranked), start=1):
        if source in expected_set:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked: Sequence[str], expected: Iterable[str], k: int | None = None) -> float:
    """Fraction of the expected sources that made it into the top-k results."""
    expected_set = set(_normalize(expected))
    if not expected_set:
        return 0.0
    retrieved = set(_normalize(ranked[:k]))
    return len(expected_set & retrieved) / len(expected_set)


def precision_at_k(ranked: Sequence[str], expected: Iterable[str], k: int | None = None) -> float:
    """Fraction of the top-k results that are relevant."""
    expected_set = set(_normalize(expected))
    top = _normalize(ranked[:k])
    if not top or not expected_set:
        return 0.0
    return sum(1 for source in top if source in expected_set) / len(top)


def score_question(ranked: Sequence[str], expected: Iterable[str], k: int | None = None) -> dict[str, float]:
    """All retrieval metrics for a single question."""
    return {
        "hit_rate": hit_rate(ranked, expected),
        "mrr": reciprocal_rank(ranked, expected),
        "recall_at_k": recall_at_k(ranked, expected, k),
        "precision_at_k": precision_at_k(ranked, expected, k),
    }


def aggregate(per_question: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean of every metric across questions (missing values are ignored)."""
    if not per_question:
        return {}
    names = sorted({name for scores in per_question for name in scores})
    means: dict[str, float] = {}
    for name in names:
        values = [scores[name] for scores in per_question if name in scores]
        if values:
            means[name] = round(sum(values) / len(values), 4)
    return means
