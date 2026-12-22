"""Offline tests for the retrieval ranking metrics (no DB, no model)."""
from evals.retrieval_metrics import (
    aggregate,
    hit_rate,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_question,
)


class TestHitRate:
    def test_hit_when_expected_source_ranked(self):
        assert hit_rate(["a.txt", "b.txt"], ["b.txt"]) == 1.0

    def test_miss_when_expected_source_absent(self):
        assert hit_rate(["a.txt"], ["b.txt"]) == 0.0

    def test_empty_expected_is_zero(self):
        assert hit_rate(["a.txt"], []) == 0.0

    def test_case_insensitive(self):
        assert hit_rate(["Python_Basics.TXT"], ["python_basics.txt"]) == 1.0


class TestReciprocalRank:
    def test_first_position(self):
        assert reciprocal_rank(["a.txt"], ["a.txt"]) == 1.0

    def test_third_position(self):
        assert reciprocal_rank(["x", "y", "a.txt"], ["a.txt"]) == 1 / 3

    def test_not_found(self):
        assert reciprocal_rank(["x"], ["a.txt"]) == 0.0


class TestRecallAndPrecision:
    def test_recall_counts_expected_sources(self):
        assert recall_at_k(["a", "b", "c"], ["a", "c", "d"], k=3) == 2 / 3

    def test_recall_respects_k(self):
        assert recall_at_k(["x", "a"], ["a"], k=1) == 0.0

    def test_precision(self):
        assert precision_at_k(["a", "x", "b"], ["a", "b"], k=3) == 2 / 3

    def test_precision_empty_results(self):
        assert precision_at_k([], ["a"]) == 0.0


class TestAggregate:
    def test_means_each_metric(self):
        rows = [
            score_question(["a"], ["a"]),
            score_question(["b"], ["a"]),
        ]
        means = aggregate(rows)
        assert means["hit_rate"] == 0.5
        assert means["mrr"] == 0.5
        assert means["precision_at_k"] == 0.5

    def test_empty(self):
        assert aggregate([]) == {}
