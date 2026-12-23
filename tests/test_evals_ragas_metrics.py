"""Offline tests for RAGAS metric selection (no judge, no API key)."""
from evals.ragas_metrics import (
    BASE_METRICS,
    REFERENCE_METRICS,
    _selected_metric_names,
    overall_score,
)


class TestSelectedMetricNames:
    def test_defaults_include_reference_metrics_with_ground_truth(self):
        names = _selected_metric_names(None, has_ground_truth=True)
        assert list(BASE_METRICS) + list(REFERENCE_METRICS) == names

    def test_reference_metrics_skipped_without_ground_truth(self):
        names = _selected_metric_names(None, has_ground_truth=False)
        assert names == list(BASE_METRICS)

    def test_explicit_subset_is_respected(self):
        names = _selected_metric_names(["faithfulness", "context_recall"], has_ground_truth=True)
        assert names == ["faithfulness", "context_recall"]

    def test_reference_metric_dropped_without_ground_truth(self):
        names = _selected_metric_names(["faithfulness", "context_recall"], has_ground_truth=False)
        assert names == ["faithfulness"]

    def test_unknown_metric_ignored(self):
        names = _selected_metric_names(["faithfulness", "vibes"], has_ground_truth=True)
        assert names == ["faithfulness"]


class TestOverallScore:
    def test_weighted_mean_of_present_metrics(self):
        scores = {"faithfulness": 0.8, "answer_relevance": 0.6}
        weights = {"faithfulness": 0.5, "answer_relevance": 0.5, "context_recall": 0.5}
        assert overall_score(scores, weights) == 0.7

    def test_empty_scores(self):
        assert overall_score({}, {"faithfulness": 1.0}) == 0.0
