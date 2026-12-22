"""Offline tests for the eval regression gate (no DB, no LLM)."""
from evals.gate import compare


def _candidate(**metrics):
    return {"metrics": metrics}


def _baseline(**metrics):
    return {"metrics": metrics}


class TestCompare:
    def test_identical_metrics_pass(self):
        passed, _ = compare(_baseline(faithfulness=0.8), _candidate(faithfulness=0.8))
        assert passed

    def test_small_drop_within_tolerance_passes(self):
        passed, _ = compare(
            _baseline(faithfulness=0.80), _candidate(faithfulness=0.78), tolerance=0.05
        )
        assert passed

    def test_large_drop_fails(self):
        passed, lines = compare(
            _baseline(faithfulness=0.80), _candidate(faithfulness=0.60), tolerance=0.05
        )
        assert not passed
        assert any("FAIL" in line for line in lines)

    def test_improvement_passes(self):
        passed, lines = compare(
            _baseline(faithfulness=0.5), _candidate(faithfulness=0.9)
        )
        assert passed
        assert any("+0.4000" in line for line in lines)

    def test_floor_breach_fails_even_without_baseline(self):
        passed, lines = compare(
            None, _candidate(hit_rate=0.2), thresholds={"hit_rate": 0.7}
        )
        assert not passed
        assert any("floor 0.70" in line for line in lines)

    def test_missing_metric_is_warned_not_failed(self):
        passed, lines = compare(
            _baseline(faithfulness=0.8), _candidate(answer_relevance=0.8)
        )
        assert passed
        assert any("WARN" in line for line in lines)

    def test_nan_fails_when_configured(self):
        passed, _ = compare(
            _baseline(faithfulness=0.8),
            _candidate(faithfulness=float("nan")),
            fail_on_nan=True,
        )
        assert not passed

    def test_nan_only_warns_by_default(self):
        passed, _ = compare(
            _baseline(faithfulness=0.8), _candidate(faithfulness=float("nan"))
        )
        assert passed

    def test_non_numeric_metric_fails(self):
        passed, lines = compare(
            _baseline(faithfulness=0.8), _candidate(faithfulness="n/a")
        )
        assert not passed
        assert any("not a number" in line for line in lines)

    def test_bookkeeping_keys_ignored(self):
        passed, lines = compare(
            _baseline(count=5), _candidate(count=3)
        )
        assert passed
        assert lines == []
