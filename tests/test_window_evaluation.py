import pytest

from scripts.evaluate_windows import evaluate


def test_metrics_exclude_mixed_windows_and_count_misses():
    def trial(scores):
        return {"handover_s": 15, "handover_keys": 60, "windows": [
            {"start_s": i*5, "end_s": i*5+10, "keys": 50+i*25, "risk": score, "latency_ms": 20}
            for i,score in enumerate(scores)]}
    result = evaluate([trial([5, 35, 50, 80, 80, 80]), trial([5, 35, 50, 30, 30, 30])])
    assert result["handovers"] == 2 and result["detected"] == 1
    assert result["other_windows"] == 6 and result["window_far"] == .5
    assert result["genuine_windows"] == 2
    assert result["median_seconds_detected_only"] == 20
    with pytest.raises(ValueError):
        evaluate([])
