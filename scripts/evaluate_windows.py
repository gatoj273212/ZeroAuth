"""Summarize consented, held-out test sessions. One JSON file per trial."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from sklearn.metrics import roc_auc_score, roc_curve


def evaluate(trials):
    labels, scores, seconds, counts, latency = [], [], [], [], []
    genuine_seconds = false_locks = handovers = 0
    for trial in trials:
        handover = trial["handover_s"]
        if handover is not None:
            if not math.isfinite(handover) or handover < 0:
                raise ValueError("Invalid handover time")
            handovers += 1
        rows = trial["windows"]
        if not rows:
            raise ValueError("Empty trial")
        streak = 0
        previous, previous_keys = -1, 0
        for i, row in enumerate(rows):
            t, score = row["end_s"], row["risk"]
            if not (previous < t and math.isfinite(t) and 0 <= score <= 100):
                raise ValueError("Check window ordering or risk range")
            if (not math.isfinite(row["latency_ms"]) or row["latency_ms"] < 0
                    or type(row["keys"]) is not int or row["keys"] <= previous_keys):
                raise ValueError("Check window latency and cumulative key count")
            if (handover is not None and t >= handover
                    and (type(trial["handover_keys"]) is not int
                         or not 0 <= trial["handover_keys"] <= row["keys"])):
                raise ValueError("Invalid handover key count")
            previous, previous_keys = t, row["keys"]
            if not 0 <= row["start_s"] <= t:
                raise ValueError("Invalid window start")
            if handover is None or t < handover or row["start_s"] >= handover:
                labels.append(int(handover is not None and t >= handover))
                scores.append(score)
            latency.append(row["latency_ms"])
            streak = streak + 1 if score >= 60 else 0
            if streak == 3:
                if handover is None or t < handover:
                    false_locks += 1
                else:
                    seconds.append(t - handover)
                    counts.append(row["keys"] - trial["handover_keys"])
                if i != len(rows)-1:
                    raise ValueError("End each trial at first lock.")
        if handover is not None and handover > previous:
            raise ValueError("Handover occurs after observation ended")
        genuine_seconds += previous if handover is None else handover
    if len(set(labels)) != 2:
        raise ValueError("Need held-out windows from both genuine and handover typing")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    index = abs(fpr - (1 - tpr)).argmin()
    genuine = [s for l, s in zip(labels, scores) if not l]
    other = [s for l, s in zip(labels, scores) if l]
    return {
        "genuine_windows": len(genuine), "other_windows": len(other),
        "window_far": sum(v < 60 for v in other) / len(other),
        "window_frr": sum(v >= 60 for v in genuine) / len(genuine),
        "approximate_window_eer": float((fpr[index] + 1 - tpr[index]) / 2),
        "window_auc": float(roc_auc_score(labels, scores)),
        "handovers": handovers, "detected": len(seconds),
        "median_seconds_detected_only": median(seconds) if seconds else None,
        "median_keys_detected_only": median(counts) if counts else None,
        "false_locks": false_locks,
        "false_locks_per_genuine_hour": 3600 * false_locks / genuine_seconds if genuine_seconds else None,
        "median_local_latency_ms": median(latency),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    try:
        files = sorted(folder.glob("*.json"))
        if not files:
            parser.error("No trial JSON files found. Export consented trials from the workspace first.")
        result = evaluate(json.loads(p.read_text(encoding="utf8")) for p in files)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"Cannot evaluate trial data: {error}")
