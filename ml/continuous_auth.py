"""Experimental free-text risk index. No model updates or proof authorizations."""
from math import isfinite

# Timing floors in seconds limit sensitivity to near-constant enrollment samples.
FLOORS = {"mean_dwell_time": .015, "std_dwell_time": .010,
          "mean_key_pair_timing": .040, "mean_flight_time": .040}


def validate_window(features, names):
    if not isinstance(features, dict) or set(features) != set(names):
        raise ValueError("Window does not match this device's enrollment schema.")
    if not FLOORS.keys() <= features.keys():
        raise ValueError("Re-enroll with browser timing features before monitoring.")
    if any(type(v) not in (int, float) or abs(v) > 1e7 or not isfinite(v)
           for v in features.values()):
        raise ValueError("Invalid timing value.")
    if not (0 < features["mean_dwell_time"] <= 5 and features["std_dwell_time"] >= 0
            and features["mean_key_pair_timing"] > 0):
        raise ValueError("Incomplete timing data.")


def assess_window(features, baseline, rf_probability, svm_label, drift):
    # Guided sentences differ in length from free text. Cap the contribution
    # of the full phrase models and explain the timing terms separately.
    terms = []
    for name, floor in FLOORS.items():
        mean = baseline.means[name]
        z = abs(features[name] - mean) / max(floor, baseline.stds[name])
        terms.append({"feature": name, "baseline_ms": round(mean * 1000, 1),
                      "current_ms": round(features[name] * 1000, 1),
                      "points": round(20 * min(1, max(0, (z - 1) / 3)), 2)})
    model_points = {"forest": round(10 * (1 - rf_probability), 2),
                    "svm": 5 if svm_label < 0 else 0,
                    "drift": 5 if drift == "SUSPICIOUS" else 0}
    risk = round(sum(t["points"] for t in terms) + sum(model_points.values()))
    return {"status": "success", "risk": risk, "rf_probability": rf_probability,
            "svm_inlier": svm_label > 0, "drift": drift, "model_points": model_points,
            "timings": sorted(terms, key=lambda t: -t["points"])}
