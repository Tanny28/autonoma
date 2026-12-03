"""Check that the five degradation classes can be told apart (issue #24).

Reads the scenario set written by `scripts/build_scenario_set.py`. Each episode
becomes one row: the strongest value of each signal after onset, plus the shape
of the most-shifted feature's KS statistic over the post-onset windows. The
shape is what separates the covariate drifts: sudden is a step that stays,
gradual a ramp, seasonal a rise that returns to normal. A maximum alone hides it.

A depth-4 decision tree is cross-validated on these rows with stratified folds,
repeated over shuffles because 75 episodes give a noisy single split.

If two classes cannot be told apart, the confusion matrix shows which ones.

Run:  PYTHONPATH=src python scripts/check_separability.py
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from autonoma.core.bundle import read_jsonl
from autonoma.core.taxonomy import Cause

SCENARIOS = Path("results/scenarios/elec2_scenarios.jsonl")
MONITORED = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
SHUFFLES = 10


def episode_summary(windows) -> dict[str, float]:
    """Strongest value of each signal, and the KS shape, over the windows after onset."""
    windows = sorted(windows, key=lambda r: r.bundle.window_start)
    post = [r for r in windows if r.bundle.window_end >= r.truth.onset_index] or windows
    dist = [r.bundle.distributional for r in post]
    integ = [r.bundle.integrity for r in post]
    perf = [r.bundle.performance for r in post]

    # KS over time for the feature that shifted most: step, ramp or bump.
    top = max(MONITORED, key=lambda f: max(d.ks_statistic.get(f, 0.0) for d in dist))
    ks = np.array([d.ks_statistic.get(top, 0.0) for d in dist])

    return {
        "max_psi": max(max(d.psi.get(f, 0.0) for f in MONITORED) for d in dist),
        "min_ks_p": min(min(d.ks_pvalue.values(), default=1.0) for d in dist),
        "min_day_chi2_p": min(d.chi2_pvalue.get("day", 1.0) for d in dist),
        "max_range_violation": max(max(i.range_violation_rate.values()) for i in integ),
        "max_null_rate": max(max(i.null_rate.values()) for i in integ),
        "max_stale_run": max(max(i.stale_run_length.values()) for i in integ),
        "max_card_shift": max(
            max(abs(1.0 - v) for v in i.cardinality_ratio.values()) for i in integ
        ),
        "min_accuracy_delta": min(p.accuracy_delta or 0.0 for p in perf),
        "min_f1_delta": min(p.f1_delta or 0.0 for p in perf),
        "mean_accuracy_delta": float(np.mean([p.accuracy_delta or 0.0 for p in perf])),
        "ks_first": float(ks[0]),
        "ks_last": float(ks[-1]),
        "ks_peak_position": float(ks.argmax()),
        "ks_slope": float(np.polyfit(range(len(ks)), ks, 1)[0]) if len(ks) > 1 else 0.0,
    }


def main() -> None:
    rows = read_jsonl(SCENARIOS)
    grouped: dict[str, list] = defaultdict(list)
    for r in rows:
        grouped[r.truth.episode_id].append(r)

    summaries = pd.DataFrame({eid: episode_summary(ws) for eid, ws in grouped.items()}).T
    features = summaries.to_numpy(dtype=float)
    labels = np.array([grouped[eid][0].truth.cause.value for eid in summaries.index])
    severity = np.array([grouped[eid][0].truth.severity for eid in summaries.index])

    print("Median signal value per class (after onset):")
    print(summaries.groupby(labels).median().round(4).T.to_string())

    tree = DecisionTreeClassifier(max_depth=4, random_state=0)
    preds = [
        cross_val_predict(
            tree, features, labels, cv=StratifiedKFold(5, shuffle=True, random_state=seed)
        )
        for seed in range(SHUFFLES)
    ]
    scores = [float((p == labels).mean()) for p in preds]
    print(
        f"\nCross-validated accuracy over {SHUFFLES} shuffles: mean {np.mean(scores):.3f}"
        f" (min {min(scores):.3f}, max {max(scores):.3f})"
    )

    pred = preds[0]
    for s in sorted(set(severity)):
        print(f"Severity {s}: {(pred[severity == s] == labels[severity == s]).mean():.3f}")

    classes = [c.value for c in Cause]
    matrix = confusion_matrix(labels, pred, labels=classes)
    print("\nConfusion matrix, first shuffle (rows = true, cols = predicted):")
    print(pd.DataFrame(matrix, index=classes, columns=classes).to_string())


if __name__ == "__main__":
    main()
