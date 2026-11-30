"""Check that the five degradation classes can be told apart (issue #24).

Reads the scenario set written by `scripts/build_scenario_set.py`. Each episode
is summarised by its strongest signals across the windows after onset, then a
decision tree is cross-validated on those summaries (grouped by episode, so no
episode is split across train and test).

If two classes cannot be told apart, the confusion matrix shows which ones.
Raise that with the team before O2 starts.

Run:  PYTHONPATH=src python scripts/check_separability.py
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from autonoma.core.bundle import read_jsonl
from autonoma.core.taxonomy import Cause

SCENARIOS = Path("results/scenarios/elec2_scenarios.jsonl")
MONITORED = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]


def episode_summary(windows) -> dict[str, float]:
    """Strongest value of each signal over the windows after onset."""
    post = [r for r in windows if r.bundle.window_end >= r.truth.onset_index]
    if not post:
        post = windows
    dist = [r.bundle.distributional for r in post]
    integ = [r.bundle.integrity for r in post]
    perf = [r.bundle.performance for r in post]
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
    }


def main() -> None:
    rows = read_jsonl(SCENARIOS)
    grouped: dict[str, list] = defaultdict(list)
    cause_of: dict[str, str] = {}
    for r in rows:
        grouped[r.truth.episode_id].append(r)
        cause_of[r.truth.episode_id] = r.truth.cause.value

    summaries = pd.DataFrame(
        {eid: episode_summary(ws) for eid, ws in grouped.items()}
    ).T
    summaries["cause"] = pd.Series(cause_of)
    summaries["group"] = range(len(summaries))
    features = summaries.drop(columns=["cause", "group"])
    labels = summaries["cause"].to_numpy()

    print("Median signal value per class (after onset):")
    print(summaries.groupby("cause")[list(features.columns)].median().round(4).T.to_string())

    # Group folds by episode index; each episode is one row, so no leakage.
    pred = cross_val_predict(
        DecisionTreeClassifier(max_depth=4, random_state=0),
        features.to_numpy(),
        labels,
        cv=GroupKFold(n_splits=5),
        groups=summaries["group"].to_numpy(),
    )
    classes = [c.value for c in Cause]
    print("\nCross-validated accuracy:", round(float((pred == labels).mean()), 3))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(confusion_matrix(labels, pred, labels=classes), index=classes, columns=classes).to_string())


if __name__ == "__main__":
    main()
