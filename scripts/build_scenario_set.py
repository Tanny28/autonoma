"""Build the labelled scenario set for Elec2 (issue #24).

Each episode takes a 3,500-record segment of the live stream, injects one
degradation class at record 1,000 using the injector from
`autonoma.injection.injector`, and cuts the segment into 500-record windows.
Every window becomes a SignalBundle computed against the 2,000 clean records
just before the segment, with the same signal definitions as
`scripts/preliminary_experiment.py`. Each window is saved with the episode's
ground truth, one row per window, in a JSONL file.

Grid: 5 degradation classes x 3 severities x 5 seeds = 75 episodes.

Run:  PYTHONPATH=src python scripts/build_scenario_set.py
Out:  results/scenarios/elec2_scenarios.jsonl
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

from autonoma.core.bundle import (
    DistributionalSignals,
    IntegritySignals,
    LabelledBundle,
    PerformanceSignals,
    SignalBundle,
    write_jsonl,
)
from autonoma.core.taxonomy import Cause
from autonoma.injection import injector as inj

OUT = Path("results/scenarios/elec2_scenarios.jsonl")
TRAIN_FRACTION = 0.30
CALIB_END = 25_000  # episodes start after this row, as in the preliminary experiment
REF_LEN, SEG_LEN, WIN, ONSET = 2_000, 3_500, 500, 1_000
SEVERITIES = (1, 2, 3)
SEEDS = range(5)
# The pipeline-fault kind is chosen per seed so each kind appears in the set.
PIPELINE_KINDS = ("null", "scale", "freeze")

NUMERIC = ["period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
FEATURES = ["day", *NUMERIC]
TARGET_FEATURE = "nswdemand"
MONITORED = NUMERIC


def load() -> tuple[pd.DataFrame, np.ndarray]:
    d = fetch_openml(data_id=151, as_frame=True)
    x = d.data[FEATURES].copy()
    x["day"] = x["day"].astype(int)
    y = (d.target == "UP").astype(int).to_numpy()
    return x, y


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def longest_run(v: np.ndarray) -> int:
    best = run = 1
    for a, b in zip(v[:-1], v[1:], strict=False):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def window_bundle(
    episode_id: str,
    start: int,
    w: pd.DataFrame,
    ref: pd.DataFrame,
    ref_acc: float,
    ref_f1: float,
    yw: np.ndarray,
    pw: np.ndarray,
) -> SignalBundle:
    ks_s, ks_p, ps, nulls, range_v, stale, card = {}, {}, {}, {}, {}, {}, {}
    for f in MONITORED:
        r, c = ref[f].to_numpy(), w[f].to_numpy()
        cc = c[~np.isnan(c)]
        if len(cc):
            # Exact KS on 2,000 vs 500 values with ties can run for minutes.
            res = ks_2samp(r, cc, method="asymp")
            ks_s[f], ks_p[f] = float(res.statistic), float(res.pvalue)
        ps[f] = psi(r, c)
        nulls[f] = float(np.isnan(c).mean())
        range_v[f] = float(((cc < r.min()) | (cc > r.max())).mean()) if len(cc) else 0.0
        stale[f] = longest_run(c)
        card[f] = len(np.unique(cc)) / max(len(np.unique(r[-len(c) :])), 1)
    table = pd.crosstab(np.r_[np.zeros(len(ref)), np.ones(len(w))], np.r_[ref["day"], w["day"]])
    chi = {"day": float(chi2_contingency(table)[1])}
    acc, f1 = accuracy_score(yw, pw), f1_score(yw, pw, zero_division=0)
    return SignalBundle(
        dataset="elec2",
        episode_id=episode_id,
        window_start=start,
        window_end=start + len(w) - 1,
        distributional=DistributionalSignals(
            ks_statistic=ks_s, ks_pvalue=ks_p, psi=ps, chi2_pvalue=chi
        ),
        performance=PerformanceSignals(
            labels_available=len(yw),
            accuracy=acc,
            f1=f1,
            accuracy_delta=acc - ref_acc,
            f1_delta=f1 - ref_f1,
        ),
        integrity=IntegritySignals(
            null_rate=nulls,
            range_violation_rate=range_v,
            stale_run_length=stale,
            cardinality_ratio=card,
        ),
    )


def inject(seg: pd.DataFrame, y: np.ndarray, cause: Cause, sev: int, seed: int):
    """Apply one injector to the segment. Returns the new segment, labels and ground truth."""
    records = [
        {"features": row, "record_index": i, "label": int(label)}
        for i, (row, label) in enumerate(zip(seg.to_dict("records"), y, strict=True))
    ]
    if cause is Cause.SUDDEN_COVARIATE:
        result = inj.sudden_covariate(records, TARGET_FEATURE, ONSET, sev, seed)
    elif cause is Cause.GRADUAL_COVARIATE:
        result = inj.gradual_covariate(records, TARGET_FEATURE, ONSET, sev, seed)
    elif cause is Cause.CONCEPT:
        result = inj.concept_drift(records, ONSET, sev, seed)
    elif cause is Cause.PIPELINE_FAULT:
        kind = PIPELINE_KINDS[seed % len(PIPELINE_KINDS)]
        result = inj.pipeline_fault(records, TARGET_FEATURE, ONSET, sev, seed, kind=kind)
    else:
        result = inj.seasonal(records, TARGET_FEATURE, ONSET, sev, seed)
    new_seg = pd.DataFrame([r["features"] for r in result.records], columns=seg.columns)
    new_y = np.array([int(r["label"]) for r in result.records])
    return new_seg, new_y, result


def build(x: pd.DataFrame, y: np.ndarray, model) -> list[LabelledBundle]:
    rows: list[LabelledBundle] = []
    lo, hi = CALIB_END + REF_LEN, len(x) - SEG_LEN
    for ci, cause in enumerate(Cause):
        for sev in SEVERITIES:
            for seed in SEEDS:
                s0 = int(np.random.default_rng(1000 * ci + 10 * sev + seed).integers(lo, hi))
                ref = x.iloc[s0 - REF_LEN : s0]
                yr = y[s0 - REF_LEN : s0]
                rp = model.predict(ref)
                ref_acc = accuracy_score(yr, rp)
                ref_f1 = f1_score(yr, rp, zero_division=0)

                seg, ys, result = inject(
                    x.iloc[s0 : s0 + SEG_LEN].reset_index(drop=True),
                    y[s0 : s0 + SEG_LEN],
                    cause,
                    sev,
                    seed,
                )
                eid = f"{cause.value}-s{sev}-seed{seed}"
                truth = inj.ground_truth(result, eid, sev, seed).model_copy(
                    update={"onset_index": s0 + ONSET}
                )
                pred = model.predict(seg)
                for i in range(0, SEG_LEN, WIN):
                    w = seg.iloc[i : i + WIN]
                    b = window_bundle(
                        eid,
                        s0 + i,
                        w,
                        ref,
                        ref_acc,
                        ref_f1,
                        ys[i : i + WIN],
                        pred[i : i + WIN],
                    )
                    rows.append(LabelledBundle(bundle=b, truth=truth))
    return rows


def main() -> None:
    x, y = load()
    n_train = int(len(x) * TRAIN_FRACTION)
    model = HistGradientBoostingClassifier(random_state=42).fit(x[:n_train], y[:n_train])
    rows = build(x, y, model)
    write_jsonl(rows, OUT)
    episodes = len({r.truth.episode_id for r in rows})
    print(f"wrote {len(rows)} windows from {episodes} episodes to {OUT}")


if __name__ == "__main__":
    main()
