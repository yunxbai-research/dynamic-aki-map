"""Patient-level evaluation of intraoperative AKI risk alerts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STUDY_CUTOFF = 0.055039435625076294
RISK = "probability_any_aki"
KEY = "patient_id"
TIME = "elapsed_min"
PAIRS = [
    ("serial_risk", "first_risk"),
    ("risk_below_target", "largest_target_deficit"),
    ("risk_below_target", "risk_below_65"),
]


def development_cutoff(maximum_oof_risk):
    """Lowest score in the upper fifth of patient maxima, including boundary ties."""
    values = np.asarray(maximum_oof_risk, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Supply one finite maximum out-of-fold probability per patient")
    k = int(np.ceil(0.20 * len(values)))
    return float(np.partition(values, -k)[-k])


def prepare(frame):
    fields = [KEY, TIME, "duration_min", "any_aki", RISK, "current_map", "target_map"]
    d = frame.loc[:, fields].copy()
    if d.empty or d[KEY].isna().any():
        raise ValueError("Require a nonempty table with unique patient-time keys")
    d[KEY] = d[KEY].astype(str)
    if d.duplicated([KEY, TIME]).any():
        raise ValueError("Duplicate patient and assessment time")
    if not d.any_aki.isin([0, 1]).all() or not d[RISK].dropna().between(0, 1).all():
        raise ValueError("Check binary outcomes and probability range")
    if not np.isfinite(d[[TIME, "duration_min"]]).all().all() or (d[TIME] % 5 != 0).any():
        raise ValueError("Use finite times and 5-minute assessment boundaries")
    if np.isinf(d[["current_map", "target_map"]]).any().any():
        raise ValueError("Represent missing pressures by blank values")
    persons = d.groupby(KEY)[["any_aki", "duration_min"]]
    if persons.nunique().ne(1).any().any():
        raise ValueError("Outcome and duration must be constant within patient")
    patients = persons.first()
    d = d.loc[(d[TIME] >= 60) & (d[TIME] < d.duration_min)].sort_values([KEY, TIME])
    # Require the full grid, including rows without risk, MAP or threshold.
    expected = np.ceil(patients.duration_min / 5).astype(int) - 12
    counts = d.groupby(KEY).size().reindex(patients.index, fill_value=0)
    if (expected <= 0).any() or counts.ne(expected).any():
        raise ValueError("Include every 5-minute boundary from minute 60 until anesthesia ends")
    return d, patients


def summary(rule, y, selected):
    n, cases = len(y), int(y.sum())
    warned, captured = int(selected.sum()), int(y[selected].sum())
    return dict(rule=rule, patients=n, aki=cases, warned=warned, captured=captured,
                warned_pct=100 * warned / n, sensitivity_pct=100 * captured / cases if cases else np.nan,
                ppv_pct=100 * captured / warned if warned else np.nan)


def difference(rule, comparator, estimate, draws, reps):
    valid = np.asarray(draws)
    valid = valid[np.isfinite(valid)]
    ci = np.quantile(valid, [.025, .975]) if len(valid) >= .95 * reps else (np.nan, np.nan)
    return dict(rule=rule, comparator=comparator, difference_pp=estimate,
                ci_low_pp=ci[0], ci_high_pp=ci[1], valid_bootstraps=len(valid), requested_bootstraps=reps)


def fixed_rules(d, patients, cutoff, reps):
    y = patients.any_aki.to_numpy(int)
    hits = {}
    metrics = []
    for name, criterion in [("fixed_risk", d[RISK] >= cutoff), ("MAP_lt65", d.current_map < 65)]:
        positive = d.loc[criterion]
        first = positive.groupby(KEY)[TIME].first().reindex(patients.index)
        hit = first.notna().to_numpy()
        hits[name] = hit
        episodes = int(positive.groupby(KEY)[TIME].diff().ne(5).sum())
        late = first.gt(60) & patients.any_aki.eq(1)
        row = summary(name, y, hit)
        row.update(episodes=episodes, episodes_per_100_patients=100 * episodes / len(y),
                   aki_first_after_60=int(late.sum()),
                   aki_first_after_60_with_30min_remaining=int((late & (patients.duration_min - first >= 30)).sum()))
        metrics.append(row)
    delta = (hits["fixed_risk"].astype(int) - hits["MAP_lt65"]) * y
    rng = np.random.default_rng(20261121)
    draws = []
    for _ in range(reps):
        idx = rng.integers(len(y), size=len(y))
        total = y[idx].sum()
        if total:
            draws.append(100 * delta[idx].sum() / total)
    point = 100 * delta.sum() / y.sum() if y.sum() else np.nan
    return metrics, difference("fixed_risk", "MAP_lt65", point, draws, reps)


def captured_at_budget(order, weights, y, budget):
    """Take exactly budget copies in score order within a bootstrap resample."""
    ordered = weights[order]
    cumulative = ordered.cumsum()
    if not budget or not len(cumulative) or cumulative[-1] < budget:
        return np.nan
    j = np.searchsorted(cumulative, budget)
    before = cumulative[j - 1] if j else 0
    return ordered[:j] @ y[order[:j]] + (budget - before) * y[order[j]]


def matched_rules(d, seed, reps):
    common = d.dropna(subset=[RISK, "current_map", "target_map"]).copy()
    common["risk_below_target"] = common[RISK].where(common.current_map < common.target_map)
    common["risk_below_65"] = common[RISK].where(common.current_map < 65)
    deficit = common.target_map - common.current_map
    common["largest_target_deficit"] = deficit.where(deficit > 0)
    grouped = common.groupby(KEY)
    scores = grouped[["risk_below_target", "risk_below_65", "largest_target_deficit"]].max()
    scores["serial_risk"] = grouped[RISK].max()
    scores["first_risk"] = grouped[RISK].first()
    y = grouped.any_aki.first().to_numpy(int)
    n = len(y)
    budget = int(np.floor(.20 * n + .5))
    rng = np.random.default_rng(seed)
    tie = rng.permutation(n)
    orders, captured, metrics = {}, {}, []
    for rule, column in scores.items():
        values = column.to_numpy()
        order = np.lexsort((tie, -values))
        order = order[np.isfinite(values[order])]
        orders[rule] = order
        if not budget or len(order) < budget:
            captured[rule] = np.nan
            metrics.append(dict(rule=rule, patients=n, aki=int(y.sum()), eligible=len(order),
                                requested=budget, status="insufficient eligible patients"))
            continue
        selected = np.zeros(n, bool)
        selected[order[:budget]] = True
        row = summary(rule, y, selected)
        metrics.append(dict(row, eligible=len(order), requested=budget, status="estimated"))
        captured[rule] = row["captured"]
    draws = {pair: [] for pair in PAIRS}
    for _ in range(reps):
        if n == 0:
            break
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        cases = w @ y
        if cases:
            events = {rule: captured_at_budget(order, w, y, budget)
                      for rule, order in orders.items() if np.isfinite(captured[rule])}
            for a, b in PAIRS:
                if a in events and b in events:
                    draws[a, b].append(100 * (events[a] - events[b]) / cases)
    contrasts = []
    for a, b in PAIRS:
        point = 100 * (captured[a] - captured[b]) / y.sum() if y.sum() else np.nan
        contrasts.append(difference(a, b, point, draws[a, b], reps))
    return metrics, contrasts


def evaluate(frame, cutoff=STUDY_CUTOFF, cohort_index=0, reps=1999):
    if not 0 <= cutoff <= 1 or reps < 1 or cohort_index < 0:
        raise ValueError("Check risk cutoff, cohort index and bootstrap count")
    d, patients = prepare(frame)
    fixed, comparison = fixed_rules(d, patients, cutoff, reps)
    seed = np.random.SeedSequence(20261111, spawn_key=(cohort_index,))
    ranked, contrasts = matched_rules(d, seed, reps)
    return pd.DataFrame(fixed), pd.DataFrame(ranked), pd.DataFrame([comparison, *contrasts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--development", type=Path, help="Optional development out-of-fold grid")
    parser.add_argument("--cohort-index", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=1999)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    def read(path):
        return pd.read_csv(path, dtype={KEY: str}, float_precision="round_trip")
    cutoff = STUDY_CUTOFF
    if args.development:
        development, _ = prepare(read(args.development))
        cutoff = development_cutoff(development.groupby(KEY)[RISK].max())
    outputs = evaluate(read(args.external), cutoff, args.cohort_index, args.bootstrap)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    for name, table in zip(("fixed_alerts", "matched_alerts", "paired_sensitivity"), outputs):
        table.to_csv(args.output / f"{name}.csv", index=False)
    (args.output / "risk_cutoff.txt").write_text(f"{cutoff!r}\n")


if __name__ == "__main__":
    main()
