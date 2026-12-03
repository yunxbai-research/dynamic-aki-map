import numpy as np
import pandas as pd
import pytest

from aki_map.alerts import captured_at_budget, development_cutoff, evaluate


def example():
    rows = []
    for patient in range(10):
        for minute in (60, 65, 70, 75, 80):
            risk = .05 if patient == 0 and minute in (60, 65, 75) else .01
            pressure = 64 if patient == 1 and minute == 65 else 65
            target = np.nan if patient == 1 else 70
            if patient == 1 and minute == 65:
                risk = np.nan
            rows.append((str(patient), minute, 80, int(patient < 2), risk, pressure, target))
    return pd.DataFrame(rows, columns=["patient_id", "elapsed_min", "duration_min", "any_aki",
                                       "probability_any_aki", "current_map", "target_map"])


def test_cutoff_and_distinct_denominators():
    assert development_cutoff([.5, .5, .1, .1, .3, .2]) == .5
    full, ranked, _ = evaluate(example(), .05, reps=10)
    risk, pressure = full.itertuples(index=False)
    assert (risk.patients, risk.warned, risk.episodes) == (10, 1, 2)
    assert (pressure.warned, pressure.captured) == (1, 1)
    assert ranked.patients.eq(9).all()
    assert ranked.set_index("rule").loc["risk_below_65", "status"] == "insufficient eligible patients"
    assert ranked.set_index("rule").loc["serial_risk", "warned"] == 2


def test_grid_validation_and_bootstrap_boundary():
    with pytest.raises(ValueError, match="5-minute boundary"):
        evaluate(example().drop(1), .05, reps=2)
    assert captured_at_budget(np.array([1, 0]), np.array([3, 1]), np.array([1, 0]), 2) == 1
