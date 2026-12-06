import numpy as np

from draftcast.model.calibration import StageTemperature, fit_temperature
from draftcast.model.metrics import report


def test_report_matches_definitions():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.95, 500)
    y = (rng.uniform(size=500) < p).astype(float)
    r = report(y, p, n_boot=200)
    c = r["confusion"]
    prec, rec = c["tp"] / (c["tp"] + c["fp"]), c["tp"] / (c["tp"] + c["fn"])
    assert abs(r["f1"] - 2 * prec * rec / (prec + rec)) < 1e-3
    assert abs(r["r2"] - (1 - np.mean((p - y) ** 2) / y.var())) < 1e-3
    assert abs(r["rmse"] - np.sqrt(r["brier"])) < 1e-3
    assert 0.9 < r["calibration_slope"] < 1.15          # data generated from the probabilities themselves
    lo, hi = r["ci95"]["auc"]
    assert lo < r["auc"] < hi


def test_temperature_recovers_scale_and_keeps_symmetry():
    rng = np.random.default_rng(4)
    true_logit = rng.normal(0, 1.5, 4000)
    y = (rng.uniform(size=4000) < 1 / (1 + np.exp(-true_logit))).astype(float)
    t = fit_temperature(true_logit * 2.0, y)            # an over-confident model (logits ×2)
    assert 1.8 < t < 2.2
    cal = StageTemperature({0: t})
    p = cal.apply_prob(0.8, 0)
    assert abs(p + cal.apply_prob(0.2, 0) - 1.0) < 1e-9 and 0.5 < p < 0.8
