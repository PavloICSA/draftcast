"""Post-hoc calibration by temperature scaling, per stage (draft step or game-minute band).

calibrated_logit = logit / T(stage). A pure temperature (no intercept) keeps the model's exact side symmetry
(P(A) + P(B) = 1). T < 1 sharpens an under-confident model, T > 1 softens an over-confident one. Temperatures are
fitted on an *inner* validation split of the training period, never on the reported held-out games.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-6


def _nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    z = logits / t
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 30 or len(set(y.astype(int))) < 2:
        return 1.0
    res = minimize_scalar(lambda t: _nll(logits, y, t), bounds=(0.25, 4.0), method="bounded")
    return float(res.x)


class StageTemperature:
    """Temperatures per stage key, with neighbouring keys pooled into bands to keep estimates stable."""

    def __init__(self, temps: dict[int, float] | None = None, band: int = 1) -> None:
        self.temps = temps or {}
        self.band = band

    def _key(self, stage: int) -> int:
        return int(stage) // self.band

    def fit(self, logits: np.ndarray, y: np.ndarray, stages: np.ndarray) -> "StageTemperature":
        keys = np.array([self._key(s) for s in stages])
        self.temps = {int(k): fit_temperature(logits[keys == k], y[keys == k]) for k in np.unique(keys)}
        return self

    def temperature(self, stage: int) -> float:
        if not self.temps:
            return 1.0
        k = self._key(stage)
        if k in self.temps:
            return self.temps[k]
        nearest = min(self.temps, key=lambda x: abs(x - k))  # beyond the fitted range: use the closest band
        return self.temps[nearest]

    def apply_logit(self, logit: float | np.ndarray, stage: int) -> float | np.ndarray:
        return logit / self.temperature(stage)

    def apply_prob(self, p: float, stage: int) -> float:
        p = min(max(p, EPS), 1 - EPS)
        z = math.log(p / (1 - p)) / self.temperature(stage)
        return 1.0 / (1.0 + math.exp(-z))

    def apply_probs(self, p: np.ndarray, stage: int) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
        return 1.0 / (1.0 + np.exp(-np.log(p / (1 - p)) / self.temperature(stage)))

    def to_json(self) -> dict:
        return {"band": self.band, "temps": {str(k): v for k, v in self.temps.items()}}

    @classmethod
    def from_json(cls, d: dict | None) -> "StageTemperature":
        if not d:
            return cls()
        return cls({int(k): float(v) for k, v in d.get("temps", {}).items()}, int(d.get("band", 1)))
