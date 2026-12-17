"""Post-hoc recalibration of the predicted std, per group (dataset x mask kind).

sigma' = sqrt((s * sigma)^2 + c^2)
  s: global scale (temperature),  c: floor in normalised units (helps where sigma -> 0).
Fitted on held-out scored pixels by minimising CRPS + calibration error.
Fallback hierarchy: (dataset, kind) -> kind -> global, so tiny groups do not overfit.
"""
from __future__ import annotations

import json

import numpy as np

from .metrics import LEVELS, coverage, crps_np

S_GRID = np.exp(np.linspace(np.log(0.05), np.log(10), 80))
C_GRID = np.array([0.0, 0.002, 0.005, 0.01, 0.02, 0.04])


def apply(sd, s, c):
    return np.sqrt((s * sd) ** 2 + c ** 2)


def _objective(mu, sd, y, s, c, w_cal=1.0):
    sd2 = apply(sd, s, c)
    crps = np.mean(crps_np(mu, sd2, y))
    cal = np.mean([abs(coverage(mu, sd2, y, p) - p) for p in LEVELS])
    return crps / (np.mean(np.abs(y - mu)) + 1e-12) + w_cal * cal


def fit(mu, sd, y, max_pix=200_000, seed=0):
    mu, sd, y = (np.asarray(a, np.float64).ravel() for a in (mu, sd, y))
    if mu.size > max_pix:
        idx = np.random.default_rng(seed).choice(mu.size, max_pix, replace=False)
        mu, sd, y = mu[idx], sd[idx], y[idx]
    best = (np.inf, 1.0, 0.0)
    for c in C_GRID:
        for s in S_GRID:
            v = _objective(mu, sd, y, s, c)
            if v < best[0]:
                best = (v, float(s), float(c))
    return {"s": best[1], "c": best[2], "n": int(mu.size)}


class Calibrator:
    def __init__(self, table=None):
        self.table = table or {}

    def fit(self, pixels, min_pix=2000):
        """pixels: {(dataset, kind): (mu, sd, y)} in normalised units."""
        allp, bykind = [], {}
        for (ds, kind), arrs in pixels.items():
            allp.append(arrs)
            bykind.setdefault(kind, []).append(arrs)
        cat = lambda L: tuple(np.concatenate([np.ravel(a[i]) for a in L]) for i in range(3))  # noqa: E731
        self.table["*|*"] = fit(*cat(allp))
        for kind, L in bykind.items():
            arr = cat(L)
            if arr[0].size >= min_pix:
                self.table[f"*|{kind}"] = fit(*arr)
        for (ds, kind), arr in pixels.items():
            if np.size(arr[0]) >= min_pix:
                self.table[f"{ds}|{kind}"] = fit(*arr)
        return self

    def params(self, dataset, kind):
        for key in (f"{dataset}|{kind}", f"*|{kind}", "*|*"):
            if key in self.table:
                return self.table[key]
        return {"s": 1.0, "c": 0.0}

    def __call__(self, sd, dataset, kind):
        p = self.params(dataset, kind)
        return apply(sd, p["s"], p["c"])

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.table, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))
