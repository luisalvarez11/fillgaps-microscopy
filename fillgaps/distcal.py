"""v2.2: distance-aware recalibration of the predicted std (replaces the v1 Calibrator in notebook 03).

    sigma' = sqrt( (s * sigma)^2 + (c + k * d)^2 )

d = distance (px) from the pixel to the nearest MEASURED pixel (distance transform of the input
mask, True = missing). Three parameters per dataset (s, c, k >= 0), global fallback when a dataset
has too few calibration tasks. d is capped at the largest distance seen while fitting (no linear
extrapolation into, say, a longer cutoff than any self-supervised one).

Fitted by minimising the Gaussian CRPS on the self-supervised hold-out tasks (predict.run_tasks),
each task weighted like the 1.27 server: mean CRPS of the task / data range of the task.
Analytic gradient + L-BFGS-B, a few seconds in CPU (the v1 grid search took minutes and the
v2 RegionCalibrator could block for > 30 min).
"""
from __future__ import annotations

import json

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize
from scipy.stats import norm

from .metrics import crps_np

_ISQPI = 1 / np.sqrt(np.pi)
BOUNDS = [(np.log(1e-3), np.log(50.0)), (0.0, 2.0), (0.0, 0.5)]     # log s, c, k (normalised units)


def dist_to_measured(input_mask):
    """input_mask: True = missing. Distance (px) of every pixel to the nearest measured one."""
    return distance_transform_edt(input_mask)


def task_dist(r):
    """Distance of the hidden pixels of a run_tasks result to the nearest measured pixel (cached in r)."""
    if "dist" not in r:
        r["dist"] = dist_to_measured(r["in_mask"] if r.get("in_mask") is not None else r["hidden"])[r["hidden"]]
    return r["dist"]


def apply(sd, d, s, c, k, dcap=np.inf):
    return np.sqrt((s * sd) ** 2 + (c + k * np.minimum(d, dcap)) ** 2)


# ----------------------------------------------------------------------------- fit
def _pack(results, max_pix_task=20_000, seed=0):
    """Concatenated (mu, sd, y, d, w): w makes sum(w * crps) = mean over tasks of mean CRPS / range."""
    rng = np.random.default_rng(seed)
    out = [[], [], [], [], []]
    n = len(results)
    for r in results:
        mu, sd, y, d = r["mu"], r["sd"], r["y"], task_dist(r)
        if mu.size > max_pix_task:
            idx = rng.choice(mu.size, max_pix_task, replace=False)
            mu, sd, y, d = mu[idx], sd[idx], y[idx], d[idx]
        dr = float(np.nanmax(r["x"]) - np.nanmin(r["x"])) or 1.0
        for i, a in enumerate((mu, sd, y, d)):
            out[i].append(np.asarray(a, np.float64))
        out[4].append(np.full(mu.size, 1.0 / (mu.size * dr * n)))
    return tuple(np.concatenate(a) for a in out)


def _loss(theta, mu, sd, y, d, w):
    s, c, k = np.exp(theta[0]), theta[1], theta[2]
    b = c + k * d
    sp = np.sqrt((s * sd) ** 2 + b ** 2) + 1e-9
    z = (y - mu) / sp
    pdf, cdf = norm.pdf(z), norm.cdf(z)
    crps = sp * (z * (2 * cdf - 1) + 2 * pdf - _ISQPI)
    g = w * (2 * pdf - _ISQPI) / sp                       # dCRPS/dsigma' / sigma'
    return float(np.sum(w * crps)), np.array([np.sum(g * (s * sd) ** 2), np.sum(g * b), np.sum(g * b * d)])


def fit_params(results, use_dist=True, max_pix_task=20_000, seed=0):
    """(s, c, k) minimising the task-weighted CRPS over the given run_tasks results."""
    mu, sd, y, d, w = _pack(results, max_pix_task, seed)
    sd = np.maximum(sd, 1e-6)
    # start: best pure scale on a coarse grid, then L-BFGS-B from there and from a distance-heavy start
    grid = np.linspace(np.log(0.05), np.log(20), 25)
    ls0 = grid[np.argmin([_loss(np.array([g, 0.0, 0.0]), mu, sd, y, d, w)[0] for g in grid])]
    b0 = float(np.median(np.abs(y - mu)))
    starts = [np.array([ls0, 0.0, 0.0]), np.array([ls0 - 0.5, 0.3 * b0, 0.0])]
    if use_dist:
        starts.append(np.array([ls0 - 0.5, 0.2 * b0, 0.3 * b0 / (np.median(d) + 1)]))
    bounds = BOUNDS if use_dist else BOUNDS[:2] + [(0.0, 0.0)]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
        r = minimize(_loss, x0, args=(mu, sd, y, d, w), jac=True, method="L-BFGS-B", bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    s, c, k = float(np.exp(best.x[0])), float(best.x[1]), float(best.x[2])
    return {"s": s, "c": c, "k": k, "dcap": float(d.max()), "crps": float(best.fun),
            "n_tasks": len(results), "n_images": len({r["id"] for r in results})}


class DistCalibrator:
    """sigma' = sqrt((s sigma)^2 + (c + k min(d, dcap))^2), one (s, c, k) per dataset, '*' = global fallback.
    level: "dataset" (default), "global", or "dataset_kind" (dataset|kind -> dataset -> global)."""
    needs_dist = True

    def __init__(self, table=None, level="dataset", use_dist=True):
        self.table, self.level, self.use_dist = table or {}, level, use_dist

    def fit(self, results, min_tasks=8, **kw):
        self.table = {"*": fit_params(results, self.use_dist, **kw)}
        if self.level in ("dataset", "dataset_kind"):
            by = {}
            for r in results:
                by.setdefault(r["dataset"], []).append(r)
            for ds, L in by.items():
                if len(L) >= min_tasks:
                    self.table[ds] = fit_params(L, self.use_dist, **kw)
        if self.level == "dataset_kind":
            by = {}
            for r in results:
                by.setdefault(f'{r["dataset"]}|{r["kind"]}', []).append(r)
            for key, L in by.items():
                if len(L) >= min_tasks:
                    self.table[key] = fit_params(L, self.use_dist, **kw)
        return self

    def params(self, dataset, kind=None):
        for key in (f"{dataset}|{kind}", dataset, "*"):
            if key in self.table:
                return self.table[key]
        return {"s": 1.0, "c": 0.0, "k": 0.0, "dcap": np.inf}

    def __call__(self, sd, dataset, kind=None, dist=None):
        if dist is None:
            raise ValueError("DistCalibrator needs dist (distance to the nearest measured pixel); "
                             "use predict.calibrated_sd(cal, r) or cal.full_image(...)")
        p = self.params(dataset, kind)
        return apply(sd, dist, p["s"], p["c"], p["k"], p.get("dcap", np.inf))

    def full_image(self, sd_full, dataset, kind, input_mask):
        """sd over the whole image; input_mask True = missing."""
        return self(sd_full, dataset, kind, dist_to_measured(input_mask))

    def summary(self):
        import pandas as pd
        return pd.DataFrame(self.table).T[["s", "c", "k", "dcap", "n_images", "n_tasks", "crps"]]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"level": self.level, "use_dist": self.use_dist, "table": self.table}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            j = json.load(f)
        return cls(j["table"], j.get("level", "dataset"), j.get("use_dist", True))


# ----------------------------------------------------------------------------- honest before / after
def compare(results, configs=None, k=5, seed=0, cols=("nrmse", "crps", "calib_error", "coverage_90", "unc_err_corr")):
    """Cross-fit by IMAGES (fit on K-1 folds, score the held-out fold) for several calibrations.
    configs: {label: fit_fn(train_results) -> calibrator}. Default: v1 grid (dataset x kind) vs v2.2.
    Returns (overall, by_kind) DataFrames: rows = config, columns = metrics (by_kind: kind x metric)."""
    import pandas as pd

    from .metrics import aggregate
    from .predict import fit_calibrator, score_results
    if configs is None:
        configs = {"v1 (s, c) dataset×tipo": lambda tr: fit_calibrator(tr, mode="v1"),
                   "v2.2 (s, c) global": lambda tr: DistCalibrator(level="global", use_dist=False).fit(tr),
                   "v2.2 (s, c, k·d) global": lambda tr: DistCalibrator(level="global").fit(tr),
                   "v2.2 (s, c, k·d) dataset": lambda tr: DistCalibrator(level="dataset").fit(tr)}
    ids = sorted({r["id"] for r in results})
    fold = {i: f for i, f in zip(ids, np.random.default_rng(seed).permutation(len(ids)) % k)}
    rows = {name: [] for name in ["sin calibrar", *configs]}
    for f in range(k):
        tr = [r for r in results if fold[r["id"]] != f]
        te = [r for r in results if fold[r["id"]] == f]
        if not tr or not te:
            continue
        rows["sin calibrar"] += score_results(te, None)
        for name, fit_fn in configs.items():
            rows[name] += score_results(te, fit_fn(tr))
    overall, by_kind = {}, {}
    for name, rr in rows.items():
        agg = aggregate(rr)
        overall[name] = agg.loc["OVERALL", list(cols)]
        by_kind[name] = agg.drop(index="OVERALL")[list(cols)].stack()
    return pd.DataFrame(overall).T, pd.DataFrame(by_kind).T


def sigma_error_corr(results, cal=None, by="dataset"):
    """Pearson r between calibrated sigma and |error| per group (pooled hidden pixels): the 'r sigma-error'."""
    from .predict import calibrated_sd
    g = {}
    for r in results:
        sd = calibrated_sd(cal, r) if cal is not None else r["sd"]
        a = g.setdefault(r[by], ([], []))
        a[0].append(sd), a[1].append(np.abs(r["y"] - r["mu"]))
    return {k: float(np.corrcoef(np.concatenate(v[0]), np.concatenate(v[1]))[0, 1]) for k, v in g.items()}


__all__ = ["DistCalibrator", "fit_params", "apply", "dist_to_measured", "task_dist", "compare", "sigma_error_corr",
           "crps_np"]
