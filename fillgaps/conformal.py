"""Second-stage calibration with distribution-free guarantees, on top of calibrate.Calibrator.

Everything here works on the outputs of predict.run_tasks (self-supervised hold-out tasks on
1.27 images) and is CPU-only: no retraining.

1. RegionCalibrator  - sigma'' = s_b * sigma', with one scale per bin of
                       (mask kind) x (sigma' quantile) x (distance to the nearest measured pixel).
                       Fixes the "right on average, wrong locally" failure of a single global scale
                       and usually raises unc_err_corr. Idea: binned / local recalibration of
                       regression uncertainty (Levi et al. 2022; Angelopoulos et al. 2022 use a
                       single scale, Teneggi et al. 2023 one per pixel group).
2. crc_scale         - conformal risk control (Angelopoulos et al., ICLR 2024): one factor
                       lambda per kind such that E[fraction of hidden pixels outside the 90 %
                       interval of an image] <= alpha, with a finite-sample guarantee over images.
3. trust_threshold   - "trust mask" (in the spirit of Kutiel et al. 2023): the largest sigma
                       threshold tau such that, among pixels with sigma <= tau, the expected share
                       with |error| > delta is <= alpha (again controlled with CRC over images).
4. mix               - moment-matched mixture of two Gaussian predictives (ensemble + bridge).
5. crossfit          - split the calibration images in K folds, fit on K-1, score on the held-out
                       fold: an honest comparison of the variants (notebook 03 otherwise scores on
                       the same pixels it fits).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import norm

from .calibrate import S_GRID
from .metrics import LEVELS, coverage, crps_np

Z90 = norm.ppf(0.95)
DIST_EDGES = (0, 1.5, 3.5, 8.5, np.inf)           # px to the nearest measured pixel


# ----------------------------------------------------------------------------- features
def dist_to_measured(input_mask):
    """input_mask: True = missing (given to the model). Distance (px) of each pixel to the nearest measured one."""
    return distance_transform_edt(input_mask)


def add_features(results):
    """Adds r['dist'] (distance of each hidden pixel to the nearest measured pixel). In place."""
    for r in results:
        if "dist" not in r:
            in_mask = r.get("in_mask")
            if in_mask is None:          # run_tasks does not store the input mask: the hidden pixels plus the
                in_mask = r["hidden"]    # originally missing ones are both "missing"; hidden is a lower bound
            r["dist"] = dist_to_measured(in_mask)[r["hidden"]]
    return results


# ----------------------------------------------------------------------------- 1. binned scales
def _fit_scale(mu, sd, y, w_cal=1.0):
    best = (np.inf, 1.0)
    mad = np.mean(np.abs(y - mu)) + 1e-12
    for s in S_GRID:
        sd2 = s * sd
        v = np.mean(crps_np(mu, sd2, y)) / mad + w_cal * np.mean([abs(coverage(mu, sd2, y, p) - p) for p in LEVELS])
        if v < best[0]:
            best = (v, float(s))
    return best[1]


class RegionCalibrator:
    """Apply after the base Calibrator: sd2 = s_bin * sd1."""

    def __init__(self, n_sd_bins=4, min_pix=3000, max_pix=100_000, seed=0):
        self.n_sd_bins, self.min_pix, self.max_pix, self.seed = n_sd_bins, min_pix, max_pix, seed
        self.edges, self.scales = {}, {}

    def _bins(self, kind, sd, dist):
        e = self.edges.get(kind)
        if e is None:
            return np.zeros(sd.shape, int)
        b_sd = np.clip(np.searchsorted(e, sd, side="right") - 1, 0, len(e) - 2)
        b_d = np.clip(np.searchsorted(DIST_EDGES, dist, side="right") - 1, 0, len(DIST_EDGES) - 2)
        return b_sd * (len(DIST_EDGES) - 1) + b_d

    def fit(self, results, base_cal=None):
        add_features(results)
        rng = np.random.default_rng(self.seed)
        bykind = {}
        for r in results:
            from .predict import calibrated_sd
            sd = calibrated_sd(base_cal, r)
            bykind.setdefault(r["kind"], []).append((r["mu"], sd, r["y"], r["dist"]))
        for kind, L in bykind.items():
            mu, sd, y, dist = (np.concatenate([a[i] for a in L]) for i in range(4))
            if mu.size > self.max_pix:
                idx = rng.choice(mu.size, self.max_pix, replace=False)
                mu, sd, y, dist = mu[idx], sd[idx], y[idx], dist[idx]
            self.edges[kind] = np.quantile(sd, np.linspace(0, 1, self.n_sd_bins + 1))
            self.edges[kind][0], self.edges[kind][-1] = -np.inf, np.inf
            b = self._bins(kind, sd, dist)
            self.scales[kind] = {}
            for k in np.unique(b):
                sel = b == k
                if sel.sum() >= self.min_pix:
                    self.scales[kind][int(k)] = _fit_scale(mu[sel], sd[sel], y[sel])
        return self

    def __call__(self, sd, kind, dist):
        if kind not in self.scales:
            return sd
        b = self._bins(kind, sd, dist)
        s = np.ones_like(sd, dtype=np.float64)
        for k, v in self.scales[kind].items():
            s[b == k] = v
        return sd * s

    def full_image(self, sd_full, kind, input_mask):
        """For predict_127: sd over the whole image, input_mask True = missing."""
        return self(sd_full, kind, dist_to_measured(input_mask))


# ----------------------------------------------------------------------------- 2. conformal risk control
def crc_scale(results, sd_fn=None, alpha=0.10, z=Z90, grid=None, by="kind"):
    """Smallest lambda (per group) with (n/(n+1)) * mean_i miss_i(lambda) + 1/(n+1) <= alpha,
    miss_i = share of image i's hidden pixels with |y - mu| > z * lambda * sd.
    Guarantee (Angelopoulos et al. 2024, Thm 1): E[miss_test] <= alpha for an exchangeable new image.
    sd_fn(r) -> sd for that task (e.g. after the base / region calibrators); default r['sd']."""
    grid = np.exp(np.linspace(np.log(0.3), np.log(5), 200)) if grid is None else np.asarray(grid)
    groups = {}
    for r in results:
        sd = sd_fn(r) if sd_fn else r["sd"]
        a = np.abs(r["y"] - r["mu"]) / np.maximum(sd, 1e-12) / z          # covered iff a <= lambda
        groups.setdefault(r[by] if by else "*", []).append(np.sort(a))
    out = {}
    for g, L in groups.items():
        n = len(L)
        risk = np.array([np.mean([1 - np.searchsorted(a, lam, side="right") / len(a) for a in L]) for lam in grid])
        ok = (n / (n + 1)) * risk + 1 / (n + 1) <= alpha
        out[g] = {"lambda": float(grid[np.argmax(ok)]) if ok.any() else float(grid[-1]), "n_images": n,
                  "feasible": bool(ok.any())}
    return out


# ----------------------------------------------------------------------------- 3. trust mask
def trust_threshold(results, sd_fn=None, delta=0.05, alpha=0.05, rel_to_range=True, by="kind"):
    """Largest tau such that E_i[ #{trusted & |err| > delta} / #hidden_i ] is controlled at alpha (CRC),
    trusted = sd <= tau. delta is in units of the image's data range when rel_to_range.
    The risk is monotone in tau, as CRC needs. Returns {group: {tau, trusted_share}}."""
    groups = {}
    for r in results:
        sd = sd_fn(r) if sd_fn else r["sd"]
        d = delta * (float(np.nanmax(r["x"]) - np.nanmin(r["x"])) if rel_to_range else 1.0)
        bad = np.abs(r["y"] - r["mu"]) > d
        groups.setdefault(r[by] if by else "*", []).append((sd, bad))
    out = {}
    for g, L in groups.items():
        n = len(L)
        allsd = np.concatenate([s for s, _ in L])
        taus = np.quantile(allsd, np.linspace(0, 1, 101))
        best, share = -np.inf, 0.0
        for tau in taus:                                   # ascending: risk grows with tau
            risk = np.mean([np.mean((s <= tau) & b) for s, b in L])
            if (n / (n + 1)) * risk + 1 / (n + 1) > alpha:
                break
            best, share = float(tau), float(np.mean(allsd <= tau))
        out[g] = {"tau": best, "trusted_share": share, "n_images": n}
    return out


# ----------------------------------------------------------------------------- 4. mixture
def mix(mu_a, sd_a, mu_b, sd_b, w):
    """Moment-matched mixture w * N(mu_a, sd_a) + (1 - w) * N(mu_b, sd_b)."""
    mu = w * mu_a + (1 - w) * mu_b
    var = w * sd_a ** 2 + (1 - w) * sd_b ** 2 + w * (1 - w) * (mu_a - mu_b) ** 2
    return mu, np.sqrt(var)


def fit_mix_weight(res_a, res_b, grid=np.linspace(0, 1, 11)):
    """res_a, res_b: run_tasks outputs on the SAME tasks. Weight that minimises mean CRPS / MAE."""
    best = (np.inf, 1.0)
    for w in grid:
        v = []
        for a, b in zip(res_a, res_b):
            mu, sd = mix(a["mu"], a["sd"], b["mu"], b["sd"], w)
            v.append(np.mean(crps_np(mu, np.maximum(sd, 1e-12), a["y"])) / (np.mean(np.abs(a["y"] - a["mu"])) + 1e-12))
        if np.mean(v) < best[0]:
            best = (float(np.mean(v)), float(w))
    return best[1]


def mix_results(res_a, res_b, w):
    out = []
    for a, b in zip(res_a, res_b):
        mu, sd = mix(a["mu"], a["sd"], b["mu"], b["sd"], w)
        muf, sdf = mix(a["mu_full"], a["sd_full"], b["mu_full"], b["sd_full"], w)
        out.append({**a, "mu": mu, "sd": sd, "mu_full": muf, "sd_full": sdf})
    return out


# ----------------------------------------------------------------------------- 5. honest comparison
def crossfit(results, k=5, seed=0, region=True, crc=False, alpha=0.10, cal_mode="v1"):
    """Fits the calibrators on K-1 folds of IMAGES and scores the held-out fold.
    Returns rows (one per task) of 1.27 metrics, ready for metrics.aggregate."""
    from .predict import fit_calibrator, score_results
    add_features(results)
    ids = sorted({r["id"] for r in results})
    fold = {i: f for i, f in zip(ids, np.random.default_rng(seed).permutation(len(ids)) % k)}
    rows = []
    for f in range(k):
        tr = [r for r in results if fold[r["id"]] != f]
        te = [r for r in results if fold[r["id"]] == f]
        if not tr or not te:
            continue
        from .predict import calibrated_sd
        cal = fit_calibrator(tr, mode=cal_mode)
        sd_fn = lambda r, cal=cal: calibrated_sd(cal, r)          # noqa: E731
        if region:
            rc = RegionCalibrator().fit(tr, cal)
            sd_fn = lambda r, rc=rc, cal=cal: rc(calibrated_sd(cal, r), r["kind"], r["dist"])  # noqa: E731
        lam = crc_scale(tr, sd_fn, alpha) if crc else {}
        te2 = [{**r, "sd": sd_fn(r) * lam.get(r["kind"], {"lambda": 1.0})["lambda"]} for r in te]
        rows += score_results(te2, None)
    return rows
