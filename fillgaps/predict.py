"""Inference: ensemble + flip TTA (mixture moments), bridge sampling, 1.27 calibration and submission."""
from __future__ import annotations

import numpy as np
import torch

from . import bridge as B
from . import data as D
from . import masks as M
from .calibrate import Calibrator
from .model import base_forward

FLIPS = [(), (-1,), (-2,), (-2, -1)]


def _tens(a, device):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None].to(device)


@torch.no_grad()
def predict_base(models, x_norm, mask, domain, tta=True, device="cuda", amp=True):
    """x_norm: 2D normalised image (any value in holes), mask: True = missing.
    Returns mu, sd (2D, normalised units) of the Gaussian mixture over members x flips:
        mu = mean(mu_i), var = mean(sd_i^2) + var(mu_i)   (aleatoric + epistemic)."""
    x = _tens(np.where(mask, 0, np.nan_to_num(x_norm)), device)
    m = _tens(mask, device)
    dom = torch.tensor([D.domain_index(domain)], device=device)
    mus, vars_ = [], []
    flips = FLIPS if tta else [()]
    if tta and domain != "stem" and mask.all(axis=1).sum() > 0:
        flips = [(), (-1,)]          # keep scan direction (top->bottom) for line/cutoff data
    for net in models:
        for f in flips:
            xf, mf = (x.flip(f), m.flip(f)) if f else (x, m)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.startswith("cuda")):
                mu, sd = base_forward(net, xf, mf, dom)
            mu, sd = (mu.flip(f), sd.flip(f)) if f else (mu, sd)
            mus.append(mu.float()), vars_.append(sd.float() ** 2)
    mus, vars_ = torch.stack(mus), torch.stack(vars_)
    mu = mus.mean(0)
    var = vars_.mean(0) + mus.var(0, unbiased=False)
    mu = torch.where(m > 0.5, mu, x)
    return mu[0, 0].cpu().numpy(), np.sqrt(var[0, 0].cpu().numpy())


@torch.no_grad()
def predict_bridge(bridge_net, base_models, x_norm, mask, domain, n_samples=16, steps=10, sb=0.3,
                   start_scale=1.0, device="cuda", seed=0, combine="mixture", jumps=0):
    """Samples from the bridge. Returns mu, sd, samples.
    combine="mixture": var = var(samples) + mean base aleatoric var scaled by 0 (samples only), i.e.
    the std across bridge samples; calibrate afterwards."""
    mu_b, sd_b = predict_base(base_models, x_norm, mask, domain, tta=False, device=device)
    x = _tens(np.where(mask, 0, np.nan_to_num(x_norm)), device)
    m = _tens(mask, device)
    dom = torch.tensor([D.domain_index(domain)], device=device)
    if jumps:      # RePaint-style resampling (bridge.sample_resample)
        s = B.sample_resample(bridge_net, x, m, dom, _tens(mu_b, device), _tens(sd_b, device), n_samples, steps, sb,
                              start_scale, jumps, seed)[:, 0, 0].cpu().numpy()
    else:
        s = B.sample(bridge_net, x, m, dom, _tens(mu_b, device), _tens(sd_b, device), n_samples, steps, sb,
                     start_scale, True, seed)[:, 0, 0].cpu().numpy()
    mu = s.mean(0)
    sd = s.std(0)
    return np.where(mask, mu, x_norm), np.where(mask, np.maximum(sd, 1e-4), 1e-3), s


# ----------------------------------------------------------------------------- 1.27 pipeline
def selfsup_holdout(items127, n_draws=3, seed=0):
    """Fixed self-supervised tasks on held-out 1.27 images: (item, input_mask, hidden)."""
    rng = np.random.default_rng(seed)
    bank = D.mask_bank(items127)
    tasks = []
    for it in items127:
        for _ in range(n_draws):
            in_mask, hidden = M.selfsup_mask(it["mask"], it["kind"], rng, bank)
            if hidden.sum() >= 50:
                tasks.append((it, in_mask, hidden))
    return tasks


def run_tasks(predict_fn, tasks):
    """predict_fn(x_norm, mask, domain) -> (mu, sd). Returns per-task normalised arrays."""
    out = []
    for it, in_mask, hidden in tasks:
        med, sc = D.norm_params(it["masked"], ~it["mask"])
        x = D.normalize(it["masked"], med, sc)
        mu, sd = predict_fn(x, in_mask, it["domain"])
        out.append({"id": it["id"], "dataset": it["dataset"], "kind": it["kind"],
                    "mu": mu[hidden], "sd": sd[hidden], "y": x[hidden], "scale": sc,
                    "mu_full": mu, "sd_full": sd, "x": x, "hidden": hidden, "in_mask": in_mask})
    return out


def fit_calibrator(results, min_pix=2000, mode="v1", level="dataset"):
    """mode="v1": grid-searched (s, c) per dataset x kind (calibrate.Calibrator).
    mode="dist": v2.2 sigma' = sqrt((s sigma)^2 + (c + k d)^2) per dataset (distcal.DistCalibrator), fast."""
    if mode == "dist":
        from .distcal import DistCalibrator
        return DistCalibrator(level=level).fit(results)
    pix = {}
    for r in results:
        k = (r["dataset"], r["kind"])
        a = pix.setdefault(k, ([], [], []))
        a[0].append(r["mu"]), a[1].append(r["sd"]), a[2].append(r["y"])
    pix = {k: tuple(np.concatenate(v) for v in vv) for k, vv in pix.items()}
    return Calibrator().fit(pix, min_pix=min_pix)


def calibrated_sd(calibrator, r):
    """Calibrated sd of the hidden pixels of a run_tasks result, for either calibrator type."""
    if calibrator is None:
        return r["sd"]
    if getattr(calibrator, "needs_dist", False):
        from .distcal import task_dist
        return calibrator(r["sd"], r["dataset"], r["kind"], dist=task_dist(r))
    return calibrator(r["sd"], r["dataset"], r["kind"])


def score_results(results, calibrator=None):
    """Local 1.27-style metrics on self-sup hidden pixels (data range of measured pixels)."""
    from .metrics import score_127
    rows = []
    for r in results:
        sd = calibrated_sd(calibrator, r)
        x = r["x"]
        dr = float(np.nanmax(x) - np.nanmin(x))
        y = np.zeros_like(r["mu_full"]); mu = np.zeros_like(y); s = np.ones_like(y)
        h = r["hidden"]
        y[h], mu[h], s[h] = r["y"], r["mu"], sd
        rows.append({"id": r["id"], "dataset": r["dataset"], "kind": r["kind"], **score_127(y, mu, s, h, dr)})
    return rows


def predict_127(predict_fn, items127, calibrator=None, region=None, crc=None):
    """Final predictions in the original units, ready for scoring_client.check().
    region: conformal.RegionCalibrator (after calibrator); crc: {kind: {"lambda": ..}} from conformal.crc_scale."""
    preds = {}
    for it in items127:
        med, sc = D.norm_params(it["masked"], ~it["mask"])
        x = D.normalize(it["masked"], med, sc)
        mu, sd = predict_fn(x, it["mask"], it["domain"])
        if getattr(calibrator, "needs_dist", False):
            sd = calibrator.full_image(sd, it["dataset"], it["kind"], it["mask"])
        elif calibrator is not None:
            sd = calibrator(sd, it["dataset"], it["kind"])
        if region is not None:
            sd = region.full_image(sd, it["kind"], it["mask"])
        if crc is not None:
            sd = sd * crc.get(it["kind"], {"lambda": 1.0})["lambda"]
        mean = np.where(it["mask"], D.denormalize(mu, med, sc), it["masked"])
        std = np.where(it["mask"], sd * sc, 0.0)
        preds[it["id"]] = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    return preds


def predict_mixture(base_models, bridge_net, x_norm, mask, domain, w, n_samples=16, steps=10, sb=0.3,
                    device="cuda", jumps=0, seed=0):
    """Moment-matched mixture w * ensemble(+TTA) + (1 - w) * bridge, as fitted by conformal.fit_mix_weight.
    Same (mu, sd) interface as predict_base, so it plugs into run_tasks / predict_127 / the calibrators."""
    from .conformal import mix
    mu_e, sd_e = predict_base(base_models, x_norm, mask, domain, tta=True, device=device)
    if w >= 1:
        return mu_e, sd_e
    mu_b, sd_b, _ = predict_bridge(bridge_net, base_models, x_norm, mask, domain, n_samples, steps, sb,
                                   device=device, seed=seed, jumps=jumps)
    mu, sd = mix(mu_e, sd_e, mu_b, sd_b, w)
    return np.where(mask, mu, x_norm), np.where(mask, sd, sd_e)
