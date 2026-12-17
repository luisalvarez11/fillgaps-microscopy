"""1.2: predict which scan lines can be skipped in the next frame.

Idea: the lines the model can fill confidently from their neighbours are the ones not worth
measuring. For frame t we only have the past, so we score every row on frame t-1:

  1. leave-rows-out uncertainty: hide every k-th row (k offsets -> k forward passes) and
     read the model's predicted std on each hidden row  -> sigma_row  (how hard the row is);
  2. motion: change between frames t-2 and t-1 on each row -> where the sample is moving;
  3. score = sigma_row_z + alpha * motion_z ; skip the lowest-score rows, at most
     `max_run` consecutive skipped rows (long gaps are much harder to fill).

Evaluation (`evaluate_sequence`): measure frame t with the planned mask, reconstruct, and
compare with random and regular skipping at the same budget (+ an oracle that knows the
true per-row error of frame t, as an upper bound).
"""
from __future__ import annotations

import numpy as np

from . import data as D
from .metrics import score_127


def row_uncertainty(predict_fn, x_norm, domain, k=4, base_mask=None):
    H, W = x_norm.shape
    sig = np.zeros(H)
    for off in range(k):
        m = np.zeros((H, W), bool)
        m[off::k] = True
        if base_mask is not None:
            m |= base_mask
        _, sd = predict_fn(x_norm, m, domain)
        sig[off::k] = sd[off::k].mean(1)
    return sig


def _z(v):
    return (v - v.mean()) / (v.std() + 1e-8)


def plan_skip(sig_row, motion_row=None, frac=0.5, alpha=1.0, max_run=2, keep_edges=True):
    """Return bool[H]: True = skip this row in the next frame."""
    H = len(sig_row)
    score = _z(sig_row) + (alpha * _z(motion_row) if motion_row is not None else 0)
    order = np.argsort(score)
    skip = np.zeros(H, bool)
    n = int(round(frac * H))
    max_run = max(max_run, int(np.ceil(frac / max(1e-6, 1 - frac))))   # budget must be reachable
    for r in order:
        if skip.sum() >= n:
            break
        if keep_edges and r in (0, H - 1):
            continue
        left = 0
        while r - left - 1 >= 0 and skip[r - left - 1]:
            left += 1
        right = 0
        while r + right + 1 < H and skip[r + right + 1]:
            right += 1
        if left + right + 1 > max_run:
            continue
        skip[r] = True
    for r in order:                                   # still short of the budget: relax the run limit
        if skip.sum() >= n:
            break
        skip[r] = True
    return skip


def plan_skip_greedy(predict_fn, x_prev, domain, frac=0.5, rounds=4, motion_row=None, alpha=0.5, seed_share=0.5):
    """Sequential (SLADS-like) plan: measure a sparse regular grid of rows first, then add the rows
    the model is LEAST sure about given what is already measured, in `rounds` batches, re-running
    the model after each batch. Unlike the leave-rows-out score, the uncertainty of a row is read in
    the context of the rows that will really be there. Returns bool[H]: True = skip."""
    H, W = x_prev.shape
    n_meas = H - int(round(frac * H))
    n0 = max(2, int(round(seed_share * n_meas)))
    meas = np.zeros(H, bool)
    meas[np.round(np.linspace(0, H - 1, n0)).astype(int)] = True
    mz = _z(motion_row) if motion_row is not None else 0.0
    for k in range(rounds):
        left = n_meas - meas.sum()
        if left <= 0:
            break
        b = int(np.ceil(left / (rounds - k)))
        m = np.repeat(~meas[:, None], W, 1)
        _, sd = predict_fn(x_prev, m, domain)
        score = _z(sd.mean(1)) + alpha * mz
        score[meas] = -np.inf
        meas[np.argsort(score)[::-1][:b]] = True
    return ~meas


def baseline_skip(H, frac, kind, rng):
    skip = np.zeros(H, bool)
    n = int(round(frac * H))
    if kind == "random":
        skip[rng.choice(H, n, replace=False)] = True
    elif kind == "regular":
        idx = np.round(np.linspace(0, H - 1, n + 2)[1:-1]).astype(int) if n else []
        skip[idx] = True
    return skip


def pseudo_sequence(img, n=6, max_shift=6.0, seed=0):
    """When no time series is available: drifting + slowly deforming crops of one image."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    rng = np.random.default_rng(seed)
    H, W = img.shape
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    frames, dy, dx = [], 0.0, 0.0
    for t in range(n):
        dy += rng.normal(0, max_shift / 3)
        dx += rng.normal(0, max_shift / 3)
        warp = gaussian_filter(rng.standard_normal((2, H, W)), (0, 24, 24)) * 60 * (t > 0)
        frames.append(map_coordinates(img, [yy + dy + warp[0], xx + dx + warp[1]], order=1, mode="reflect"))
    return frames


def evaluate_sequence(predict_fn, frames, domain, fracs=(0.25, 0.5, 0.75), alpha=1.0, k=4, seed=0,
                      max_run=2, greedy=True):
    """frames: list of 2D arrays (clean). Returns list of metric rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(1, len(frames)):
        med, sc = D.norm_params(frames[t - 1])
        prev = D.normalize(frames[t - 1], med, sc)
        cur = D.normalize(frames[t], med, sc)
        motion = np.abs(prev - D.normalize(frames[t - 2], med, sc)).mean(1) if t >= 2 else None
        sig = row_uncertainty(predict_fn, prev, domain, k)
        # oracle: true per-row error on the current frame when rows are left out
        H = cur.shape[0]
        err_or = np.zeros(H)
        for off in range(k):
            m = np.zeros(cur.shape, bool); m[off::k] = True
            mu, _ = predict_fn(cur, m, domain)
            err_or[off::k] = np.abs(mu - cur)[off::k].mean(1)
        for frac in fracs:
            plans = {"uncertainty": plan_skip(sig, motion, frac, alpha, max_run),
                     "uncertainty_nomotion": plan_skip(sig, None, frac, alpha, max_run),
                     "random": baseline_skip(H, frac, "random", rng),
                     **({"greedy_sigma": plan_skip_greedy(predict_fn, prev, domain, frac, motion_row=motion)}
                        if greedy else {}),
                     "regular": baseline_skip(H, frac, "regular", rng),
                     "oracle": plan_skip(err_or, None, frac, 0, max_run)}
            for name, skip in plans.items():
                m = np.repeat(skip[:, None], cur.shape[1], 1)
                if not m.any():
                    continue
                mu, sd = predict_fn(cur, m, domain)
                s = score_127(cur, mu, sd, m, gt_full=cur, mu_full=mu)
                rows.append({"t": t, "frac": frac, "planner": name, "skipped": float(skip.mean()), **s})
    return rows
