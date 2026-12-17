"""1.2 video: closed-loop scan simulation with the greedy_sigma planner.

The microscope scans a frame. Round 0 measures a sparse regular grid of lines; after every round the
model reconstructs the frame from the lines measured so far and the planner adds the lines with the
highest predicted sigma (the same rule as scan_planner.plan_skip_greedy, without the motion term),
until the line budget is spent. The model only ever sees measured lines; the ground truth is used
for the |error| panel and the SSIM, which only exist in simulation.

closed_loop_scan(...)  -> history of rounds (mask, mu, sd, SSIM)
render_frames(...)     -> list of RGB uint8 frames (English labels, for the video)
save_gif(...)          -> GIF + PNG frames
pick_representative(.) -> runs the loop on several images and returns the one with the MEDIAN final
                          SSIM (not the best), plus the distribution, so the headline is honest.
"""
from __future__ import annotations

import os

import numpy as np

from . import data as D


def _ssim_full(x, mu_full):
    from .evaluate import compute_metrics
    return float(compute_metrics(x, mu_full, None)["SSIM"])


def _psnr_missing(x, mu, m):
    dr = float(x.max() - x.min()) or 1.0
    mse = float(np.mean((mu[m] - x[m]) ** 2)) if m.any() else 0.0
    return float(10 * np.log10(dr ** 2 / max(mse, 1e-20)))


def closed_loop_scan(predict_fn, img, domain, frac=0.5, rounds=4, seed_share=0.5, normalized=False):
    """predict_fn(x_norm, mask, domain) -> (mu, sd); mask True = missing. frac = share of lines skipped.
    Defaults = plan_skip_greedy's (the 'greedy_sigma' row of notebook 04)."""
    if normalized:
        x = np.asarray(img, np.float32)
    else:
        med, sc = D.norm_params(img)
        x = D.normalize(np.asarray(img, np.float32), med, sc)
    H, W = x.shape
    n_meas = H - int(round(frac * H))
    n0 = max(2, int(round(seed_share * n_meas)))
    meas = np.zeros(H, bool)
    meas[np.round(np.linspace(0, H - 1, n0)).astype(int)] = True
    hist = []
    for k in range(rounds + 1):
        m = np.repeat(~meas[:, None], W, 1)
        mu, sd = predict_fn(x, m, domain)
        mu_full = np.where(m, mu, x)
        row_sd = np.where(meas, -np.inf, sd.mean(1))
        left = n_meas - int(meas.sum())
        b = int(np.ceil(left / (rounds - k))) if (left > 0 and k < rounds) else 0
        pick = np.argsort(row_sd)[::-1][:b] if b else np.array([], int)
        hist.append({"round": k, "meas": meas.copy(), "mu": mu_full, "sd": np.where(m, sd, 0.0), "next": pick,
                     "measured_share": float(meas.mean()), "ssim": _ssim_full(x, mu_full),
                     "psnr_missing": _psnr_missing(x, mu_full, m) if m.any() else np.inf})
        if not b:
            break
        meas[pick] = True
    # same budget, regular skipping (baseline) and everything measured (reference)
    reg = np.ones(H, bool)
    reg[np.round(np.linspace(0, H - 1, n_meas)).astype(int)] = False
    mr = np.repeat(reg[:, None], W, 1)
    mu_r, _ = predict_fn(x, mr, domain)
    mu_r = np.where(mr, mu_r, x)
    final = hist[-1]
    skipped_sd = np.where(~final["meas"], final["sd"].mean(1), -np.inf)
    n_rescan = max(1, int(round(0.05 * H)))
    return {"x": x, "hist": hist, "frac_skipped": 1 - final["measured_share"],
            "ssim": final["ssim"], "ssim_regular": _ssim_full(x, mu_r), "psnr_missing": final["psnr_missing"],
            "psnr_missing_regular": _psnr_missing(x, mu_r, mr),
            "rescan_rows": np.sort(np.argsort(skipped_sd)[::-1][:n_rescan])}


def pick_representative(predict_fn, items, frac=0.5, n=10, **kw):
    """items: dicts with 'img' and 'domain' (notebook 04's test_items). Returns (demo, table):
    demo = run whose final SSIM is the median of the n runs, table = one row per image."""
    import pandas as pd
    by = {}
    for it in items:                                   # round-robin over domains, so no domain dominates
        by.setdefault(it["domain"], []).append(it)
    order = [L[i] for i in range(max(map(len, by.values()), default=0)) for L in by.values() if i < len(L)]
    runs, rows = [], []
    for i, it in enumerate(order[:n]):
        r = closed_loop_scan(predict_fn, it["img"], it["domain"], frac=frac, **kw)
        runs.append(r)
        rows.append({"i": i, "domain": it["domain"], "skipped": r["frac_skipped"], "ssim_greedy": r["ssim"],
                     "ssim_regular": r["ssim_regular"], "psnr_missing_greedy": r["psnr_missing"],
                     "psnr_missing_regular": r["psnr_missing_regular"]})
    tab = pd.DataFrame(rows)
    j = int((tab.ssim_greedy - tab.ssim_greedy.median()).abs().idxmin())
    return runs[j], tab


def render_frames(run, title="Closed-loop scan · greedy σ planner", hold_last=4, dpi=100, sd_vmax=None,
                  show_regular=True):
    """RGB uint8 frames: per round, (a) the planner's pick drawn on the σ map, (b) the new reconstruction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    x, hist = run["x"], run["hist"]
    H, W = x.shape
    lo, hi = np.percentile(x, [0.5, 99.5])
    sd_vmax = sd_vmax or float(np.percentile(hist[0]["sd"][hist[0]["sd"] > 0], 99)) or 1.0
    err_vmax = float(np.percentile(np.abs(hist[0]["mu"] - x), 99.5)) or 1.0
    frames = []

    def draw(h, show_pick, final=False):
        fig, ax = plt.subplots(1, 4, figsize=(13.6, 4.0), dpi=dpi)
        meas_img = np.where(h["meas"][:, None], x, np.nan)
        ax[0].imshow(np.zeros_like(x), cmap="gray", vmin=0, vmax=1)
        ax[0].imshow(meas_img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax[1].imshow(h["mu"], cmap="gray", vmin=lo, vmax=hi)
        ax[2].imshow(h["sd"], cmap="magma", vmin=0, vmax=sd_vmax)
        ax[3].imshow(np.abs(h["mu"] - x), cmap="inferno", vmin=0, vmax=err_vmax)
        heads = [f"Measured lines ({100 * h['measured_share']:.0f}%)", "Reconstruction",
                 "Uncertainty σ (model)", "|error| (simulation only)"]
        if show_pick and len(h["next"]):
            for r in h["next"]:
                for a in (ax[0], ax[2]):
                    a.add_patch(Rectangle((-0.5, r - 0.5), W, 1, color="#22d3ee", alpha=0.55, lw=0))
            heads[2] = f"σ → next {len(h['next'])} lines to scan"
        if final:
            for r in run["rescan_rows"]:
                ax[2].add_patch(Rectangle((-0.5, r - 0.5), W, 1, fill=False, ec="#22d3ee", lw=1.2))
            heads[2] = "σ → rescan here (cyan)"
        for a, t in zip(ax, heads):
            a.set_title(t, fontsize=11), a.axis("off")
        if final:
            sup = f"Skip {100 * run['frac_skipped']:.0f}% of the lines · SSIM {run['ssim']:.3f} · σ shows where to rescan"
            if show_regular:
                sup += f"  (regular grid, same budget: SSIM {run['ssim_regular']:.3f})"
        else:
            sup = (f"{title}  ·  round {h['round']}  ·  lines measured {100 * h['measured_share']:.0f}%  ·  "
                   f"SSIM {h['ssim']:.3f}")
        fig.suptitle(sup, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return a

    for h in hist:
        frames.append(draw(h, False))
        if len(h["next"]):
            frames.append(draw(h, True))
    frames += [draw(hist[-1], False, final=True)] * hold_last
    return frames


def save_gif(frames, path, ms=900):
    """GIF at `path` and every distinct frame as PNG next to it (for the video editor)."""
    from PIL import Image
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0)
    stem = os.path.splitext(path)[0]
    os.makedirs(stem + "_frames", exist_ok=True)
    last = None
    for i, f in enumerate(frames):
        if last is not None and np.array_equal(f, last):
            continue
        Image.fromarray(f).save(f"{stem}_frames/{i:03d}.png")
        last = f
    return path
