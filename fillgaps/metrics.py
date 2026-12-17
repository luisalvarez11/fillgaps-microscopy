"""Local copies of the 1.27 scoring metrics (computed on scored pixels, divided by data range),
plus reliability-diagram helpers. 1.2's evaluate.py (vendored) is used for 1.2 scores."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

LEVELS = (0.5, 0.8, 0.9, 0.95)


def crps_np(mu, sd, y):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def coverage(mu, sd, y, p):
    return float(np.mean(np.abs(y - mu) <= norm.ppf(0.5 + p / 2) * sd))


def score_127(y, mu, sd, m, data_range=None, gt_full=None, mu_full=None):
    """y, mu, sd: full 2D arrays; m: bool, pixels to score. data_range: of the true image."""
    yy, mm, ss = y[m].astype(np.float64), mu[m].astype(np.float64), np.maximum(sd[m], 1e-12)
    if data_range is None:
        data_range = float(np.nanmax(y) - np.nanmin(y)) or 1.0
    e = mm - yy
    out = {"nrmse": float(np.sqrt(np.mean(e ** 2)) / data_range), "nmae": float(np.mean(np.abs(e)) / data_range)}
    mse = np.mean(e ** 2)
    out["psnr"] = float(10 * np.log10(data_range ** 2 / max(mse, 1e-20)))
    out["pearson"] = float(np.corrcoef(yy, mm)[0, 1]) if yy.std() > 0 and mm.std() > 0 else 0.0
    out["crps"] = float(np.mean(crps_np(mm, ss, yy)) / data_range)
    out["calib_error"] = float(np.mean([abs(coverage(mm, ss, yy, p) - p) for p in LEVELS]))
    out["coverage_90"] = coverage(mm, ss, yy, 0.9)
    ae = np.abs(e)
    out["unc_err_corr"] = float(np.corrcoef(ss, ae)[0, 1]) if ss.std() > 0 and ae.std() > 0 else 0.0
    if gt_full is not None and mu_full is not None:
        from skimage.metrics import structural_similarity
        _, smap = structural_similarity(gt_full, mu_full, data_range=data_range, full=True)
        out["ssim"] = float(smap[m].mean())
    return out


def aggregate(rows, key="kind"):
    """rows: list of dicts with metrics + `key`. Mean per group, then mean over groups (as 1.27 does)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in (key, "id", "dataset", "domain") and np.issubdtype(df[c].dtype, np.number)]
    by = df.groupby(key)[num].mean()
    overall = by.mean().rename("OVERALL")
    return pd.concat([by, overall.to_frame().T])


def reliability(mu, sd, y, levels=np.linspace(0.05, 0.95, 19)):
    """Observed vs nominal coverage of central Gaussian intervals."""
    return np.array(levels), np.array([coverage(mu, sd, y, p) for p in levels])


def plot_reliability(curves, ax=None, title=""):
    """curves: {label: (mu, sd, y)} arrays of scored pixels."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
    for lab, (mu, sd, y) in curves.items():
        p, c = reliability(mu, sd, y)
        ax.plot(p, c, "o-", ms=3, label=lab)
    ax.set_xlabel("nominal coverage"), ax.set_ylabel("observed coverage"), ax.set_title(title)
    ax.legend(fontsize=7)
    return ax


def bragg_peaks(img, k=12, min_dist=3, dc_exclude=3, rel_thr=0.02):
    """Strongest local maxima of the (windowed) amplitude spectrum, DC excluded. Returns (rows, cols, amps)."""
    from scipy.ndimage import maximum_filter
    a = img - img.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(a * win)))
    cy, cx = np.array(F.shape) // 2
    yy, xx = np.ogrid[:F.shape[0], :F.shape[1]]
    F2 = F.copy()
    F2[(yy - cy) ** 2 + (xx - cx) ** 2 <= dc_exclude ** 2] = 0
    peaks = (F2 == maximum_filter(F2, size=2 * min_dist + 1)) & (F2 > rel_thr * F2.max())
    r, c = np.nonzero(peaks)
    order = np.argsort(F2[r, c])[::-1][:k]
    return r[order], c[order], F2[r[order], c[order]], F


def lattice_metrics(gt, rec, k=12, tol=1):
    """STEM lattice preservation (whole image):
      bragg_recall    share of the k strongest true Bragg peaks that are still a local maximum
                      (within +-tol px) in the reconstruction's spectrum   (higher is better, 1 = all kept)
      bragg_amp_ratio median amplitude ratio rec/true at those peaks      (1 = same strength; <1 = washed out)
      bragg_pos_err   mean distance (px in the spectrum) to the nearest reconstructed peak (lower is better)"""
    r, c, amp_t, _ = bragg_peaks(gt, k)
    if len(r) == 0:
        return {"bragg_recall": np.nan, "bragg_amp_ratio": np.nan, "bragg_pos_err": np.nan}
    rr, cc, _, Fr = bragg_peaks(rec, 3 * k)
    hit, dist, ratio = [], [], []
    for y, x, a in zip(r, c, amp_t):
        d = np.sqrt((rr - y) ** 2 + (cc - x) ** 2) if len(rr) else np.array([np.inf])
        hit.append(d.min() <= tol * np.sqrt(2))
        dist.append(float(min(d.min(), 10)))
        ratio.append(Fr[y, x] / (a + 1e-12))
    return {"bragg_recall": float(np.mean(hit)), "bragg_amp_ratio": float(np.median(ratio)),
            "bragg_pos_err": float(np.mean(dist))}
