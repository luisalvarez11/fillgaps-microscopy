"""Mask generators.

Convention everywhere in this package: mask is a bool array, True = missing pixel.

Two families:
  * the 12 damage types of the 1.2 starter kit (scar.py, vendored unchanged);
  * the 6 mask kinds of challenge 1.27 (scan_lines, random_lines, lakes, blobs,
    dropped_pixels, cutoff), re-implemented here because 1.27 does not ship its generator.
Plus a "bank" of the real 1.27 masks, used for self-supervised training and calibration.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from skimage.draw import line as draw_line

from . import scar

KINDS_127 = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]


# ----------------------------------------------------------------------------- 1.27 kinds
def m_scan_lines(shape, rng):
    H, W = shape
    m = np.zeros(shape, bool)
    if rng.random() < 0.5:                       # random skipped rows
        frac = rng.uniform(0.1, 0.6)
        m[rng.choice(H, int(frac * H), replace=False)] = True
    else:                                        # regular undersampling
        k = int(rng.integers(2, 6))
        off = int(rng.integers(0, k))
        if rng.random() < 0.5:
            m[off::k] = True                     # every k-th row missing
        else:
            m[:] = True
            m[off::k] = False                    # only every k-th row kept
    return m


def m_random_lines(shape, rng):
    H, W = shape
    m = np.zeros(shape, bool)
    for _ in range(int(rng.integers(5, 40))):
        r0, c0 = rng.integers(0, H), rng.integers(0, W)
        ang = rng.uniform(0, np.pi)
        L = max(H, W) * 2
        r1, c1 = int(r0 + L * np.sin(ang)), int(c0 + L * np.cos(ang))
        r0b, c0b = int(r0 - L * np.sin(ang)), int(c0 - L * np.cos(ang))
        rr, cc = draw_line(r0b, c0b, r1, c1)
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        m[rr[ok], cc[ok]] = True
    t = int(rng.integers(0, 3))
    if t:
        m = binary_dilation(m, iterations=t)
    return m


def m_lakes(shape, rng):
    H, W = shape
    noise = gaussian_filter(rng.standard_normal(shape), sigma=rng.uniform(6, 20) * max(H, W) / 256)
    noise = (noise - noise.mean()) / (noise.std() + 1e-8)
    frac = rng.uniform(0.08, 0.4)
    thr = np.quantile(noise, 1 - frac)
    return noise > thr


def m_blobs(shape, rng):
    H, W = shape
    m = np.zeros(shape, bool)
    yy, xx = np.ogrid[:H, :W]
    s = max(H, W) / 256
    for _ in range(int(rng.integers(20, 200))):
        r = rng.uniform(1, 8) * s
        cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    return m


def m_dropped_pixels(shape, rng):
    return rng.random(shape) < rng.uniform(0.1, 0.8)


def m_cutoff(shape, rng):
    H, W = shape
    m = np.zeros(shape, bool)
    b = int(H * rng.uniform(0.4, 0.9))           # scan runs top -> bottom and stops at row b
    m[b:] = True
    if rng.random() < 0.5:                        # sometimes the last line is only partial
        m[b - 1, int(W * rng.uniform(0.1, 0.9)):] = True
    return m


GEN_127 = {"scan_lines": m_scan_lines, "random_lines": m_random_lines, "lakes": m_lakes,
           "blobs": m_blobs, "dropped_pixels": m_dropped_pixels, "cutoff": m_cutoff}


def mask_127(shape, rng, kind=None):
    kind = kind or KINDS_127[int(rng.integers(len(KINDS_127)))]
    return GEN_127[kind](tuple(shape), rng), kind


def mask_12(shape, rng):
    specs = scar.random_specs(rng, k=(1, 2))
    m = scar.make_mask(tuple(shape), specs, seed=int(rng.integers(2**31)))
    return m, "+".join(s[0] for s in specs)


def random_mask(shape, rng, p127=0.6, min_frac=0.02, max_frac=0.85):
    """Draw a training mask; re-draw until its missing fraction is in [min_frac, max_frac]."""
    for _ in range(20):
        m, kind = mask_127(shape, rng) if rng.random() < p127 else mask_12(shape, rng)
        f = m.mean()
        if min_frac <= f <= max_frac:
            return m, kind
    return m, kind


# ----------------------------------------------------------------------------- real-mask bank
def augment_mask(m, rng, kind=None):
    """Flip / roll a real mask (keeps scan direction for line-type and cutoff masks)."""
    if kind == "cutoff":
        return m.copy()
    if rng.random() < 0.5:
        m = m[:, ::-1]
    if kind not in ("scan_lines",) and rng.random() < 0.5:
        m = m[::-1]
    m = np.roll(m, (int(rng.integers(m.shape[0])), int(rng.integers(m.shape[1]))), axis=(0, 1))
    return np.ascontiguousarray(m)


def cutoff_boundary(mask):
    """Row where a top->bottom scan stopped (first row from the bottom that is not fully missing + 1)."""
    full = mask.all(axis=1)
    b = mask.shape[0]
    while b > 0 and full[b - 1]:
        b -= 1
    return b


def selfsup_mask(orig_mask, kind, rng, bank=None):
    """New mask for self-supervision on an image whose pixels under `orig_mask` are unknown.

    Returns (input_mask, hidden): input_mask = what the model sees as missing (orig | new),
    hidden = pixels that were measured but are hidden now (the only pixels with a loss).
    The new mask imitates the same kind of damage, so calibration done on `hidden`
    transfers to the real missing pixels.
    """
    H, W = orig_mask.shape
    if kind == "cutoff":
        b = cutoff_boundary(orig_mask)
        h = int(max(4, b * rng.uniform(0.15, 0.45)))
        new = np.zeros_like(orig_mask)
        new[max(1, b - h):] = True
    elif bank and kind in bank and len(bank[kind]) > 0 and rng.random() < 0.7:
        new = augment_mask(bank[kind][int(rng.integers(len(bank[kind])))], rng, kind)
    else:
        new, _ = mask_127((H, W), rng, kind if kind in GEN_127 else None)
    hidden = new & ~orig_mask
    return orig_mask | new, hidden
