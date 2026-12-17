"""Losses: Gaussian CRPS (the 1.27 metric), beta-NLL, Fourier and gradient terms."""
from __future__ import annotations

import math

import torch

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def _masked_mean(v, m):
    return (v * m).sum() / m.sum().clamp_min(1.0)


def crps_gaussian(mu, sigma, y):
    """Closed-form CRPS of N(mu, sigma^2) at y (per pixel)."""
    z = (y - mu) / sigma
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + torch.erf(z / _SQRT2))
    return sigma * (z * (2 * cdf - 1) + 2 * pdf - _INV_SQRT_PI)


def beta_nll(mu, sigma, y, beta=0.5):
    """beta-NLL (Seitzer et al. 2022): NLL weighted by sigma^(2 beta) (detached); avoids the
    'ignore hard pixels by inflating sigma' failure of plain NLL."""
    var = sigma * sigma
    nll = 0.5 * (torch.log(var) + (y - mu) ** 2 / var)
    if beta:
        nll = nll * var.detach() ** beta
    return nll


def fourier_loss(pred, target):
    """L1 between log-amplitude spectra of the full images (keeps lattice peaks / texture)."""
    fp = torch.fft.rfft2(pred.float(), norm="ortho").abs()
    ft = torch.fft.rfft2(target.float(), norm="ortho").abs()
    return (torch.log1p(fp) - torch.log1p(ft)).abs().mean()


def gradient_loss(pred, target, m):
    dyp, dxp = pred[..., 1:, :] - pred[..., :-1, :], pred[..., :, 1:] - pred[..., :, :-1]
    dyt, dxt = target[..., 1:, :] - target[..., :-1, :], target[..., :, 1:] - target[..., :, :-1]
    my, mx = m[..., 1:, :] * m[..., :-1, :], m[..., :, 1:] * m[..., :, :-1]
    return _masked_mean((dyp - dyt).abs(), my) + _masked_mean((dxp - dxt).abs(), mx)


def gaussian_inpaint_loss(mu, sigma, y, m, w_crps=1.0, w_nll=0.1, w_l1=0.0, w_fft=0.0, w_grad=0.0,
                          stem_mask=None):
    """m: loss mask (1 = pixel to score). stem_mask: [B] bool, Fourier term only on those."""
    out = {}
    out["crps"] = _masked_mean(crps_gaussian(mu, sigma, y), m)
    out["nll"] = _masked_mean(beta_nll(mu, sigma, y), m) if w_nll else mu.new_zeros(())
    out["l1"] = _masked_mean((mu - y).abs(), m) if w_l1 else mu.new_zeros(())
    total = w_crps * out["crps"] + w_nll * out["nll"] + w_l1 * out["l1"]
    if w_grad:
        out["grad"] = gradient_loss(mu, y, m)
        total = total + w_grad * out["grad"]
    if w_fft:
        sel = stem_mask if stem_mask is not None else torch.ones(mu.shape[0], dtype=torch.bool, device=mu.device)
        # only meaningful where the target is fully known (clean data): rows with full coverage
        if sel.any():
            out["fft"] = fourier_loss(mu[sel], y[sel])
            total = total + w_fft * out["fft"]
    out["total"] = total
    return out
