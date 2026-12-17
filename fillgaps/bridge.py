"""I2SB-style Brownian bridge for inpainting, conditioned on the base Gaussian model.

Lesson from the APIC project: a bridge that starts from the regression output y_hat adds
almost no stochasticity, so its sample std underestimates the error 2-4x. Here the start
point inside the holes is  x1 = mu_base + sigma_base * eps  (a draw from the base model's
predictive), and the measured pixels are re-imposed after every step.

Network: UNet(time_cond=True, gaussian=False), input channels
  [x_t, x_cond, mask, mu_base, sigma_base]  ->  prediction of the clean image x0.
Forward process (inside the mask), t in [0, 1], t=1 is the start point:
  x_t = (1 - t) x0 + t x1 + sb * sqrt(t (1 - t)) * eps
Posterior step t -> t' < t given x0_hat (exact for the Brownian bridge pinned at x0):
  x_t' = x0_hat + (t'/t)(x_t - x0_hat) + sb * sqrt(t' (t - t') / t) * eps
"""
from __future__ import annotations

import torch

IN_CH = 5


def make_start(x, mask, mu_b, sd_b, start_scale=1.0, gen=None):
    eps = torch.randn(x.shape, device=x.device, generator=gen)
    return torch.where(mask > 0.5, mu_b + start_scale * sd_b * eps, x)


def bridge_train_loss(net, batch, mu_b, sd_b, sb=0.3, start_scale=1.0, w_fft=0.0, stem_idx=4):
    from .losses import _masked_mean, fourier_loss
    x, mask, y, lm, dom = batch["x"], batch["mask"], batch["target"], batch["loss_mask"], batch["domain"]
    # pixels missing in the input that have no ground truth (self-supervised samples): use mu_base
    unknown = (mask > 0.5) & (lm < 0.5)
    y_eff = torch.where(unknown, mu_b, y)
    x1 = make_start(x, mask, mu_b, sd_b, start_scale)
    t = torch.rand(x.shape[0], device=x.device).clamp(1e-3, 1.0)
    tt = t[:, None, None, None]
    xt = (1 - tt) * y_eff + tt * x1 + sb * torch.sqrt(tt * (1 - tt)) * torch.randn_like(x)
    xt = torch.where(mask > 0.5, xt, x)
    pred = net(torch.cat([xt, x, mask, mu_b, sd_b], 1), dom, t)
    pred = torch.where(mask > 0.5, pred, x)
    loss = {"l1": _masked_mean((pred - y).abs(), lm)}
    total = loss["l1"]
    if w_fft:
        sel = (dom == stem_idx) & batch["clean"].bool()
        if sel.any():
            loss["fft"] = fourier_loss(pred[sel], y[sel])
            total = total + w_fft * loss["fft"]
    loss["total"] = total
    return loss


@torch.no_grad()
def sample(net, x, mask, dom, mu_b, sd_b, n_samples=8, steps=10, sb=0.3, start_scale=1.0,
           stochastic=True, seed=0):
    """Returns samples [n_samples, B, 1, H, W]."""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    out = []
    ts = torch.linspace(1.0, 0.0, steps + 1, device=x.device)
    for _ in range(n_samples):
        xt = make_start(x, mask, mu_b, sd_b, start_scale, gen)
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            tb = t.expand(x.shape[0])
            x0 = net(torch.cat([xt, x, mask, mu_b, sd_b], 1), dom, tb).float()
            x0 = torch.where(mask > 0.5, x0, x)
            if tn <= 0:
                xt = x0
                break
            mean = x0 + (tn / t) * (xt - x0)
            if stochastic:
                std = sb * torch.sqrt(tn * (t - tn) / t)
                mean = mean + std * torch.randn(x.shape, device=x.device, generator=gen)
            xt = torch.where(mask > 0.5, mean, x)
        out.append(xt)
    return torch.stack(out)


@torch.no_grad()
def sample_resample(net, x, mask, dom, mu_b, sd_b, n_samples=8, steps=10, sb=0.3, start_scale=1.0,
                    jumps=3, seed=0):
    """Like `sample`, plus RePaint-style resampling (Lugmayr et al., CVPR 2022): after each step
    t -> t' the state is pushed back to t with the forward bridge towards the start point x1 and the
    step is redone, `jumps` times. This lets the filled region harmonise with the measured pixels at
    the hole borders. Cost: x (1 + jumps) network calls. No retraining.
    Forward bridge from t' back to t (Brownian bridge between x_t' at t' and x1 at 1):
      x_t = x_t' + (t - t')/(1 - t') (x1 - x_t') + sb sqrt((t - t')(1 - t)/(1 - t')) eps"""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    out = []
    ts = torch.linspace(1.0, 0.0, steps + 1, device=x.device)

    def step(xt, t, tn):
        x0 = net(torch.cat([xt, x, mask, mu_b, sd_b], 1), dom, t.expand(x.shape[0])).float()
        x0 = torch.where(mask > 0.5, x0, x)
        if tn <= 0:
            return x0
        mean = x0 + (tn / t) * (xt - x0)
        mean = mean + sb * torch.sqrt(tn * (t - tn) / t) * torch.randn(x.shape, device=x.device, generator=gen)
        return torch.where(mask > 0.5, mean, x)

    for _ in range(n_samples):
        x1 = make_start(x, mask, mu_b, sd_b, start_scale, gen)
        xt = x1
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            xn = step(xt, t, tn)
            if tn > 0 and i > 0:                       # the first step starts from x1 itself: nothing to harmonise
                for _ in range(jumps):
                    a = (t - tn) / (1 - tn)
                    std = sb * torch.sqrt((t - tn) * (1 - t) / (1 - tn))
                    back = xn + a * (x1 - xn) + std * torch.randn(x.shape, device=x.device, generator=gen)
                    back = torch.where(mask > 0.5, back, x)
                    xn = step(back, t, tn)
            xt = xn
        out.append(xt)
    return torch.stack(out)
