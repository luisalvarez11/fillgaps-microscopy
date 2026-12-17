"""U-Net with a Gaussian head (mean + std), optionally time-conditioned (for the bridge)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DOMAINS


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.emb(e)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b                     # FiLM from domain (+ time)
        h = self.c2(F.silu(h))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.qkv, self.o = _gn(c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).unbind(1)
        h = F.scaled_dot_product_attention(q.transpose(1, 2)[:, None], k.transpose(1, 2)[:, None],
                                           v.transpose(1, 2)[:, None])[:, 0]
        return x + self.o(h.transpose(1, 2).reshape(B, C, H, W))


def timestep_embedding(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class UNet(nn.Module):
    """in: [B, in_ch, H, W] (H, W any size; padded internally to a multiple of 2**levels)
    out: mean [B,1,H,W], std [B,1,H,W] (gaussian=True) or a single prediction."""

    def __init__(self, in_ch=2, base=48, mults=(1, 2, 4, 4), attn_levels=(3,), gaussian=True,
                 time_cond=False, n_domains=len(DOMAINS), emb_dim=128):
        super().__init__()
        self.gaussian, self.time_cond, self.levels = gaussian, time_cond, len(mults) - 1
        self.dom = nn.Embedding(n_domains, emb_dim)
        if time_cond:
            self.tmlp = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = base
        skips = []
        for i, ch in enumerate(chs):
            blk = nn.ModuleList([ResBlock(c, ch, emb_dim), ResBlock(ch, ch, emb_dim)])
            if i in attn_levels:
                blk.append(Attn(ch))
            self.down.append(blk)
            skips.append(ch)
            c = ch
            if i < len(chs) - 1:
                self.pool.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        self.mid = nn.ModuleList([ResBlock(c, c, emb_dim), Attn(c), ResBlock(c, c, emb_dim)])
        self.up, self.ups = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(chs))):
            ch = chs[i]
            blk = nn.ModuleList([ResBlock(c + skips[i], ch, emb_dim), ResBlock(ch, ch, emb_dim)])
            if i in attn_levels:
                blk.append(Attn(ch))
            self.up.append(blk)
            c = ch
            if i > 0:
                self.ups.append(nn.Conv2d(c, c, 3, padding=1))
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, 2 if gaussian else 1, 3, padding=1))

    def _run(self, blk, h, e):
        for layer in blk:
            h = layer(h, e) if isinstance(layer, ResBlock) else layer(h)
        return h

    def forward(self, x, domain, t=None):
        B, _, H, W = x.shape
        m = 2 ** self.levels
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        e = self.dom(domain)
        if self.time_cond:
            e = e + self.tmlp(timestep_embedding(t, e.shape[1]))
        h = self.inc(x)
        hs = []
        for i, blk in enumerate(self.down):
            h = self._run(blk, h, e)
            hs.append(h)
            if i < len(self.pool):
                h = self.pool[i](h)
        h = self._run(self.mid, h, e)
        for j, blk in enumerate(self.up):
            h = self._run(blk, torch.cat([h, hs.pop()], 1), e)
            if j < len(self.ups):
                h = self.ups[j](F.interpolate(h, scale_factor=2, mode="nearest"))
        o = self.out(h)[:, :, :H, :W].float()
        if not self.gaussian:
            return o
        mu, s = o[:, :1], o[:, 1:]
        sigma = F.softplus(s) + 1e-3
        return mu, sigma


def base_forward(model, x, mask, domain):
    """Gaussian inpainting net: returns mean (data-consistent: measured pixels kept) and std."""
    mu, sigma = model(torch.cat([x, mask], 1), domain)
    mu = torch.where(mask > 0.5, mu, x)
    sigma = torch.where(mask > 0.5, sigma, torch.full_like(sigma, 1e-3))
    return mu, sigma
