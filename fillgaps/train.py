"""Training loop for the base Gaussian U-Net and for the bridge.

* fp16 autocast + GradScaler (T4), AdamW, warmup + cosine to 0, EMA weights.
* Checkpoint every `ckpt_every` steps to <out>/last.pt (model, EMA, optimiser, scaler, step);
  re-running the same command resumes automatically. A Kaggle session can die at any time.
* `max_minutes` stops cleanly before the session limit.

CLI (one process per GPU, so the two T4s of Kaggle train two ensemble members at once):
    python -m fillgaps.train --config cfg.json --out /kaggle/working/runs/base_s0 --seed 0 --gpu 0
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import bridge as B
from . import data as D
from .losses import gaussian_inpaint_loss
from .model import UNet, base_forward

DEFAULT = {
    "mode": "base",                  # "base" | "bridge"
    "clean_dirs": [],                # folders with clean images (1.2 Zenodo, ...)
    "data127_dir": None,             # folder with <dataset>.npz from scoring_client.get_data
    "val_frac": 0.15,
    "p_selfsup": 0.5,                # share of batches from 1.27 self-supervision (if available)
    "p127_masks": 0.6,               # share of 1.27-type synthetic masks on clean images
    "crop": 128, "batch": 16, "workers": 2,
    "steps": 30000, "lr": 3e-4, "wd": 1e-4, "warmup": 500, "ema": 0.999,
    "base": 48, "mults": [1, 2, 4, 4],
    "w_crps": 1.0, "w_nll": 0.1, "w_l1": 0.0, "w_fft": 0.05, "w_grad": 0.1,
    "amp": True, "ckpt_every": 500, "log_every": 100, "max_minutes": 600,
    # bridge
    "base_ckpts": [], "sb": 0.3, "start_scale": 1.0,
}


def build_model(cfg):
    if cfg["mode"] == "base":
        return UNet(in_ch=2, base=cfg["base"], mults=tuple(cfg["mults"]), gaussian=True)
    return UNet(in_ch=B.IN_CH, base=cfg["base"], mults=tuple(cfg["mults"]), gaussian=False, time_cond=True)


def load_model(path, device="cpu", ema=True):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ck["cfg"]).to(device)
    m.load_state_dict(ck["ema" if ema and "ema" in ck else "model"])
    m.eval()
    return m, ck["cfg"]


def build_datasets(cfg, seed):
    sets, probs, val = [], [], {}
    if cfg["clean_dirs"]:
        items = [it for d in cfg["clean_dirs"] for it in D.scan_folder(d)]
        tr, va = D.split_items(items, cfg["val_frac"], seed=1234)          # fixed split for all members
        print(f"clean: {len(tr)} train frames, {len(va)} val frames")
        sets.append(D.CleanDataset(tr, cfg["crop"], 10**7, seed, cfg["p127_masks"]))
        probs.append(1 - cfg["p_selfsup"] if cfg["data127_dir"] else 1.0)
        val["clean"] = va
    if cfg["data127_dir"]:
        it127 = D.load_127(cfg["data127_dir"])
        tr, va = D.split_items(it127, cfg["val_frac"], seed=1234, key="id")
        bank = D.mask_bank(it127)
        print(f"1.27 self-sup: {len(tr)} train images, {len(va)} calib images")
        sets.append(D.SelfSupDataset(tr, cfg["crop"], 10**7, seed, bank))
        probs.append(cfg["p_selfsup"] if cfg["clean_dirs"] else 1.0)
        val["127"] = va
    return D.MixDataset(sets, probs, 10**7), val


class EMA:
    def __init__(self, model, decay):
        self.m, self.decay = copy.deepcopy(model).eval(), decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            else:
                e.copy_(p)


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))   # down to 0 (mattered in APIC/RESIN)


def train(cfg, out, seed=0, device=None):
    cfg = {**DEFAULT, **cfg}
    os.makedirs(out, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed), np.random.seed(seed)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg, "seed": seed}, f, indent=1)

    ds, _ = build_datasets(cfg, seed)
    dl = DataLoader(ds, batch_size=cfg["batch"], num_workers=cfg["workers"], pin_memory=True,
                    persistent_workers=cfg["workers"] > 0)
    model = build_model(cfg).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M on {device}")
    ema = EMA(model, cfg["ema"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    use_amp = cfg["amp"] and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    base_models = []
    if cfg["mode"] == "bridge":
        for p in cfg["base_ckpts"]:
            bm, _ = load_model(p, device)
            base_models.append(bm)
        assert base_models, "bridge needs base_ckpts"

    step, ck_path = 0, os.path.join(out, "last.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]), ema.m.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]), scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        print(f"resumed from step {step}")

    def save(tag="last"):
        tmp = ck_path + ".tmp"
        torch.save({"model": model.state_dict(), "ema": ema.m.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "cfg": cfg, "seed": seed}, tmp)
        os.replace(tmp, ck_path)
        if tag != "last":
            torch.save({"ema": ema.m.state_dict(), "model": model.state_dict(), "cfg": cfg, "step": step},
                       os.path.join(out, f"{tag}.pt"))

    t0, hist, it = time.time(), [], iter(dl)
    model.train()
    while step < cfg["steps"]:
        batch = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if cfg["mode"] == "base":
                mu, sd = base_forward(model, batch["x"], batch["mask"], batch["domain"])
                stem = (batch["domain"] == D.domain_index("stem")) & batch["clean"].bool()
                loss = gaussian_inpaint_loss(mu, sd, batch["target"], batch["loss_mask"],
                                             cfg["w_crps"], cfg["w_nll"], cfg["w_l1"], cfg["w_fft"],
                                             cfg["w_grad"], stem_mask=stem)
            else:
                with torch.no_grad():
                    bm = base_models[np.random.randint(len(base_models))]
                    mu_b, sd_b = base_forward(bm, batch["x"], batch["mask"], batch["domain"])
                loss = B.bridge_train_loss(model, batch, mu_b.float(), sd_b.float(), cfg["sb"],
                                           cfg["start_scale"], cfg["w_fft"], D.domain_index("stem"))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss["total"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        step += 1
        hist.append({k: float(v.detach()) for k, v in loss.items()})
        if step % cfg["log_every"] == 0:
            avg = {k: np.mean([h[k] for h in hist if k in h]) for k in hist[-1]}
            el = (time.time() - t0) / 60
            print(f"step {step:6d} | " + " ".join(f"{k} {v:.4f}" for k, v in avg.items())
                  + f" | lr {lr_at(step, cfg):.2e} | {el:.1f} min", flush=True)
            with open(os.path.join(out, "log.jsonl"), "a") as f:
                f.write(json.dumps({"step": step, **avg, "min": el}) + "\n")
            hist = []
        if step % cfg["ckpt_every"] == 0:
            save()
        if (time.time() - t0) / 60 > cfg["max_minutes"]:
            print("time budget reached, saving and stopping")
            break
    save("final" if step >= cfg["steps"] else "last")
    return os.path.join(out, "final.pt" if step >= cfg["steps"] else "last.pt")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=None)
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = json.load(f)
    dev = f"cuda:{a.gpu}" if a.gpu is not None and torch.cuda.is_available() else None
    if dev:
        torch.cuda.set_device(a.gpu)
    train(cfg, a.out, a.seed, dev)


if __name__ == "__main__":
    main()


def find_ckpts(kind="base", roots=("/kaggle/input", "/kaggle/working")):
    """One checkpoint per run folder (<root>/**/runs/<kind>_s*/): final.pt if present, else last.pt.
    Warns about members that did not finish, so the ensemble size is never silently reduced."""
    import glob
    dirs = {}
    for r in roots:
        for d in glob.glob(f"{r}/**/runs/{kind}_s*/", recursive=True):
            dirs.setdefault(os.path.basename(os.path.normpath(d)), d)   # one per seed
    out = []
    for name in sorted(dirs):
        d = dirs[name]
        for f in ("final.pt", "last.pt"):
            if os.path.exists(os.path.join(d, f)):
                out.append(os.path.join(d, f))
                if f == "last.pt":
                    step = torch.load(os.path.join(d, f), map_location="cpu", weights_only=False).get("step")
                    print(f"AVISO: {name} sin terminar, uso last.pt (paso {step})")
                break
        else:
            print(f"AVISO: {name} no tiene checkpoint")
    print(f"{kind}: {len(out)} checkpoints ->", [os.path.basename(os.path.dirname(p)) for p in out])
    return out
