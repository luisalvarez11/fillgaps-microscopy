"""Loading, normalisation and training datasets."""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import masks as M

DOMAINS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem", "sicm", "other"]
EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".npz", ".bmp"}


def domain_from_name(name: str) -> str:
    n = name.lower()
    for key, dom in [("haadf", "stem"), ("stem", "stem"), ("graphene", "stem"), ("sicm", "sicm"),
                     ("kpfm", "kpfm"), ("potential", "kpfm"),                 # before "pfm" (kpfm contains pfm)
                     ("pfm", "pfm_amplitude"), ("piezo", "pfm_amplitude"), ("topo", "topography"), ("height", "afm_height"),
                     ("afm", "afm_height"), ("spm", "afm_height")]:
        if key in n:
            return dom
    return "other"


def domain_index(dom: str) -> int:
    return DOMAINS.index(dom) if dom in DOMAINS else DOMAINS.index("other")


# ----------------------------------------------------------------------------- reading
def _to_frames(a):
    """Any array -> list of 2D float32 frames."""
    a = np.asarray(a)
    a = np.squeeze(a)
    if a.ndim == 2:
        return [a.astype(np.float32)]
    if a.ndim == 3:
        if a.shape[-1] in (3, 4):                       # colour -> grey
            return [a[..., :3].astype(np.float32).mean(-1)]
        return [f.astype(np.float32) for f in a]        # (N, H, W) stack / time series
    if a.ndim == 4:
        return [f for x in a for f in _to_frames(x)]
    return []


def read_frames(path):
    p = str(path)
    ext = Path(p).suffix.lower()
    if ext in (".tif", ".tiff"):
        import tifffile
        return _to_frames(tifffile.imread(p))
    if ext == ".npy":
        return _to_frames(np.load(p))
    if ext == ".npz":
        z = np.load(p)
        return [f for k in z.files for f in _to_frames(z[k])]
    from PIL import Image
    return _to_frames(np.array(Image.open(p)))


def extract_archives(root):
    for z in Path(root).rglob("*.zip"):
        out = z.with_suffix("")
        if not out.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(out)


def scan_folder(root, min_size=64):
    """Walk a folder of clean images. Returns list of dicts {img, domain, source, seq, t}.
    Multi-frame files are kept as sequences (seq = file path, t = frame index)."""
    items = []
    root = Path(root)
    paths = sorted(root.rglob("*"))
    zips = [p for p in paths if p.suffix.lower() == ".zip"]
    if zips:                                        # inputs are read-only: extract to /tmp and scan there too
        for z in zips:
            out = Path("/tmp/fillgaps_unzip") / z.relative_to(root).with_suffix("")
            if not out.exists():
                print("descomprimiendo", z)
                with zipfile.ZipFile(z) as f:
                    f.extractall(out)
            paths += [(q, out.parent) for q in sorted(out.rglob("*"))]
    import collections
    skipped = collections.Counter()
    for p in paths:
        base = root
        if isinstance(p, tuple):
            p, base = p
        if p.is_dir():
            continue
        if p.suffix.lower() not in EXTS:
            if p.suffix.lower() not in (".zip", ".json", ".csv", ".txt", ".md", ""):
                skipped[p.suffix.lower()] += 1
            continue
        if "mask" in p.name.lower():
            continue
        try:
            frames = read_frames(p)
        except Exception as e:                           # noqa: BLE001
            print("skip", p, e)
            continue
        dom = domain_from_name(str(p.relative_to(base)))
        for t, f in enumerate(frames):
            if min(f.shape) < min_size or not np.isfinite(f).any():
                continue
            items.append({"img": f, "domain": dom, "source": str(p), "seq": str(p), "t": t})
    if skipped:
        print("AVISO: ficheros con formato no soportado, ignorados:", dict(skipped),
              "-> conviértelos a .tif o .npy (p. ej. con gwyfile, sidpy, hyperspy o ncempy)")
    if not items:
        print("AVISO: 0 imágenes leídas en", root)
    return items


def load_127(data_dir, datasets=None):
    """Masked 1.27 data as downloaded by scoring_client.get_data -> list of dicts."""
    out = []
    datasets = datasets or [d for d in DOMAINS[:5] if os.path.exists(os.path.join(data_dir, f"{d}.npz"))]
    for ds in datasets:
        z = np.load(os.path.join(data_dir, f"{ds}.npz"))
        with open(os.path.join(data_dir, f"{ds}_manifest.json")) as f:
            man = {e["id"]: e for e in json.load(f)}
        d = {}
        for key in z.files:
            sid, field = key.rsplit("__", 1)
            d.setdefault(sid, {})[field] = z[key]
        for sid, v in d.items():
            out.append({"id": sid, "dataset": ds, "domain": ds, "masked": v["masked"].astype(np.float32),
                        "mask": v["mask"].astype(bool), "kind": man[sid]["mask_kind"]})
    return out


def mask_bank(items127):
    bank = {}
    for it in items127:
        bank.setdefault(it["kind"], []).append(it["mask"])
    return bank


# ----------------------------------------------------------------------------- normalisation
def norm_params(img, valid=None):
    v = img[valid] if valid is not None else img[np.isfinite(img)]
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [0.5, 99.5])
    med = float(np.median(v))
    scale = float(hi - lo) or float(v.std()) or 1.0
    return med, scale


def normalize(img, med, scale):
    return (img - med) / scale


def denormalize(x, med, scale):
    return x * scale + med


# ----------------------------------------------------------------------------- crops / aug
def random_crop(arrs, size, rng):
    H, W = arrs[0].shape
    if H < size or W < size:
        ph, pw = max(0, size - H), max(0, size - W)
        arrs = [np.pad(a, ((0, ph), (0, pw)), mode="reflect" if a.dtype != bool else "constant")
                for a in arrs]
        H, W = arrs[0].shape
    y, x = int(rng.integers(0, H - size + 1)), int(rng.integers(0, W - size + 1))
    return [a[y:y + size, x:x + size] for a in arrs]


def augment(arrs, rng, allow_rot=True):
    """Flips always; transpose (swaps scan direction) only sometimes."""
    if rng.random() < 0.5:
        arrs = [a[:, ::-1] for a in arrs]
    if rng.random() < 0.5:
        arrs = [a[::-1] for a in arrs]
    if allow_rot and rng.random() < 0.2:
        arrs = [a.T for a in arrs]
    return [np.ascontiguousarray(a) for a in arrs]


def make_sample(x_norm, in_mask, loss_mask, domain, target=None, clean=True):
    """Network input: [masked image (0 in holes), mask, one-hot domain]."""
    xin = np.where(in_mask, 0.0, x_norm).astype(np.float32)
    tgt = np.where(np.isfinite(x_norm), x_norm, 0.0).astype(np.float32) if target is None else target
    return {"x": torch.from_numpy(xin)[None], "mask": torch.from_numpy(in_mask.astype(np.float32))[None],
            "target": torch.from_numpy(tgt.astype(np.float32))[None],
            "loss_mask": torch.from_numpy(loss_mask.astype(np.float32))[None],
            "domain": torch.tensor(domain_index(domain)), "clean": torch.tensor(bool(clean))}


class CleanDataset(Dataset):
    """Clean images (1.2 Zenodo, or anything with ground truth) + synthetic masks."""

    def __init__(self, items, size=128, length=20000, seed=0, p127=0.6):
        self.items, self.size, self.length, self.seed, self.p127 = items, size, length, seed, p127
        self.params = [norm_params(it["img"]) for it in items]

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, np.random.randint(1 << 30)))
        j = int(rng.integers(len(self.items)))
        it = self.items[j]
        x = normalize(it["img"], *self.params[j])
        (x,) = augment(random_crop([x], self.size, rng), rng)
        m, _ = M.random_mask(x.shape, rng, p127=self.p127)
        return make_sample(x, m, m, it["domain"])


class SelfSupDataset(Dataset):
    """Self-supervision on masked images without ground truth (1.27): hide measured pixels
    with a mask of the same kind, learn to predict them."""

    def __init__(self, items127, size=128, length=20000, seed=0, bank=None):
        self.items, self.size, self.length, self.seed = items127, size, length, seed
        self.bank = bank if bank is not None else mask_bank(items127)
        self.params = [norm_params(it["masked"], ~it["mask"]) for it in items127]

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, np.random.randint(1 << 30)))
        for _ in range(10):
            j = int(rng.integers(len(self.items)))
            it = self.items[j]
            in_mask, hidden = M.selfsup_mask(it["mask"], it["kind"], rng, self.bank)
            x = normalize(it["masked"], *self.params[j])
            allow_rot = it["kind"] not in ("cutoff", "scan_lines")
            if it["kind"] == "cutoff":           # keep the boundary inside the crop
                x, in_mask, hidden = _crop_around_rows(x, in_mask, hidden, self.size, rng)
            else:
                x, in_mask, hidden = random_crop([x, in_mask, hidden], self.size, rng)
            x, in_mask, hidden = augment([x, in_mask, hidden], rng, allow_rot)
            if hidden.sum() >= 16:
                break
        hidden = hidden & np.isfinite(x)
        return make_sample(np.nan_to_num(x), in_mask, hidden, it["domain"], clean=False)


def _crop_around_rows(x, in_mask, hidden, size, rng):
    H, W = x.shape
    rows = np.where(hidden.any(1))[0]
    c = int(rows.mean()) if len(rows) else H // 2
    y = int(np.clip(c - rng.integers(size // 4, 3 * size // 4), 0, max(0, H - size)))
    xs = int(rng.integers(0, max(1, W - size + 1)))
    sl = (slice(y, y + size), slice(xs, xs + size))
    out = [x[sl], in_mask[sl], hidden[sl]]
    if out[0].shape != (size, size):
        out = random_crop(out, size, rng)
    # flip left-right only (vertical flip would reverse the scan direction)
    if rng.random() < 0.5:
        out = [np.ascontiguousarray(a[:, ::-1]) for a in out]
    return out


class MixDataset(Dataset):
    """Draws from several datasets with given probabilities."""

    def __init__(self, datasets, probs, length=20000):
        self.ds, self.p, self.length = datasets, np.asarray(probs, float) / np.sum(probs), length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        k = np.random.default_rng((i, np.random.randint(1 << 30))).choice(len(self.ds), p=self.p)
        return self.ds[k][i % len(self.ds[k])]


def split_items(items, frac_val=0.15, seed=0, key="seq"):
    """Split by source (sequence / file / id), never by frame, so frames of one file stay together."""
    groups = sorted({it.get(key, it.get("id")) for it in items})
    rng = np.random.default_rng(seed)
    if len(groups) < 2:                       # a single file: fall back to splitting its frames
        idx = rng.permutation(len(items))
        nval = max(1, int(round(frac_val * len(items)))) if len(items) > 1 else 0
        return [items[i] for i in idx[nval:]], [items[i] for i in idx[:nval]]
    rng.shuffle(groups)
    nval = min(len(groups) - 1, max(1, int(round(frac_val * len(groups)))))
    val = set(groups[:nval])
    return ([it for it in items if it.get(key, it.get("id")) not in val],
            [it for it in items if it.get(key, it.get("id")) in val])


def leakage_report(train, val):
    """Files whose name, without trailing frame numbers, appears on both sides of the split
    (e.g. cell1_003.tif in train and cell1_004.tif in val): likely frames of one series."""
    import re
    stem = lambda it: re.sub(r"[\d_\-.]+$", "", os.path.splitext(it["source"])[0])  # noqa: E731
    tr, va = {stem(it) for it in train}, {stem(it) for it in val}
    both = sorted(tr & va)
    print(f"split: {len({it['seq'] for it in train})} ficheros train, {len({it['seq'] for it in val})} val; "
          f"{len(both)} series repartidas entre los dos" + (f", p. ej. {both[:3]}" if both else " (sin fuga)"))
    return both
