"""
scoring_client.py — talk to the Challenge 1.27 scoring server.

    import scoring_client as ch

    ch.show_datasets()                                  # one clean example per dataset
    data, manifest = ch.get_data("pfm_amplitude")                # the MASKED images of one dataset
    ch.show_masked(data, manifest)                      # all of them, labelled by mask type
    scores = ch.check(predictions, "pfm_amplitude")      # metrics + error maps

check() as often as you like; the results come back only to you.

Datasets: "afm_height", "pfm_amplitude", "topography", "kpfm", "stem". You can work on one or several.

`predictions` is a dict:   { image_id: {"mean": 2D array, "std": 2D array}, ... }
for EVERY image of the dataset. Both arrays have the same shape as the image. Only the
missing pixels (mask == True) are scored, so only those values are sent.

The clean images (ground truth) never leave the server. What comes back:
  * metrics on the missing pixels, overall and per mask type (data range = max - min):
        Accuracy     nrmse         RMSE / data range                       lower is better
                     nmae          MAE / data range                        lower is better
                     psnr          dB                                      higher is better
        Structure    ssim          structural similarity                   higher is better
                     pearson       correlation with the true values        higher is better
        Uncertainty  crps          Gaussian CRPS / data range              lower is better
                     calib_error   mean |coverage - nominal| at 50/80/90/95 %   lower is better
                     coverage_90   share of pixels with |error| <= 1.645·std     closest to 0.90
                     unc_err_corr  correlation of your std with your |error|     higher is better
  * an error-map picture, one row per mask type: masked input | ground truth |
    your reconstruction | |error| | your std | |error| / std
    (|error| / std well above 2 means your uncertainty is over-confident).

Every image of the dataset is scored, every time.
"""

import base64
import io
import json
import os
import tempfile
import zipfile

import numpy as np

# Hugging Face Space of the scoring server (set by the organizers).
SCORING_SPACE = "adityaraghavan98/mic-hackathon-1.27-scoring"   # move to KalininGroup/... if the Space is transferred

METRICS = ["nrmse", "nmae", "psnr", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr"]
_SHORT = {"nrmse": "NRMSE", "nmae": "NMAE", "psnr": "PSNR", "ssim": "SSIM", "pearson": "Pearson",
          "crps": "CRPS", "calib_error": "CalErr", "coverage_90": "Cov90", "unc_err_corr": "UncErr r"}
_client = None


def _server():
    global _client
    if _client is None:
        try:
            from gradio_client import Client
        except ImportError:
            raise ImportError("pip install gradio_client  (needed to reach the scoring server)")
        _client = Client(os.environ.get("SCORING_SPACE", SCORING_SPACE), verbose=False)
    return _client


def _show_png(b64, title=None):
    raw = base64.b64decode(b64)
    try:
        from IPython.display import Image, display
        display(Image(data=raw))
    except ImportError:
        import matplotlib.pyplot as plt
        img = plt.imread(io.BytesIO(raw), format="png")
        plt.figure(figsize=(img.shape[1] / 80, img.shape[0] / 80))
        plt.imshow(img); plt.axis("off")
        if title:
            plt.title(title)
        plt.show()


# ---------------------------------------------------------------------------
# Datasets and masked data
# ---------------------------------------------------------------------------

def show_datasets():
    """Print the datasets and show one complete example image of each (not part of the challenge set)."""
    info = _server().predict(api_name="/datasets")
    if isinstance(info, str):
        info = json.loads(info)
    for name, d in info["datasets"].items():
        kinds = ", ".join(f"{k} {n}" for k, n in d["mask_kinds"].items())
        print(f'"{name}": {d["n_images"]} masked images — {d["description"]}\n'
              f'    mask types: {kinds}')
    _show_png(info["examples_png"])
    return info["datasets"]


def get_data(dataset, data_dir="data"):
    """Download the masked images of one dataset (skipped if already downloaded) and load them."""
    npz = os.path.join(data_dir, f"{dataset}.npz")
    if not os.path.exists(npz):
        os.makedirs(data_dir, exist_ok=True)
        path = _server().predict(dataset, api_name="/get_data")
        with zipfile.ZipFile(path) as z:
            z.extractall(data_dir)
        print(f"downloaded masked '{dataset}' data -> {data_dir}/")
    else:
        print(f"masked '{dataset}' data already in {data_dir}/, skipping download")
    return load_data(dataset, data_dir)


def load_data(dataset, data_dir="data"):
    """{id: {"masked": 2D (NaN = missing), "mask": 2D bool, True = missing}}, {id: manifest entry}"""
    z = np.load(os.path.join(data_dir, f"{dataset}.npz"))
    data = {}
    for key in z.files:
        sid, field = key.rsplit("__", 1)
        data.setdefault(sid, {})[field] = z[key]
    with open(os.path.join(data_dir, f"{dataset}_manifest.json")) as f:
        manifest = {e["id"]: e for e in json.load(f)}
    return data, manifest


def show_masked(data, manifest, ncols=6, per_page=36):
    """Show every masked image, labelled with its id and mask type (missing pixels in blue)."""
    import matplotlib.pyplot as plt
    ids = sorted(data, key=lambda s: (manifest[s]["mask_kind"], s))
    for start in range(0, len(ids), per_page):
        page = ids[start:start + per_page]
        nrows = int(np.ceil(len(page) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.5 * nrows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, sid in zip(axes.flat, page):
            e = manifest[sid]
            img = data[sid]["masked"]
            cmap = plt.get_cmap("gray" if "stem" in e["dataset"] else "afmhot").copy()
            cmap.set_bad("#2b8cbe")
            lo, hi = np.nanpercentile(img, [1, 99])
            ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(f"{sid}\n{e['mask_kind']} · {e['missing_fraction']:.0%} missing", fontsize=7.5)
        fig.suptitle(f"{manifest[page[0]]['dataset']}: images {start + 1}–{start + len(page)} of {len(ids)}"
                     f"  (blue = missing)", y=1.0)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def pack_predictions(predictions, data):
    """Keep only missing-pixel values -> small .npz payload. Checks shapes and values."""
    payload = {}
    missing = [sid for sid in data if sid not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} image(s) have no prediction, e.g. {missing[:3]}")
    for sid, d in data.items():
        p = predictions[sid]
        mean, std = np.asarray(p["mean"]), np.asarray(p["std"])
        if mean.shape != d["mask"].shape or std.shape != d["mask"].shape:
            raise ValueError(f"{sid}: mean/std must have shape {d['mask'].shape}")
        m = d["mask"].astype(bool)
        mu, sd = mean[m].astype(np.float32), std[m].astype(np.float32)
        if not (np.isfinite(mu).all() and np.isfinite(sd).all()):
            raise ValueError(f"{sid}: mean/std contain NaN or inf at missing pixels")
        if (sd < 0).any():
            raise ValueError(f"{sid}: std must be >= 0")
        payload[f"{sid}__mean"] = mu
        payload[f"{sid}__std"] = sd
    return payload


def check(predictions, dataset, data_dir="data", verbose=True, show_maps=True, maps_per_group=1):
    """
    Metrics + error maps for your predictions on every image of `dataset`.
    Returns {"overall", "by_group", "note"[, "maps"]}. Use it as often as you like.

    maps_per_group : error-map rows per mask type, 0–3 (0 = metrics only)
    """
    from gradio_client import handle_file
    data, _ = load_data(dataset, data_dir)
    payload = pack_predictions(predictions, data)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "predictions.npz")
        np.savez_compressed(path, **payload)
        result = _server().predict(handle_file(path), dataset, maps_per_group if show_maps else 0,
                                   api_name="/score")
    if isinstance(result, str):
        result = json.loads(result)
    if "error" in result:
        raise RuntimeError(result["error"])
    if verbose:
        print_scores(result, title=dataset)
    if show_maps:
        for m in result.get("maps") or []:
            _show_png(m["png_base64"], m["title"])
    return result


def print_scores(result, title="scores"):
    o = result["overall"]
    print(f"── {title}: {o['n']} images scored " + "─" * 40)
    if "note" in result:
        print(result["note"])
    print(f"{'mask type':<16}" + "".join(f"{_SHORT[m]:>9}" for m in METRICS) + f"{'n':>5}")
    for g, v in result["by_group"].items():
        print(f"{g:<16}" + "".join(f"{v[m]:>9.4f}" for m in METRICS) + f"{v['n']:>5}")
    print(f"{'OVERALL':<16}" + "".join(f"{o[m]:>9.4f}" for m in METRICS))
    print("lower is better: NRMSE, NMAE, CRPS, CalErr · higher: PSNR, SSIM, Pearson, UncErr r · Cov90: closest to 0.90")


def save_error_maps(result, folder="error_maps"):
    """Save the returned error-map pictures as PNG files; returns the paths."""
    os.makedirs(folder, exist_ok=True)
    paths = []
    for m in result.get("maps") or []:
        name = "".join(ch if ch.isalnum() else "_" for ch in m["title"]).strip("_") + ".png"
        path = os.path.join(folder, name)
        with open(path, "wb") as f:
            f.write(base64.b64decode(m["png_base64"]))
        paths.append(path)
    return paths
