"""Generates the Kaggle notebooks in notebooks/. Run: python make_notebooks.py"""
import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notebooks")
os.makedirs(OUT, exist_ok=True)


def nb(cells):
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n"),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})} for t, s in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


SETUP = r'''
import sys, os, glob, json
# 1) Código: dataset de Kaggle "fillgaps-code" (sube fillgaps_code.zip). Se busca solo.
CODE = next((os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/fillgaps/__init__.py", recursive=True)), None)
if CODE is None and os.path.exists("fillgaps/__init__.py"):
    CODE = os.getcwd()
assert CODE, "Añade como input el dataset con el código (fillgaps_code.zip)"
sys.path.insert(0, CODE)
print("código en", CODE)

def find_dir(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True) + glob.glob(f"/kaggle/working/**/{pattern}", recursive=True)
    return os.path.dirname(hits[0]) if hits else None

# 2) Datos: salida del notebook 00 añadida como input (o en /kaggle/working si es la misma sesión)
DATA127 = find_dir("stem_manifest.json") or find_dir("*_manifest.json")
CLEAN = None   # <- si la detección falla, pon aquí la ruta de las imágenes limpias de Zenodo
if CLEAN is None:
    CLEAN = next((os.path.dirname(p) for p in glob.glob("/kaggle/input/**/zenodo/", recursive=True) + glob.glob("/kaggle/working/data/zenodo/")), None)
if CLEAN is None:  # sin carpeta "zenodo": el input con más imágenes que no sea el código ni la 1.27
    import collections
    cnt = collections.Counter()
    for ext in ("tif", "tiff", "png", "npy", "jpg", "zip"):
        for p in glob.glob(f"/kaggle/input/**/*.{ext}", recursive=True):
            if CODE in p or (DATA127 and DATA127 in p) or "/runs/" in p:
                continue
            rel = p.split("/kaggle/input/")[1].split("/")
            root = "/kaggle/input/" + "/".join(rel[:3] if rel[0] == "datasets" else rel[:1])
            cnt[root] += 1
    CLEAN = cnt.most_common(1)[0][0] if cnt else None
print("entradas:"); os.system("ls -d /kaggle/input/*/*/* /kaggle/input/*/ 2>/dev/null | head -20")
print("1.27 :", DATA127)
print("1.2  :", CLEAN)
import torch
print("GPUs:", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
'''

# ----------------------------------------------------------------------------- 00 data
nb00 = nb([
    ("markdown", r'''
# 00 · Datos para 1.2 y 1.27

**Activa Internet** (Settings → Internet on). No hace falta GPU.

1. Descarga las imágenes **limpias** del reto 1.2 desde Zenodo (enlace con token del README).
2. Descarga las imágenes **enmascaradas** de los cinco datasets de la 1.27 desde el servidor de puntuación.
3. Lo deja todo en `/kaggle/working/data/`. Haz **Save Version → Save & Run All** y usa la salida de este notebook como input de los demás (Add Input → Notebook Output). Si lo prefieres, crea un dataset con esa salida.
'''),
    ("code", r'''
%pip install -q gradio_client tifffile
'''),
    ("code", SETUP.replace('assert CODE, "Añade como input el dataset con el código (fillgaps_code.zip)"', 'assert CODE, "Añade como input el dataset con el código"')),
    ("code", r'''
import requests, zipfile, tarfile, re
from pathlib import Path
RECORD = "24306933"
TOKEN = "PASTE_THE_ZENODO_TOKEN_FROM_THE_CHALLENGE_README"
ZDIR = Path("/kaggle/working/data/zenodo"); ZDIR.mkdir(parents=True, exist_ok=True)
s = requests.Session()
s.get(f"https://zenodo.org/records/{RECORD}", params={"token": TOKEN}, timeout=60)   # sets the access cookie
r = s.get(f"https://zenodo.org/api/records/{RECORD}", params={"token": TOKEN}, timeout=60)
print(r.status_code)
files = []
if r.ok:
    for f in r.json().get("files", []):
        files.append((f["key"], f["links"].get("self") or f["links"].get("content"), f.get("size")))
if not files:   # fallback: links in the HTML page
    html = s.get(f"https://zenodo.org/records/{RECORD}", params={"token": TOKEN}, timeout=60).text
    for name in sorted(set(re.findall(rf"/records/{RECORD}/files/([^\"?]+)", html))):
        files.append((requests.utils.unquote(name), f"https://zenodo.org/records/{RECORD}/files/{name}?download=1", None))
for name, url, size in files:
    print(f"{name:60s} {size or '?'}")
'''),
    ("code", r'''
for name, url, size in files:
    dst = ZDIR / name
    if dst.exists() and (size is None or dst.stat().st_size == size):
        continue
    with s.get(url, params={"token": TOKEN}, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in resp.iter_content(1 << 20):
                f.write(chunk)
    print("ok", name)
for p in list(ZDIR.glob("*.zip")):
    with zipfile.ZipFile(p) as z: z.extractall(ZDIR / p.stem)
    p.unlink()
for p in list(ZDIR.glob("*.tar*")) + list(ZDIR.glob("*.tgz")):
    with tarfile.open(p) as t: t.extractall(ZDIR / p.name.split(".")[0])
    p.unlink()
!du -sh /kaggle/working/data/zenodo; find /kaggle/working/data/zenodo -maxdepth 3 | head -50
'''),
    ("code", r'''
# Inventario: cuántas imágenes/fotogramas, tamaños y dominio que se infiere del nombre
import collections, numpy as np
from fillgaps import data as D
items = D.scan_folder(str(ZDIR))
print(len(items), "fotogramas")
print(collections.Counter(it["domain"] for it in items))
print(collections.Counter(it["img"].shape for it in items).most_common(10))
seqs = collections.Counter(it["seq"] for it in items)
print("ficheros con varios fotogramas (series temporales):", sum(v > 1 for v in seqs.values()))
# Si el dominio sale "other" para todo, edita D.domain_from_name o renombra carpetas (stem/, sicm/, afm/...).
'''),
    ("code", r'''
import shutil
from fillgaps import scoring_client as ch
os.makedirs("/kaggle/working/data/t127", exist_ok=True)
info = ch.show_datasets()
for ds in ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]:
    ch.get_data(ds, data_dir="/kaggle/working/data/t127")
!ls -la /kaggle/working/data/t127
'''),
    ("code", r'''
items127 = D.load_127("/kaggle/working/data/t127")
import pandas as pd
df = pd.DataFrame([{"dataset": it["dataset"], "kind": it["kind"], "missing": it["mask"].mean()} for it in items127])
df.groupby(["dataset", "kind"]).agg(n=("missing", "size"), missing=("missing", "mean")).unstack(0)
'''),
])

# ----------------------------------------------------------------------------- 01 base
nb01 = nb([
    ("markdown", r'''
# 01 · Modelo base: U-Net con media y σ (ensemble)

**GPU T4 x2**, Internet no hace falta. Inputs: el código (`fillgaps_code.zip`) y la salida del notebook 00.

Cada miembro del ensemble es una U-Net que devuelve media y σ por píxel, entrenada con **CRPS gaussiano** (la métrica de la 1.27) + β-NLL + gradiente + término de Fourier en STEM.
Datos: imágenes limpias de la 1.2 con máscaras sintéticas (los 12 tipos del starter kit y los 6 de la 1.27) **y** autosupervisión sobre las imágenes de la 1.27 (se tapan píxeles medidos con máscaras reales del mismo tipo).

Se entrenan dos miembros a la vez, uno por GPU, en fp16. Guarda `last.pt` cada 500 pasos: si la sesión se corta, vuelve a ejecutar y reanuda.
**Recomendado:** Save Version → *Save & Run All* (se ejecuta en segundo plano hasta 12 h).
'''),
    ("code", SETUP),
    ("code", r'''
RUNS = "/kaggle/working/runs"
SEEDS = [0, 1, 2, 3]           # 4 miembros: 2 tandas de 2 GPUs
CFG = {
    "mode": "base",
    "clean_dirs": [CLEAN] if CLEAN else [],
    "data127_dir": DATA127,
    "p_selfsup": 0.4,          # fracción de lotes de autosupervisión 1.27
    "crop": 128, "batch": 16, "workers": 2,
    "steps": 30000, "lr": 3e-4, "warmup": 500,
    "base": 48, "mults": [1, 2, 4, 4],
    "w_crps": 1.0, "w_nll": 0.1, "w_grad": 0.1, "w_fft": 0.05,
    "amp": True, "ckpt_every": 500, "log_every": 200,
    "max_minutes": 320,        # por tanda; 2 tandas caben en una sesión de 12 h
}
os.makedirs(RUNS, exist_ok=True)
json.dump(CFG, open(f"{RUNS}/base_cfg.json", "w"), indent=1)

# Reanudar desde una versión anterior de este notebook añadida como input:
for prev in glob.glob("/kaggle/input/**/runs/base_s*/last.pt", recursive=True):
    dst = os.path.join(RUNS, os.path.basename(os.path.dirname(prev)))
    if not os.path.exists(os.path.join(dst, "last.pt")):
        os.makedirs(dst, exist_ok=True)
        os.system(f"cp '{prev}' '{dst}/'")
        print("reanudo", dst)
'''),
    ("code", r'''
import subprocess, time
ngpu = max(1, torch.cuda.device_count())
for i in range(0, len(SEEDS), ngpu):
    procs = []
    for g, seed in enumerate(SEEDS[i:i + ngpu]):
        out = f"{RUNS}/base_s{seed}"
        if os.path.exists(f"{out}/final.pt"):
            print("ya terminado", out); continue
        log = open(f"{RUNS}/base_s{seed}.log", "a")
        procs.append(subprocess.Popen([sys.executable, "-m", "fillgaps.train", "--config", f"{RUNS}/base_cfg.json",
                                       "--out", out, "--seed", str(seed), "--gpu", str(g)],
                                      cwd=CODE, stdout=log, stderr=subprocess.STDOUT))
    shown = False
    while any(p.poll() is None for p in procs):
        time.sleep(120)
        for seed in SEEDS[i:i + ngpu]:
            if not shown:   # once: which data each member actually loaded
                os.system(f"grep -E 'clean:|self-sup|resumed|AVISO' {RUNS}/base_s{seed}.log | sed 's/^/[s{seed}] /'")
            os.system(f"tail -n 1 {RUNS}/base_s{seed}.log | sed 's/^/[s{seed}] /'")
        shown = True
    print("tanda terminada", [p.returncode for p in procs])
    for seed in SEEDS[i:i + ngpu]:
        os.system(f"tail -n 5 {RUNS}/base_s{seed}.log")
'''),
    ("code", r'''
# Curvas de entrenamiento
import pandas as pd, matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for seed in SEEDS:
    p = f"{RUNS}/base_s{seed}/log.jsonl"
    if os.path.exists(p):
        df = pd.read_json(p, lines=True)
        ax[0].plot(df.step, df.crps, label=f"s{seed}"); ax[1].plot(df.step, df.nll, label=f"s{seed}")
ax[0].set_title("CRPS (normalizado)"); ax[1].set_title("β-NLL"); ax[0].legend(); plt.show()
!ls -la {RUNS}/*/
'''),
])

# ----------------------------------------------------------------------------- 02 bridge
nb02 = nb([
    ("markdown", r'''
# 02 · Puente de Schrödinger (I2SB) condicionado al modelo base

**GPU T4 x2.** Inputs: código, datos (00) y la salida del notebook 01 (checkpoints base).

Diferencia clave respecto al proyecto de RM: el puente **no arranca desde ŷ** sino desde **μ + σ·ε** del modelo base, y re-impone los píxeles medidos en cada paso. Así las muestras tienen la dispersión que hace falta para que su σ sea útil.
Se usa para (a) muestras realistas en SPM (la 1.2 lo pide) y (b) una segunda estimación de incertidumbre que se compara con la del ensemble en el notebook 03.
'''),
    ("code", SETUP),
    ("code", r'''
RUNS = "/kaggle/working/runs"; os.makedirs(RUNS, exist_ok=True)
from fillgaps.train import find_ckpts
BASES = find_ckpts("base")
assert BASES, "No hay checkpoints base: espera a que termine el 01 y añade su salida (Notebook Output) como input"
CFG = {
    "mode": "bridge", "base_ckpts": BASES[:2],
    "clean_dirs": [CLEAN] if CLEAN else [], "data127_dir": DATA127, "p_selfsup": 0.4,
    "crop": 128, "batch": 16, "workers": 2, "steps": 40000, "lr": 2e-4, "warmup": 500,
    "base": 48, "mults": [1, 2, 4, 4], "w_fft": 0.05,
    "sb": 0.3, "start_scale": 1.0,
    "amp": True, "ckpt_every": 500, "log_every": 200, "max_minutes": 600,
}
json.dump(CFG, open(f"{RUNS}/bridge_cfg.json", "w"), indent=1)
for prev in glob.glob("/kaggle/input/**/runs/bridge_s*/last.pt", recursive=True):
    dst = os.path.join(RUNS, os.path.basename(os.path.dirname(prev)))
    if not os.path.exists(os.path.join(dst, "last.pt")):
        os.makedirs(dst, exist_ok=True); os.system(f"cp '{prev}' '{dst}/'"); print("reanudo", dst)
'''),
    ("code", r'''
import subprocess, time
SEEDS = [0, 1][:max(1, torch.cuda.device_count())]
procs = []
for g, seed in enumerate(SEEDS):
    out = f"{RUNS}/bridge_s{seed}"
    log = open(f"{RUNS}/bridge_s{seed}.log", "a")
    procs.append(subprocess.Popen([sys.executable, "-m", "fillgaps.train", "--config", f"{RUNS}/bridge_cfg.json",
                                   "--out", out, "--seed", str(seed), "--gpu", str(g)], cwd=CODE, stdout=log, stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(120)
    for seed in SEEDS: os.system(f"tail -n 1 {RUNS}/bridge_s{seed}.log")
print([p.returncode for p in procs])
for seed in SEEDS:
    os.system(f"tail -n 20 {RUNS}/bridge_s{seed}.log")
assert all(p.returncode == 0 for p in procs), "algún entrenamiento ha fallado: mira el log de arriba"
'''),
])

# ----------------------------------------------------------------------------- 03 predict 1.27
nb03 = nb([
    ("markdown", r'''
# 03 · Reto 1.27: predicción, calibración y envío al servidor

**GPU T4** e **Internet on** (para puntuar). Inputs: código, datos (00), checkpoints base (01) y, si existe, el puente (02).

1. **Calibración autosupervisada:** en las imágenes de la 1.27 que el modelo no vio al entrenar, se tapan píxeles medidos con máscaras del mismo tipo y se ajusta la σ. **v2.2:** `σ' = √((s·σ)² + (c + k·d)²)` por dataset (respaldo global), con d = distancia al píxel medido más cercano, minimizando el CRPS (`fillgaps/distcal.py`, segundos en CPU). La v1, `σ' = √((s·σ)² + c²)` por dataset y tipo, se sigue ajustando para comparar.
2. Se comparan **un modelo, ensemble, ensemble calibrado y puente** con las métricas de la 1.27 en local, y se dibujan diagramas de fiabilidad.
3. Se envía la mejor variante al servidor para los cinco datasets y se guardan métricas y mapas de error (sirven para la sección "dónde falla").
'''),
    ("code", "%pip install -q gradio_client"),
    ("code", SETUP),
    ("code", r'''
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from fillgaps import data as D, predict as P, train as T, metrics as Me
from fillgaps import scoring_client as ch
dev = "cuda" if torch.cuda.is_available() else "cpu"
BASES, BRIDGES = T.find_ckpts("base"), T.find_ckpts("bridge")
bases = [T.load_model(p, dev)[0] for p in BASES]
bridge = T.load_model(BRIDGES[0], dev) if BRIDGES else None
print(len(bases), "miembros base;", "puente:", bool(bridge))

items = D.load_127(DATA127)
train_items, calib_items = D.split_items(items, 0.15, seed=1234, key="id")   # mismo reparto que en el entrenamiento
tasks = P.selfsup_holdout(calib_items, n_draws=4)
print(len(calib_items), "imágenes de calibración,", len(tasks), "tareas")
'''),
    ("code", r'''
variants = {
    "1 modelo": lambda x, m, d: P.predict_base(bases[:1], x, m, d, tta=False, device=dev),
    "ensemble+TTA": lambda x, m, d: P.predict_base(bases, x, m, d, tta=True, device=dev),
}
if bridge:
    bnet, bcfg = bridge
    variants["puente (16 muestras)"] = lambda x, m, d: P.predict_bridge(bnet, bases, x, m, d, n_samples=16, steps=10,
                                                                         sb=bcfg["sb"], device=dev)[:2]
CAL_MODE, CAL_LEVEL = "dist", "dataset"   # v2.2. Para volver a la v1: CAL_MODE = "v1"
results, cals, cals_v1, tables = {}, {}, {}, {}
for name, fn in variants.items():
    res = P.run_tasks(fn, tasks)
    results[name] = res
    cals_v1[name] = P.fit_calibrator(res, mode="v1")
    cals[name] = P.fit_calibrator(res, mode=CAL_MODE, level=CAL_LEVEL)
    for tag, c in [("sin calibrar", None), ("v1 (s, c)", cals_v1[name]), ("v2.2 (s, c, k·d)", cals[name])]:
        tables[f"{name} · {tag}"] = Me.aggregate(P.score_results(res, c)).loc["OVERALL"]
# Ojo: esta tabla se puntúa sobre los mismos píxeles en los que se ajusta (optimista). La comparación honesta es la siguiente celda.
cmp = pd.DataFrame(tables).T[["nrmse", "psnr", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr"]]
cmp.round(4)
'''),
    ("markdown", r'''
## v2.2 · Antes y después de la recalibración por distancia (validación cruzada por imágenes)

Se ajusta en 4/5 de las 18 imágenes y se puntúa en la quinta parte restante, rotando. Compara la v1 (`s, c` por dataset y tipo) con la v2.2 (`s, c, k·d`) global y por dataset. **Envía la v2.2 solo si mejora el CRPS y el `calib_error` de OVERALL.** Si gana "global", pon `CAL_LEVEL = "global"` y rehaz solo el ajuste, sin volver a predecir: `cals[n] = P.fit_calibrator(results[n], mode="dist", level="global")`.
'''),
    ("code", r'''
from fillgaps import distcal as DC
import time
COMPARE = ["ensemble+TTA"]          # añade "puente (16 muestras)" si lo vas a enviar (~3 min por variante, casi todo es la v1)
antes_despues = {}
for name in COMPARE:
    t0 = time.time()
    ov, bk = DC.compare(results[name])
    antes_despues[name] = (ov, bk)
    print(f"== {name}  ({time.time() - t0:.0f} s)")
    display(ov.round(4))
    for met in ("crps", "coverage_90", "calib_error", "unc_err_corr"):
        print(met, "por tipo de máscara"); display(bk.xs(met, axis=1, level=1).round(3))
    tag = name.split()[0].replace("+", "_")
    ov.to_csv(f"/kaggle/working/antes_despues_{tag}.csv"); bk.to_csv(f"/kaggle/working/antes_despues_por_tipo_{tag}.csv")
    print("r(σ, |error|) por dataset, v1  :", {k: round(v, 3) for k, v in DC.sigma_error_corr(results[name], cals_v1[name]).items()})
    print("r(σ, |error|) por dataset, v2.2:", {k: round(v, 3) for k, v in DC.sigma_error_corr(results[name], cals[name]).items()})
display(cals["ensemble+TTA"].summary().round(4))   # s, c, k por dataset ('*' = global)
'''),
    ("markdown", r'''
## v2 · Calibración por regiones, garantía conformal, mezcla ensemble + puente y mapa de confianza

Todo en CPU sobre las tareas de arriba, sin reentrenar (`fillgaps/conformal.py`).

- **Validación cruzada por imágenes (5 pliegues):** se ajusta en 4/5 de las imágenes y se puntúa en el resto. Es la comparación honesta; la tabla de arriba se puntúa sobre los mismos píxeles en los que ajusta.
- **Por regiones:** una escala de σ por tipo de máscara × cuantil de σ × distancia al píxel medido más cercano.
- **CRC (conformal risk control):** factor por tipo de máscara que garantiza que, en una imagen nueva, la fracción esperada de píxeles fuera del intervalo del 90 % es ≤ 10 %. Suele sobrecubrir un poco (sube `calib_error`): es el argumento de garantía, no necesariamente lo que más puntúa.
- **Mezcla:** w·ensemble + (1−w)·puente, con w ajustado por CRPS.
- **Mapa de confianza:** umbral τ de σ tal que, entre los píxeles con σ ≤ τ, la fracción esperada con error > 5 % del rango es ≤ 5 % (garantía CRC sobre imágenes).
'''),
    ("code", r'''
from fillgaps import conformal as C
RUN_REGIONES = False   # v2.2: apagado. El RegionCalibrator bloqueó esta celda más de 30 min; la v2.2 lo sustituye
cf = {}
for name, res in list(results.items()):
    C.add_features(res)
    if not RUN_REGIONES:
        continue
    cf[f"{name} · global (v1)"] = Me.aggregate(C.crossfit(res, region=False)).loc["OVERALL"]
    cf[f"{name} · regiones"] = Me.aggregate(C.crossfit(res, region=True)).loc["OVERALL"]
    cf[f"{name} · regiones + CRC"] = Me.aggregate(C.crossfit(res, region=True, crc=True)).loc["OVERALL"]
if "puente (16 muestras)" in results:
    W_MIX = C.fit_mix_weight(results["ensemble+TTA"], results["puente (16 muestras)"])
    results["mezcla"] = C.mix_results(results["ensemble+TTA"], results["puente (16 muestras)"], W_MIX)
    print("peso del ensemble en la mezcla:", W_MIX)
    # para poder enviarla: misma interfaz (x, m, d) -> (mu, sd) que las demás variantes
    variants["mezcla"] = lambda x, m, d: P.predict_mixture(bases, bnet, x, m, d, W_MIX, n_samples=16, steps=10,
                                                           sb=bcfg["sb"], device=dev)
    cals["mezcla"] = P.fit_calibrator(results["mezcla"], mode=CAL_MODE, level=CAL_LEVEL)
    cals_v1["mezcla"] = P.fit_calibrator(results["mezcla"], mode="v1")
    cf["mezcla · v2.2 (crossfit)"] = Me.aggregate(C.crossfit(results["mezcla"], region=False, cal_mode=CAL_MODE)).loc["OVERALL"]
    cf["ensemble+TTA · v2.2 (crossfit)"] = Me.aggregate(C.crossfit(results["ensemble+TTA"], region=False, cal_mode=CAL_MODE)).loc["OVERALL"]
if cf:
    cfx = pd.DataFrame(cf).T[["nrmse", "crps", "calib_error", "coverage_90", "unc_err_corr"]]
    cfx.to_csv("/kaggle/working/calibracion_crossfit.csv"); display(cfx.round(4))
'''),
    ("code", r'''
# Mapa de confianza (para el vídeo): píxeles "fiables" con garantía, sobre la variante elegida
NAME_TM = "ensemble+TTA"
res = results[NAME_TM]; cal_tm = cals[NAME_TM]
sd_fn = lambda r: P.calibrated_sd(cal_tm, r)
tm = C.trust_threshold(res, sd_fn, delta=0.05, alpha=0.05)
display(pd.DataFrame(tm).T)
fig, ax = plt.subplots(2, 4, figsize=(16, 8))
for j, r in enumerate(res[:: max(1, len(res) // 4)][:4]):
    sdf = np.full(r["x"].shape, np.inf); sdf[r["hidden"]] = sd_fn(r)
    trust = r["hidden"] & (sdf <= tm[r["kind"]]["tau"])
    err = np.abs(r["mu_full"] - r["x"]) * r["hidden"]
    ax[0, j].imshow(np.where(r["in_mask"], r["mu_full"], r["x"]), cmap="gray"); ax[0, j].set_title(f'{r["dataset"]} · {r["kind"]}')
    ov = np.zeros(r["x"].shape + (4,)); ov[r["hidden"] & ~trust] = (1, 0, 0, .55); ov[trust] = (0, 1, 0, .45)
    ax[0, j].imshow(ov); ax[1, j].imshow(err, cmap="magma"); ax[1, j].set_title("|error| (verde = fiable, rojo = no)")
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig("/kaggle/working/mapa_confianza.png", dpi=120); plt.show()
'''),
    ("code", r'''
fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
for ax, (name, res) in zip(np.atleast_1d(axes), results.items()):
    mu = np.concatenate([r["mu"] for r in res]); sd = np.concatenate([r["sd"] for r in res]); y = np.concatenate([r["y"] for r in res])
    ds_ = np.concatenate([[r["dataset"]] * len(r["mu"]) for r in res]); kd = np.concatenate([[r["kind"]] * len(r["mu"]) for r in res])
    sdc = np.concatenate([P.calibrated_sd(cals[name], r) for r in res])
    sd1 = np.concatenate([P.calibrated_sd(cals_v1[name], r) for r in res])
    Me.plot_reliability({"sin calibrar": (mu, sd, y), "v1": (mu, sd1, y), "v2.2 (distancia)": (mu, sdc, y)}, ax, name)
plt.tight_layout(); plt.savefig("/kaggle/working/fiabilidad_127.png", dpi=120); plt.show()
'''),
    ("code", r'''
BEST = "ensemble+TTA"      # cámbialo según la tabla de validación cruzada (v2): "ensemble+TTA", "puente (16 muestras)" o "mezcla"
USE_REGION, USE_CRC = False, False  # v2.2: la distancia ya va en `cal`. RegionCalibrator apagado (lento); CRC solo si se prefiere la garantía
fn, cal = variants[BEST], cals[BEST]
cal.save("/kaggle/working/calibrador.json")
region = C.RegionCalibrator().fit(C.add_features(results[BEST]), cal) if USE_REGION else None
_sdf = (lambda r: region(P.calibrated_sd(cal, r), r["kind"], r["dist"])) if USE_REGION else (lambda r: P.calibrated_sd(cal, r))
crc = C.crc_scale(results[BEST], _sdf) if USE_CRC else None
os.makedirs("/kaggle/working/preds127", exist_ok=True); os.makedirs("/kaggle/working/error_maps", exist_ok=True)
all_scores = {}
for ds in sorted({it["dataset"] for it in items}):
    its = [it for it in items if it["dataset"] == ds]
    preds = P.predict_127(fn, its, cal, region=region, crc=crc)
    np.savez_compressed(f"/kaggle/working/preds127/{ds}.npz", **{f"{k}__{f}": v[f] for k, v in preds.items() for f in ("mean", "std")})
    os.makedirs("data", exist_ok=True)
    for f in (f"{ds}.npz", f"{ds}_manifest.json"):            # scoring_client lee de ./data
        if not os.path.exists(f"data/{f}"): os.system(f"cp '{DATA127}/{f}' data/")
    res = ch.check(preds, ds, show_maps=True, maps_per_group=1)
    ch.save_error_maps(res, f"/kaggle/working/error_maps/{ds}")
    all_scores[ds] = res
json.dump({k: {"overall": v["overall"], "by_group": v["by_group"]} for k, v in all_scores.items()},
          open("/kaggle/working/scores_127.json", "w"), indent=1)
'''),
    ("code", r'''
# Dónde falla: métricas del servidor por tipo de máscara y dataset
rows = [{"dataset": ds, "kind": g, **v} for ds, r in all_scores.items() for g, v in r["by_group"].items()]
fail = pd.DataFrame(rows).set_index(["dataset", "kind"])[["nrmse", "ssim", "crps", "calib_error", "coverage_90", "unc_err_corr"]]
fail.round(3)
'''),
])

# ----------------------------------------------------------------------------- 04 1.2
nb04 = nb([
    ("markdown", r'''
# 04 · Reto 1.2: evaluación oficial, patrones de salto y predicción de líneas

**GPU T4.** Inputs: código, datos (00), checkpoints (01) y opcionalmente el puente (02).

1. Test fijo con `scar.py` sobre las imágenes de validación de Zenodo (las que no se usaron al entrenar), puntuado con el `evaluate.py` oficial, incertidumbre incluida.
2. **Calidad frente al patrón y la cantidad de líneas saltadas** (filas aleatorias, regulares, pixel runs, Fibonacci...).
3. **Predicción de qué líneas saltar en el siguiente fotograma** con la incertidumbre del modelo sobre el fotograma anterior, frente a saltar al azar o de forma regular, con un oráculo como techo.
4. Muestras del puente para SPM: realismo (espectro, distribución, gradientes) frente a la media.
'''),
    ("code", SETUP),
    ("code", r'''
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from fillgaps import data as D, predict as P, train as T, metrics as Me, scan_planner as S
from fillgaps import scar, evaluate as EV
from fillgaps.calibrate import Calibrator
dev = "cuda" if torch.cuda.is_available() else "cpu"
BASES = T.find_ckpts("base")
bases = [T.load_model(p, dev)[0] for p in BASES]
f_ens = lambda x, m, d: P.predict_base(bases, x, m, d, tta=True, device=dev)
items = D.scan_folder(CLEAN)
train_items, val = D.split_items(items, 0.15, seed=1234)   # mismo reparto que el 01 (por fichero, semilla 1234)
D.leakage_report(train_items, val)   # si salen series repartidas, hay fotogramas de una serie a los dos lados
cal_items, test_items = D.split_items(val, 0.5, seed=7)
print(len(cal_items), "para calibrar,", len(test_items), "para test")
'''),
    ("code", r'''
# Conjunto de test fijo: cada imagen x cada receta / tipo de daño, semilla fija
PATTERNS = {
    "random_rows_25": [("random_rows", {"fraction": 0.25})], "random_rows_50": [("random_rows", {"fraction": 0.5})],
    "regular_2x": [("regular_rows", {"interval": 2})], "keep_1_of_4": [("regular_rows", {"interval": 4, "keep_every": True})],
    "pixel_runs": [("pixel_runs", {"fraction_lines": 0.5, "length_range": (8, 14)})],
    "fibonacci": [("fibonacci", {})], "lakes": [("lakes", {})], "blobs": [("blobs", {})],
    "cut": [("cut", {"frac": 0.75, "side": "below"})], "lines_mixed": [("lines", {"orientation": "mixed", "n_lines": 30, "thickness": 2})],
}
def build(items_, seed):
    out = []
    for i, it in enumerate(items_):
        for j, (pname, specs) in enumerate(PATTERNS.items()):
            m = scar.make_mask(it["img"].shape, specs, seed=seed + 1000 * i + j)
            out.append({**it, "pattern": pname, "mask": m})
    return out
cal_set, test_set = build(cal_items, 1), build(test_items, 2)

def run(fn, set_, cal=None):
    rows, store = [], []
    for k in set_:
        med, sc = D.norm_params(k["img"]); x = D.normalize(k["img"], med, sc)
        mu, sd = fn(x, k["mask"], k["domain"])
        if cal: sd = cal(sd, k["domain"], k["pattern"])
        rec, unc = D.denormalize(mu, med, sc), sd * sc
        r = EV.compute_metrics(k["img"], rec, k["mask"], unc)
        if k["domain"] == "stem":
            r.update(Me.lattice_metrics(k["img"], rec))
        rows.append({"pattern": k["pattern"], "domain": k["domain"], **r}); store.append((x, mu, sd, k["mask"]))
    return pd.DataFrame(rows), store

_, cal_store = run(f_ens, cal_set)
pix = {}
for k, (x, mu, sd, m) in zip(cal_set, cal_store):
    a = pix.setdefault((k["domain"], k["pattern"]), ([], [], []))
    a[0].append(mu[m]); a[1].append(sd[m]); a[2].append(x[m])
cal12 = Calibrator().fit({k: tuple(np.concatenate(v) for v in vv) for k, vv in pix.items()})
cal12.save("/kaggle/working/calibrador_12.json")
res12, test_store = run(f_ens, test_set, cal12)
cols = ["missing_fraction", "MSE", "PSNR", "SSIM", "Pearson", "gradient_Pearson", "spectrum_error", "uncertainty_vs_error_Pearson", "coverage_90"]
res12["grupo"] = np.where(res12.domain == "stem", "STEM", "SPM/SICM")
summary = res12.groupby(["grupo", "pattern"])[cols].mean().sort_values(["grupo", "missing_fraction"])
summary.to_csv("/kaggle/working/resultados_12_por_dominio_y_patron.csv")
display(summary.round(4))
display(res12.groupby("domain")[cols].mean().round(4))          # por dominio detallado
if (res12.domain == "stem").any():                               # retícula STEM: picos de Bragg
    lat = res12[res12.domain == "stem"].groupby("pattern")[["bragg_recall", "bragg_amp_ratio", "bragg_pos_err"]].mean()
    lat.to_csv("/kaggle/working/reticula_stem.csv"); display(lat.round(3))
'''),
    ("code", r'''
# Calidad frente a la cantidad saltada, por patrón (curvas)
fr = np.linspace(0.1, 0.9, 9)
curves = []
_by = {}
for it in test_items:
    _by.setdefault(it["domain"], []).append(it)
curve_items = [it for v in _by.values() for it in v[:10]]     # hasta 10 por dominio
for frac in fr:
    for pname, specs in {"random_rows": [("random_rows", {"fraction": float(frac)})],
                         "regular_rows": [("regular_rows", {"interval": max(2, int(round(1 / (1 - frac)))), "keep_every": True})] if frac >= 0.5 else [("regular_rows", {"interval": max(2, int(round(1 / frac))) })],
                         "pixel_runs": [("pixel_runs", {"fraction_lines": float(min(1, frac * 2.5)), "length_range": (8, 14)})]}.items():
        for i, it in enumerate(curve_items):
            m = scar.make_mask(it["img"].shape, specs, seed=i)
            med, sc = D.norm_params(it["img"]); x = D.normalize(it["img"], med, sc)
            mu, sd = f_ens(x, m, it["domain"])
            mu_full = np.where(m, mu, x)
            sfull = EV.compute_metrics(x, mu_full, None)["SSIM"]          # SSIM de la imagen entera
            curves.append({"pattern": pname, "domain": it["domain"], "skipped": m.mean(), "ssim_full": sfull,
                           **Me.score_127(x, mu, sd, m, gt_full=x, mu_full=mu)})
cv = pd.DataFrame(curves); cv["bin"] = (cv.skipped * 10).round() / 10
cv["grupo"] = np.where(cv.domain == "stem", "STEM", "SPM/SICM")
grupos = sorted(cv.grupo.unique())
fig, ax = plt.subplots(len(grupos), 2, figsize=(11, 4 * len(grupos)), squeeze=False)
for row, gname in enumerate(grupos):
    for p, g in cv[cv.grupo == gname].groupby("pattern"):
        gg = g.groupby("bin").mean(numeric_only=True)
        ax[row, 0].plot(gg.index, gg.psnr, "o-", label=p); ax[row, 1].plot(gg.index, gg.ssim_full, "o-", label=p)
    ax[row, 0].set_title(f"{gname}: PSNR en los píxeles que faltan"); ax[row, 1].set_title(f"{gname}: SSIM de la imagen entera")
    ax[row, 1].axhline(0.9, color="k", ls="--", lw=1); ax[row, 0].legend()
for a in ax[-1]: a.set_xlabel("fracción saltada")
plt.tight_layout(); plt.savefig("/kaggle/working/calidad_vs_salto.png", dpi=120); plt.show()

# "La mejor reconstrucción con menos líneas": fracción máxima que se puede saltar manteniendo
# la SSIM media de la imagen entera >= umbral, por dominio y patrón (y el PSNR en ese punto)
def max_skip(df, thr):
    g = df.groupby("bin").agg(ssim=("ssim_full", "mean"), psnr=("psnr", "mean"))
    ok = g[g.ssim >= thr]
    return pd.Series({"max_saltado": ok.index.max() if len(ok) else 0.0,
                      "psnr_ahí": ok.psnr.iloc[-1] if len(ok) else np.nan})
for thr in (0.9, 0.8):
    ms = cv.groupby(["domain", "pattern"]).apply(max_skip, thr=thr).unstack("pattern")
    print(f"Fracción máxima saltada con SSIM >= {thr}:"); display(ms.round(2))
    ms.to_csv(f"/kaggle/working/max_saltado_ssim{thr}.csv")
'''),
    ("code", r'''
# Predicción de líneas a saltar en el siguiente fotograma
seqs = {}
for it in test_items + cal_items:
    seqs.setdefault(it["seq"], []).append(it)
real = [sorted(v, key=lambda a: a["t"]) for v in seqs.values() if len(v) >= 3]
print(len(real), "series temporales reales")
if not real:   # sin series: secuencias sintéticas con deriva y deformación lenta
    real = [[{"img": f, "domain": it["domain"]} for f in S.pseudo_sequence(it["img"], n=5, seed=i)] for i, it in enumerate(test_items[:15])]
rows = []
for sq in real[:15]:
    rows += [{**r, "domain": sq[0]["domain"]} for r in S.evaluate_sequence(f_ens, [a["img"] for a in sq[:6]], sq[0]["domain"], fracs=(0.25, 0.5, 0.75))]
sp = pd.DataFrame(rows)
tab = sp.groupby(["domain", "frac", "planner"])[["nrmse", "psnr", "ssim"]].mean().unstack("planner")
tab.to_csv("/kaggle/working/planificador_lineas.csv"); display(tab.round(4))
'''),
    ("code", r'''
fig, ax = plt.subplots(figsize=(6, 4))
for p, g in sp.groupby("planner"):
    gg = g.groupby("frac").psnr.mean(); ax.plot(gg.index, gg.values, "o-", label=p)
ax.set_xlabel("fracción de líneas saltadas"); ax.set_ylabel("PSNR en las líneas saltadas (dB)"); ax.legend()
plt.savefig("/kaggle/working/planificador.png", dpi=120); plt.show()
'''),
    ("code", r'''
# Puente: muestras para SPM (realismo) frente a la media del ensemble
BRIDGES = T.find_ckpts("bridge")
if BRIDGES:
    bnet, bcfg = T.load_model(BRIDGES[0], dev)
    rr = []
    for k in [k for k in test_set if k["pattern"] in ("lakes", "cut", "keep_1_of_4")][:90]:
        med, sc = D.norm_params(k["img"]); x = D.normalize(k["img"], med, sc)
        mu_e, sd_e = f_ens(x, k["mask"], k["domain"])
        mu_b, sd_b, smp = P.predict_bridge(bnet, bases, x, k["mask"], k["domain"], n_samples=8, steps=10, sb=bcfg["sb"], device=dev)
        mu_r, _, smp_r = P.predict_bridge(bnet, bases, x, k["mask"], k["domain"], n_samples=4, steps=10, sb=bcfg["sb"],
                                          device=dev, jumps=3)       # v2: remuestreo tipo RePaint
        for name, rec in [("ensemble (media)", mu_e), ("puente (media de 8)", mu_b), ("puente (1 muestra)", smp[0]),
                          ("puente RePaint (1 muestra)", smp_r[0])]:
            r = EV.compute_metrics(x, rec, k["mask"])
            row = {"pattern": k["pattern"], "domain": k["domain"], "variant": name,
                   **{c: r[c] for c in ["PSNR", "SSIM", "gradient_Pearson", "distribution_distance", "spectrum_error"]}}
            if k["domain"] == "stem":
                row.update(Me.lattice_metrics(x, rec))
            rr.append(row)
    br = pd.DataFrame(rr); br["grupo"] = np.where(br.domain == "stem", "STEM", "SPM/SICM")
    br.to_csv("/kaggle/working/puente_vs_ensemble.csv")
    display(br.groupby(["grupo", "variant"]).mean(numeric_only=True).round(4))
'''),
    ("markdown", r"""
## v2.2 · Demo en bucle cerrado para el vídeo

Escaneo simulado: la ronda 0 mide una rejilla regular de líneas; después de cada ronda el modelo reconstruye con lo medido y el planificador (`greedy_sigma`, la misma regla que `plan_skip_greedy`) añade las líneas con más σ, hasta saltarse `FRAC` de las líneas. El modelo solo ve las líneas medidas; la verdad solo se usa para el panel |error| y la SSIM.

Solo necesita las celdas 1 y 2 (se puede ejecutar justo después). Se elige la imagen con la SSIM **mediana** de `N_DEMO`, no la mejor, y se imprime la tabla para respaldar el titular. Salida: `/kaggle/working/demo_escaneo/demo.gif` y los fotogramas PNG.
"""),
    ("code", r"""
from fillgaps import scan_demo as SD
FRAC, N_DEMO, DOMINIOS = 0.5, 12, None     # DOMINIOS = ["afm"] para elegir solo de un dominio
cand = [it for it in test_items if DOMINIOS is None or it["domain"] in DOMINIOS]
demo, tab_demo = SD.pick_representative(f_ens, cand, frac=FRAC, n=N_DEMO)
display(tab_demo.round(3))
print(f"Saltando {FRAC:.0%} de las líneas · SSIM mediana {tab_demo.ssim_greedy.median():.3f} "
      f"(rango {tab_demo.ssim_greedy.min():.3f}–{tab_demo.ssim_greedy.max():.3f}); "
      f"rejilla regular: {tab_demo.ssim_regular.median():.3f}")
tab_demo.to_csv("/kaggle/working/demo_escaneo_tabla.csv")
SHOW_REGULAR = bool(tab_demo.ssim_greedy.median() >= tab_demo.ssim_regular.median())   # solo se enseña si no queda peor
frames = SD.render_frames(demo, show_regular=SHOW_REGULAR)
SD.save_gif(frames, "/kaggle/working/demo_escaneo/demo.gif", ms=900)
from IPython.display import Image as _Im; display(_Im("/kaggle/working/demo_escaneo/demo.gif"))
"""),
])

for name, n in [("00_datos.ipynb", nb00), ("01_base_ensemble.ipynb", nb01), ("02_puente.ipynb", nb02),
                ("03_reto127_prediccion_envio.ipynb", nb03), ("04_reto12_evaluacion_y_lineas.ipynb", nb04)]:
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(n, f, indent=1, ensure_ascii=False)
    print("wrote", name)
