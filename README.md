# fillgaps: microscopy inpainting with calibrated uncertainty

One model for two challenges of the 2026 ML for Microscopy hackathon:

- **1.2 Fill the Gaps**: fill missing lines and regions of scanning-probe images, say how confident the fill is, and decide which lines to skip in the next scan.
- **1.27 Trust the Fill**: return a mean and a standard deviation for every missing pixel, scored on a hidden-truth server (CRPS, calibration error, 90 % coverage, σ–error correlation).

Video (challenge 1.2): https://youtu.be/SZJRj139XU8 . Write-up: https://drive.google.com/file/d/1uONIuLF3vyDNJC1fbluBQKGb-9NbElJq/view?usp=sharing
Video (challenge 1.27): https://youtu.be/jtpc2xprkYQ . Write-up: 

## Method in short

| Piece | What it does |
|---|---|
| Gaussian U-Net with FiLM | Predicts a mean μ and a std σ per pixel from the masked image and its mask; measured pixels are copied through unchanged |
| Loss | Closed-form Gaussian CRPS + 0.1 × β-NLL + gradient term |
| Data | Clean SICM images of challenge 1.2 (Zenodo record 24306933, LBNI–EPFL) with synthetic masks from `scar.py` and the six 1.27 mask types, plus self-supervision on the 1.27 images (measured pixels hidden with real masks of the same type) |
| Ensemble | 4 seeds + test-time flips that keep the scan direction; predictive variance = mean σ² + variance of μ |
| Calibration | `σ' = √((s·σ)² + c²)` per dataset × mask type, and a distance-aware variant `σ' = √((s·σ)² + (c + k·d)²)`, fitted on held-out 1.27 images. Image-level cross-validation and the server both preferred the raw ensemble σ, which is what we submit |
| Schrödinger bridge (I²SB) | Starts from μ + σ·ε and re-imposes measured pixels at every step; gives realistic samples (lower spectrum error) |
| Scan planner (1.2) | Scores each line by the σ it would have if skipped; greedy rounds add the most uncertain lines. Compared with random, regular and an oracle |

## Main results

- **1.2** (44 held-out SICM images × 10 `scar.py` recipes, official `evaluate.py`): PSNR 36.8 dB, SSIM 0.959, Pearson 0.954 on the missing pixels; σ–error r 0.63. In a closed-loop scan that skips 50 % of the lines, median whole-image SSIM is 0.990 (regular grid: 0.987).
- **1.27** (scoring server, 122 images, 5 datasets): mean CRPS 0.0307, calibration error 0.054, 90 % coverage 0.887.

## Repository layout

```
fillgaps/            library: model, losses, training, prediction, calibration, bridge, planner, metrics
  scar.py, evaluate.py      masking tool and official metrics from the challenge 1.2 starter kit
  scoring_client.py         client for the challenge 1.27 scoring server
notebooks/
  00_datos.ipynb                       download data (Zenodo + 1.27 server)
  01_base_ensemble.ipynb               train the 4-member Gaussian U-Net ensemble
  02_puente.ipynb                      train the Schrödinger bridge
  03_reto127_prediccion_envio.ipynb    1.27: calibration, variant comparison, scoring
  04_reto12_evaluacion_y_lineas.ipynb  1.2: official evaluation, skip patterns, scan planner, closed-loop demo
make_notebooks.py    regenerates the notebooks
```

Notebook comments are in Spanish.

## How to run (Kaggle)

1. Upload this folder as a private Kaggle dataset (the notebooks find `fillgaps/` among the inputs).
2. `00_datos` (CPU, Internet on). Paste the Zenodo access token from the challenge 1.2 README into `TOKEN`. Save the output as a dataset.
3. `01_base_ensemble` (GPU T4 ×2, inputs: code + 00). About 6 h; saves `last.pt` every 500 steps and resumes if re-run with its previous output as input.
4. `02_puente` (T4 ×2, inputs: code + 00 + 01). 20 000 steps, about 3 h.
5. `03_reto127_prediccion_envio` (T4, Internet on, inputs: code + 00 + 01 + 02). Scores the five 1.27 datasets on the server.
6. `04_reto12_evaluacion_y_lineas` (T4, inputs: code + 00 + 01 + 02 + the clean 1.2 images). Set `CLEAN` to the folder of the 1.2 images if it is not found automatically.

Command line: `python -m fillgaps.train --config cfg.json --out runs/base_s0 --seed 0 --gpu 0`.

## Credits

`scar.py` and `evaluate.py` come from the challenge 1.2 starter kit and `scoring_client.py` from challenge 1.27 (KalininGroup/2026_ML_for_Microscopy). SICM data: LBNI – IBI – EPFL (Zenodo record 24306933).
