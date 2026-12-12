"""This is the lens model evaluation. It predicts every test image with each lens checkpoint and scores the
parameter MAE, PSNR and SSIM, each the mean over the test images, for every seed (1, 2, 3) and as the mean of the seeds.

To use it, download the dataset (see README) and the checkpoints, then run:
    python src/undistortion/evaluate.py --data <dataset>/test                          # six lens models x 3 seeds
    python src/undistortion/evaluate.py --data <dataset>/test --models OurModel --seeds 1 --limit 500
You will expect the input of <dataset>/test (images/ and labels.csv) and models/<name>/<name>_seed<seed>.pt, and the
output of outputs/evaluation/<name>_seed<seed>_test.csv (one row per image), outputs/evaluation/summary.csv (one row
per model and seed) and outputs/evaluation/summary_mean.csv (mean of the seeds per model).
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from undistortion.image_metrics import psnr_ssim  # noqa: E402
from undistortion.lens_estimator import ALL_MODELS, LABEL_COLS, LABELS, ROOT, SEEDS, LensEstimator  # noqa: E402

OUT = ROOT / "outputs" / "evaluation"


def _psnr_job(task):
    path, true_p, pred_p = task
    return psnr_ssim(cv2.imread(path, cv2.IMREAD_COLOR), true_p, pred_p)


def evaluate(name, seed, files, T, device, workers, batch=64):
    est = LensEstimator(name, device=device, seed=seed)
    P = []
    for i in range(0, len(files), batch):
        P.append(est.predict_params([cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files[i:i + batch]]))
        print(f"\r{name} seed {seed}: predicted {min(i + batch, len(files))}/{len(files)}", end="", flush=True)
    P = np.concatenate(P)
    with ProcessPoolExecutor(workers) as ex:
        ps = list(ex.map(_psnr_job, [(str(f), T[i], P[i]) for i, f in enumerate(files)], chunksize=16))
    psnr, ssim = np.array([p[0] for p in ps]), np.array([p[1] for p in ps])
    per = pd.DataFrame({"filename": [f.name for f in files], "psnr": psnr, "ssim": ssim,
                        **{f"pred_{c}": P[:, j] for j, c in enumerate(LABEL_COLS)}})
    per.to_csv(OUT / f"{name}_seed{seed}_test.csv", index=False)
    n_params = sum(p.numel() for p in est.model.parameters())
    row = {"model": LABELS[name], "seed": seed, "params_M": n_params / 1e6, "images": len(files),
           "psnr_mean": np.nanmean(psnr), "ssim_mean": np.nanmean(ssim)}
    row.update({f"mae_{c}": np.abs(P[:, j] - T[:, j]).mean() for j, c in enumerate(LABEL_COLS[:5])})
    print(f"\r{LABELS[name]} seed {seed}: PSNR {row['psnr_mean']:.2f} dB, "
          f"SSIM {row['ssim_mean']:.3f}            ")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="test split folder (images/ + labels.csv)")
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=list(SEEDS))
    ap.add_argument("--limit", type=int, default=0, help="first N images only (0 = all)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count()))
    a = ap.parse_args()
    lab = pd.read_csv(a.data / "labels.csv")
    if a.limit:
        lab = lab.head(a.limit)
    files = [a.data / "images" / f for f in lab["filename"]]
    T = lab[LABEL_COLS].to_numpy(np.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [evaluate(m, s, files, T, a.device, a.workers) for m in a.models for s in a.seeds]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    mean = df.drop(columns="seed").groupby("model", sort=False).mean().reset_index()
    mean.to_csv(OUT / "summary_mean.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print("\nmean of the seeds:")
    print(mean.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
