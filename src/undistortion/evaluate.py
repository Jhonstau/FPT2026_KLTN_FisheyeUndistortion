"""
Evaluate the lens models (Our Model, the two baselines and the three ablation runs) on the test split of the
dataset: grid error (pixels), parameter MAE, PSNR and SSIM, each the mean over the test images.

Every image is predicted on its own (no median over frames) from the checkpoint in models/<name>/<name>.pt.
Writes outputs/evaluation/<name>_test.csv (one row per image) and outputs/evaluation/summary.csv.

    python src/undistortion/evaluate.py --data <dataset>/test                     # all six lens checkpoints
    python src/undistortion/evaluate.py --data <dataset>/test --models OurModel --limit 500

<dataset>/test holds images/ and labels.csv, as in the dataset published on Kaggle (see README).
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
import torch  # noqa: E402

from undistortion.grid_loss import grid_px  # noqa: E402
from undistortion.image_metrics import psnr_ssim  # noqa: E402
from undistortion.lens_estimator import ALL_MODELS, LABEL_COLS, LABELS, ROOT, LensEstimator  # noqa: E402

OUT = ROOT / "outputs" / "evaluation"


def _psnr_job(task):
    path, true_p, pred_p = task
    return psnr_ssim(cv2.imread(path, cv2.IMREAD_COLOR), true_p, pred_p)


def evaluate(name, files, T, device, workers, batch=64):
    est = LensEstimator(name, device=device)
    P = []
    for i in range(0, len(files), batch):
        P.append(est.predict_params([cv2.imread(str(f), cv2.IMREAD_COLOR) for f in files[i:i + batch]]))
        print(f"\r{name}: predicted {min(i + batch, len(files))}/{len(files)}", end="", flush=True)
    P = np.concatenate(P)
    gp = grid_px(torch.tensor(P), torch.tensor(T)).numpy()
    with ProcessPoolExecutor(workers) as ex:
        ps = list(ex.map(_psnr_job, [(str(f), T[i], P[i]) for i, f in enumerate(files)], chunksize=16))
    psnr, ssim = np.array([p[0] for p in ps]), np.array([p[1] for p in ps])
    per = pd.DataFrame({"filename": [f.name for f in files], "grid_px": gp, "psnr": psnr, "ssim": ssim,
                        **{f"pred_{c}": P[:, j] for j, c in enumerate(LABEL_COLS)}})
    per.to_csv(OUT / f"{name}_test.csv", index=False)
    n_params = sum(p.numel() for p in est.model.parameters())
    row = {"model": LABELS[name], "params_M": n_params / 1e6, "images": len(files), "grid_px_mean": gp.mean(),
           "psnr_mean": np.nanmean(psnr), "ssim_mean": np.nanmean(ssim)}
    row.update({f"mae_{c}": np.abs(P[:, j] - T[:, j]).mean() for j, c in enumerate(LABEL_COLS[:5])})
    print(f"\r{LABELS[name]}: grid {row['grid_px_mean']:.2f} px, PSNR {row['psnr_mean']:.2f} dB, "
          f"SSIM {row['ssim_mean']:.3f}            ")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="test split folder (images/ + labels.csv)")
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS))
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
    rows = [evaluate(m, files, T, a.device, a.workers) for m in a.models]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
