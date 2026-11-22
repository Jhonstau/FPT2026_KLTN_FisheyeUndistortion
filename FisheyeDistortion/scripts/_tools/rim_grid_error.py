"""
Grid error inside the rim (report revision, 2026-11-18).

The report's grid error scores each test lens from the centre up to where the TRUE curve reaches 320 pixels
(the inscribed circle of the 640 frame) or 100 degrees. Most lenses pass their own rim angle (the last ray
that lands inside the rendered image circle) before that, so part of the score covers rays the image never
shows. This script scores the same predictions twice:

    standard   theta_lim = min(where the true curve reaches 320 px or folds, 100 deg)   (as in the report)
    in rim     theta_lim = min(standard, theta_rim of the image)

and prints mean / median per model (mean +- sample sd over seeds where there are seeds).

Usage
-----
    python rim_grid_error.py [--extra name=run_dir ...]
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from curv_loss import N_PHI, N_THETA, project_grid, theta_limit  # noqa: E402

KOUT = ROOT / "models" / "kout"
LABELS = Path("D:/kltn_tmp/eval_data/D/test/labels.csv")
TRAIN = Path("D:/kltn_tmp/eval_data/D/labels_train.csv")
COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]

RUNS = {
    "Our model": ["fisheye-polar-w1-v3d", "fisheye-polar-w1-v3d-seed1", "fisheye-polar-w1-v3d-seed2"],
    "TinyViT-5M (Huber)": ["fisheye-tinyvit-5m-v3-d", "fisheye-tinyvit-5m-v3-d-seed1", "fisheye-tinyvit-5m-v3-d-seed2"],
    "TinyCNN (Huber)": ["fisheye-tinycnn-224-v3-d", "fisheye-tinycnn-224-v3-d-seed1", "fisheye-tinycnn-224-v3-d-seed2"],
    "TinyViT-21M (reference)": ["fisheye-tinyvit-21m-v3-d"],
    "DINOv2 (reference)": ["fisheye-dinov2-s14-v3-d"],
}


def grid_px(p_pred, p_true, tl):
    i = (torch.arange(N_THETA, dtype=torch.float64) + 0.5) / N_THETA
    theta = (tl.view(-1, 1) * i.view(1, -1)).unsqueeze(-1)
    phi = (torch.arange(N_PHI, dtype=torch.float64) * (2 * math.pi / N_PHI)).view(1, 1, -1)
    xp, yp = project_grid(p_pred, theta, phi)
    xt, yt = project_grid(p_true, theta, phi)
    return torch.sqrt((xp - xt) ** 2 + (yp - yt) ** 2).mean(dim=(1, 2))


def score(pred, true, rim):
    p, t = torch.tensor(pred, dtype=torch.float64), torch.tensor(true, dtype=torch.float64)
    tl = theta_limit(t).double()
    std = grid_px(p, t, tl).numpy()
    inr = grid_px(p, t, torch.minimum(tl, torch.tensor(rim, dtype=torch.float64))).numpy()
    return std, inr, tl.numpy()


def read_run(d):
    f = KOUT / d / ("predictions_test.csv" if (KOUT / d / "predictions_test.csv").exists() else "predictions.csv")
    df = pd.read_csv(f)
    return df[[f"pred_{c}" for c in COLS]].to_numpy(), df[[f"true_{c}" for c in COLS]].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[], help="name=dir1,dir2,... extra runs")
    a = ap.parse_args()
    runs = dict(RUNS)
    for e in a.extra:
        n, ds = e.split("=")
        runs[n] = ds.split(",")
    lab = pd.read_csv(LABELS)
    pi = pd.read_csv(KOUT / "fisheye-v3-eval2" / "per_image.csv", low_memory=False)
    pi = pi[(pi.test == "v3 D test") & (pi.model == "Polar run_5 (v3 D dataset)")]
    unseen = set(pi.loc[pi.unseen_place.astype(str) == "True", "filename"])
    keep = lab["filename"].isin(unseen).to_numpy()      # the report's test numbers use the unseen-places subset
    print(f"unseen-places subset: {keep.sum()} of {len(lab)} test images")
    rim = np.radians(lab["theta_rim_deg"].to_numpy())
    true_lab = lab[COLS].to_numpy()
    rows = []
    mean_lens = pd.read_csv(TRAIN)[COLS].mean().to_numpy()
    s, r, tl = score(np.repeat(mean_lens[None], len(lab), 0), true_lab, rim)
    s, r, tl = s[keep], r[keep], tl[keep]
    rim_k = rim[keep]
    past = float((tl > rim_k + 1e-9).mean())
    rows.append(("Mean lens", [s.mean()], [np.median(s)], [r.mean()], [np.median(r)]))
    for name, dirs in runs.items():
        S, Sm, R, Rm = [], [], [], []
        for d in dirs:
            pred, true = read_run(d)
            assert np.allclose(true, true_lab, rtol=1e-4, atol=1e-3), f"{d}: rows do not match the test labels"
            s, r, _ = score(pred, true, rim)
            s, r = s[keep], r[keep]
            S.append(s.mean()); Sm.append(np.median(s)); R.append(r.mean()); Rm.append(np.median(r))
        rows.append((name, S, Sm, R, Rm))
    print(f"test lenses scored past their rim by the standard metric: {past:.1%}\n")
    fmt = lambda v: f"{np.mean(v):.2f} +- {np.std(v, ddof=1):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
    print(f"{'model':26s} {'standard mean':>16s} {'median':>8s} {'in rim mean':>16s} {'median':>8s}  per seed (std / in rim)")
    for n, S, Sm, R, Rm in rows:
        print(f"{n:26s} {fmt(S):>16s} {np.mean(Sm):8.2f} {fmt(R):>16s} {np.mean(Rm):8.2f}  "
              + " ".join(f"{x:.3f}/{y:.3f}" for x, y in zip(S, R)))


if __name__ == "__main__":
    main()
