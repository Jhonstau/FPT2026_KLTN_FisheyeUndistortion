"""
PSNR / SSIM of the undistorted image, for every arm, on the held-out test split.

Parameter MAE says how far the 8 numbers are off; this says what that costs in the picture.
For each test frame the same fisheye image is undistorted twice into the same pinhole output
camera -- once with the arm's predicted [k1..k4, fx, fy, cx, cy], once with the ground-truth
label -- and the two results are compared. Ground truth is therefore the reference image, and a
perfect prediction scores PSNR = inf / SSIM = 1.

Predictions come from models/<arm>/predictions.csv, which is row-aligned with
<dataset>/test/labels.csv (verified here: the true_* columns must match the label file), so no
model is re-run. The classical arm only covers the first 400 test rows; its means are taken over
those rows only, and the learned arms are also reported on the same 400 rows for a fair compare.

Output camera: isotropic pinhole at the frame centre with a FIXED field of view, identical for
the prediction and the reference so the two images are pixel-aligned. The default 90 deg is the
generator's own convention (distort.py: f_src = min(H, W) / 2, i.e. the source photo's short side
spans 90 deg), so the reference is, up to resampling, the flat photo the fisheye was made from.

Only pixels that are real image content in BOTH undistorted results are scored: black rim,
rays that missed the source photo, and anything pushed outside the frame are masked out (the
fraction kept is reported as `valid`). SSIM is Wang et al. 2004 (Gaussian window, sigma 1.5) on
the luma channel, averaged over the valid mask shrunk by the window radius; PSNR is over RGB.

Usage
    python scripts/tools.py image-metrics --dataset-root "D:/Code Stuffs/KLTN/dataset"
    python scripts/tools.py image-metrics --dataset-root <root> --limit 200      # quick check
    python scripts/tools.py image-metrics --dataset-root <root> --fov 120 --workers 8

Writes out/image_metrics/per_image.csv and models/image_metrics.json, prints a summary table.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
ROOT = SCRIPTS.parent
MODELS = ROOT / "models"
for _p in (SCRIPTS, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from undistort import params_to_KD  # noqa: E402

LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
ARMS = [("TinyViT-21M", "tinyvit_21m"), ("TinyViT-11M", "tinyvit_11m"),
        ("TinyViT-5M", "tinyvit_5m"), ("ResNet-18", "resnet18"),
        ("TinyCNN-224", "tinycnn_224"), ("TinyCNN-160", "tinycnn_160"),
        ("Canny+Hough", "classical_canny_hough")]
NULL_ARM = "Null (train mean)"

BLACK_LEVEL = 4        # fisheye pixels at or below this luma are rim / no-content (JPEG noise ~1-3)
EDGE_ERODE = 5         # px shaved off the content edge, where JPEG ringing and bilinear bleed live
SSIM_RADIUS = 5        # half-width of the 11x11 Gaussian SSIM window: windows touching the mask
MIN_VALID = 0.01       # below this fraction of scored pixels the prediction is counted as failed


def output_K(size, fov_deg):
    f = (size / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return np.array([[f, 0.0, size / 2.0], [0.0, f, size / 2.0], [0.0, 0.0, 1.0]])


def undistort_maps(params, Knew, size):
    K, D = params_to_KD(params)
    return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, (size, size), cv2.CV_32FC1)


def warp(img, maps, nearest=False):
    return cv2.remap(img, maps[0], maps[1],
                     interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def content_mask(fisheye):
    gray = cv2.cvtColor(fisheye, cv2.COLOR_BGR2GRAY)
    m = (gray > BLACK_LEVEL).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # drop JPEG speckle
    return cv2.erode(m, np.ones((2 * EDGE_ERODE + 1,) * 2, np.uint8))


def score(pred_img, ref_img, valid):
    """PSNR over RGB and SSIM over luma, both restricted to `valid` (uint8 0/1)."""
    n = int(valid.sum())
    if n == 0:
        return np.nan, np.nan
    d = pred_img.astype(np.float64) - ref_img.astype(np.float64)
    mse = float((d[valid.astype(bool)] ** 2).mean())
    psnr = 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-10))
    g_p = cv2.cvtColor(pred_img, cv2.COLOR_BGR2GRAY)
    g_r = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    _, smap = structural_similarity(g_p, g_r, data_range=255, full=True, gaussian_weights=True,
                                    sigma=1.5, use_sample_covariance=False)
    inner = cv2.erode(valid, np.ones((2 * SSIM_RADIUS + 1,) * 2, np.uint8)).astype(bool)
    ssim = float(smap[inner].mean()) if inner.any() else np.nan
    return psnr, ssim


def job(task):
    """One test frame, every arm. Returns a list of per-arm records."""
    row, path, true_p, arm_params, size, fov = task
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return [{"row": row, "arm": a, "psnr": np.nan, "ssim": np.nan, "valid": 0.0,
                 "error": "unreadable"} for a in arm_params]
    Knew = output_K(size, fov)
    cmask = content_mask(img)
    ref_maps = undistort_maps(true_p, Knew, size)
    ref = warp(img, ref_maps)
    ref_valid = warp(cmask, ref_maps, nearest=True)
    out = []
    for arm, p in arm_params.items():
        rec = {"row": row, "arm": arm}
        try:
            maps = undistort_maps(p, Knew, size)
            pred = warp(img, maps)
            valid = ref_valid & warp(cmask, maps, nearest=True)
            frac = float(valid.mean())
            if frac < MIN_VALID or not np.isfinite(maps[0]).any():
                rec.update(psnr=np.nan, ssim=np.nan, valid=frac, error="no overlap")
            else:
                ps, ss = score(pred, ref, valid)
                rec.update(psnr=ps, ssim=ss, valid=frac, error="")
        except cv2.error as e:  # degenerate predicted camera
            rec.update(psnr=np.nan, ssim=np.nan, valid=0.0, error=f"cv2: {str(e)[:60]}")
        out.append(rec)
    return out


def load_arms(labels):
    """{arm label: (n_rows, 8) array}, after checking every file is row-aligned with labels."""
    truth = labels[LABEL_COLS].to_numpy(np.float64)
    arms = {}
    for label, d in ARMS:
        f = MODELS / d / "predictions.csv"
        if not f.exists():
            print(f"[skip] {label}: no {f.relative_to(ROOT)}")
            continue
        df = pd.read_csv(f)
        t = df[[f"true_{c}" for c in LABEL_COLS]].to_numpy(np.float64)
        if not np.allclose(t, truth[:len(df)], rtol=0, atol=1e-3):  # float32 px round-off is ~3e-5
            raise SystemExit(f"{f} is not row-aligned with the test labels -- refusing to score it")
        arms[label] = df[[f"pred_{c}" for c in LABEL_COLS]].to_numpy(np.float64)
    stats = json.loads((ROOT / "config" / "norm_stats.json").read_text())
    arms[NULL_ARM] = np.tile([stats[c]["mean"] for c in LABEL_COLS], (len(labels), 1))
    return arms


def summarize(df, rows=None):
    d = df if rows is None else df[df["row"].isin(rows)]
    g = d.groupby("arm", sort=False)
    s = pd.DataFrame({
        "n": g["row"].count(),
        "failed": g["psnr"].apply(lambda x: int(x.isna().sum())),
        "psnr_mean": g["psnr"].mean(), "psnr_median": g["psnr"].median(),
        "ssim_mean": g["ssim"].mean(), "ssim_median": g["ssim"].median(),
        "valid_mean": g["valid"].mean(),
    })
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-root", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--fov", type=float, default=90.0, help="full FOV of the output pinhole (deg)")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N rows")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "image_metrics")
    a = ap.parse_args()

    labels = pd.read_csv(a.dataset_root / a.split / "labels.csv")
    arms = load_arms(labels)
    n = len(labels) if a.limit is None else min(a.limit, len(labels))
    img_dir = a.dataset_root / a.split / "images"
    tasks = []
    for i in range(n):
        p = {arm: v[i] for arm, v in arms.items() if i < len(v)}
        tasks.append((i, str(img_dir / labels.at[i, "filename"]),
                      labels.loc[i, LABEL_COLS].to_numpy(np.float64), p, a.size, a.fov))

    print(f"{n} frames x {len(arms)} arms, output {a.size}px @ {a.fov:g} deg FOV, "
          f"{a.workers} workers")
    t0, recs = time.time(), []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(job, tasks, chunksize=8), 1):
            recs.extend(r)
            if k % 250 == 0 or k == n:
                print(f"  {k}/{n}  ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(recs)
    df["source"] = labels["source"].to_numpy()[df["row"]]
    df["filename"] = labels["filename"].to_numpy()[df["row"]]
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "per_image.csv", index=False)

    overall = summarize(df)
    classical_rows = df.loc[df["arm"] == "Canny+Hough", "row"].unique()
    shared = summarize(df, classical_rows) if len(classical_rows) else None
    by_source = {src: summarize(df[df["source"] == src]).round(4).to_dict("index")
                 for src in df["source"].unique()}

    pd.set_option("display.width", 160)
    print(f"\nAll scored rows (classical: first {len(classical_rows)} only)")
    print(overall.round(4).to_string())
    if shared is not None:
        print(f"\nSame {len(classical_rows)} rows for every arm")
        print(shared.round(4).to_string())
    print("\nMean PSNR / SSIM by source")
    print(df.groupby(["arm", "source"], sort=False)[["psnr", "ssim"]].mean()
          .unstack("source").round(3).to_string())

    summary = {
        "split": a.split, "n_frames": n, "output_size": a.size, "fov_deg": a.fov,
        "reference": "same fisheye undistorted with the ground-truth label",
        "psnr": "RGB, over pixels valid in both images", "ssim": "luma, Gaussian sigma 1.5",
        "overall": overall.round(4).to_dict("index"),
        "same_rows_as_classical": None if shared is None else shared.round(4).to_dict("index"),
        "by_source": by_source,
    }
    (MODELS / "image_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\n-> {a.out / 'per_image.csv'}\n-> {MODELS / 'image_metrics.json'}")


if __name__ == "__main__":
    main()
