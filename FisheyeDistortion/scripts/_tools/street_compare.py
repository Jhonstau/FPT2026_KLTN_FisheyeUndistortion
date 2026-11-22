"""
Street video: straight-line error of every lens estimate, and the effect of the median over N frames
(report revision, 2026-11-18).

Score = RMS pixel distance from the 46 hand-marked line points to each line's great circle under a lens
(calib_lines.batch_pixel_err, the metric of the report's 2.51 px). Lower = straighter after undistortion.

Rows
  Raw frame             no lens: RMS distance of the clicks to their best straight line in the fisheye frame
  Mean lens             average lens of the training set
  <model>               median lens curve over the 100 frames the pipeline uses (lens_estimator.predict_median)
  Hand calibration      fitted on the same marks: a lower bound, not a fair competitor

Median study (our model): RMS of the median lens over N frames drawn at random from 300 evenly spaced
frames, 50 draws per N.

Usage
-----
    python street_compare.py [--extra "name=kind:dir:tag" ...]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import calib_lines as cl  # noqa: E402
import eval_v3_local as ev  # noqa: E402
import model_polar as mp  # noqa: E402
from lens_estimator import curve_radii  # noqa: E402

ROOT = HERE.parents[1]
VIDEO = ROOT / "Street Video 1_rot20ccw_h264.mp4"
CALIB = ROOT / "config" / "calib_street.json"
DATA = Path("D:/kltn_tmp/eval_data")
OUT = ROOT / "models" / "kout" / "street-compare"

MODELS = {
    "Our model (seed 42)": ("polar", "fisheye-polar-w1-v3d", None),
    "Our model (seed 1)": ("polar", "fisheye-polar-w1-v3d-seed1", None),
    "Our model (seed 2)": ("polar", "fisheye-polar-w1-v3d-seed2", None),
    "TinyViT-21M (reference)": ("tinyvit", "fisheye-tinyvit-21m-v3-d", "D"),
    "DINOv2 (reference)": ("dino", "fisheye-dinov2-s14-v3-d", "D"),
}


IMNET_M = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_S = np.array([0.229, 0.224, 0.225], np.float32)


def predict(kind, m, st, frames640, centre=None):
    """Same preprocessing as the pipeline (lens_estimator.LensEstimator.predict_params)."""
    out = []
    with torch.no_grad():
        for a in range(0, len(frames640), 32):
            fr = frames640[a:a + 32]
            if kind == "polar":
                x = mp.normalise(np.stack([mp.to_polar(f) for f in fr]))
                p = mp.coef_to_params(mp.predict_coef(m, x).double()).numpy()
            else:
                x = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
                              for f in fr]).astype(np.float32) / 255.0
                x = torch.from_numpy(((x - IMNET_M) / IMNET_S).astype(np.float32)).permute(0, 3, 1, 2)
                p = m(x).double().numpy() * st[1] + st[0]
            out.append(p)
    return np.concatenate(out)


def median_lens(P, s, circle):
    """(N, 8) params on the 640 frame -> calib_lines lens in video pixels (median curve, median centre)."""
    r = np.median(curve_radii(P), 0)
    coef = torch.tensor(r, dtype=torch.float64) @ mp.PINV.double().T
    p = mp.coef_to_params(coef[None], (float(np.median(P[:, 6])), float(np.median(P[:, 7]))))[0].numpy()
    return {"fx": p[4] / s, "fy": p[5] / s, "cx": p[6] / s, "cy": p[7] / s, "k": p[:4].astype(float)}


def lens_of(p, s):
    return {"fx": p[4] / s, "fy": p[5] / s, "cx": p[6] / s, "cy": p[7] / s, "k": np.asarray(p[:4], float)}


def rms(lens, marks):
    return float(np.sqrt(np.mean(cl.batch_pixel_err(marks, lens) ** 2)))


def raw_rms(lines):
    d = []
    for pts in lines:
        c = pts - pts.mean(0)
        n = np.linalg.svd(c)[2][-1]          # normal of the best straight line
        d.append(c @ n)
    return float(np.sqrt(np.mean(np.concatenate(d) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[], help='name=kind:dir:tag, e.g. "TinyCNN (grid)=tinycnn:fisheye-tinycnn-224-grid-v3-d:D"')
    ap.add_argument("--draws", type=int, default=50)
    a = ap.parse_args()
    models = dict(MODELS)
    for e in a.extra:
        n, spec = e.split("=", 1)
        kind, d, tag = spec.split(":")
        models[n] = (kind, d, None if tag in ("", "None") else tag)

    ev.import_heavy()
    stats = {"D": ev.norm_stats(DATA / "D" / "norm_stats.json")}
    ref = json.load(open(CALIB))
    circle, W = ref["circle"], ref["width"]
    s = 640.0 / W
    centre = (circle["cx"] * s, circle["cy"] * s)
    lines = [np.asarray(l["points"], float) for l in ref["lines"]]
    marks = cl.to_batch(lines)
    hand = ref["calibration"]
    hand_lens = {"fx": hand["fx"], "fy": hand["fy"], "cx": hand["cx"], "cy": hand["cy"],
                 "k": np.array([hand["k1"], hand["k2"], hand["k3"], hand["k4"]])}

    rs = lambda f: cv2.resize(f, (640, 640), interpolation=cv2.INTER_AREA)
    f100 = [rs(f) for f in cl.sample_frames(VIDEO, 100)]
    f300 = [rs(f) for f in cl.sample_frames(VIDEO, 300)]
    res = {"Raw frame (no undistortion)": raw_rms(lines),
           "Mean lens": rms(lens_of(stats["D"][0], s), marks)}
    single = {}
    for name, (kind, d, tag) in models.items():
        m = ev.load_model(kind, d)
        assert m is not None, d
        P = predict(kind, m, stats.get(tag), f100, centre)
        res[name] = rms(median_lens(P, s, circle), marks)
        single[name] = float(np.median([rms(lens_of(p, s), marks) for p in P]))
        print(f"  {name:32s} median lens {res[name]:5.2f} px | single frame (median) {single[name]:5.2f} px")
    res["Hand calibration (fitted on these marks)"] = rms(hand_lens, marks)

    # median over N frames, our model seed 42
    m = ev.load_model("polar", "fisheye-polar-w1-v3d")
    P300 = predict("polar", m, None, f300, centre)
    rng = np.random.default_rng(0)
    study = {}
    for n in (1, 5, 10, 20, 40, 100, 300):
        draws = 1 if n == 300 else a.draws
        v = [rms(median_lens(P300[rng.choice(300, n, replace=False)], s, circle), marks) for _ in range(draws)]
        study[n] = {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}

    print("\nmarked-line RMS (pixels):")
    for k, v in res.items():
        print(f"  {k:42s} {v:6.2f}")
    print("\nour model, median over N frames (50 random draws from 300 frames):")
    for n, v in study.items():
        print(f"  N = {n:3d}: median {v['median']:.2f} px (10th-90th percentile {v['p10']:.2f}-{v['p90']:.2f})")
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"rms_px": res, "single_frame_median_px": single, "median_over_n": study},
              open(OUT / "street_compare.json", "w"), indent=1)
    print("saved", OUT / "street_compare.json")


if __name__ == "__main__":
    main()
