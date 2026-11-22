"""
WoodScape stress test (report revision, 2026-11-18): which WoodScape difference breaks the models?

Every model is scored (grid error, pixels) on the same 1,000 synthetic test images, first unchanged, then with
one WoodScape-like change at a time, then with all of them:

  frame 4:3 + padding   WoodScape frames are 1280 x 966: at 640 wide they are 483 rows high and padded with black,
                        so the top and bottom 78 rows of the square are black (label unchanged)
  centre shift 3 px     WoodScape's distortion centre is 2-4 px from the image centre: image moved by (+3, -3) px,
                        label cx, cy moved with it
  centre shift 10 px    the same, (+10, -10) px, to show the trend
  car body              the lower part of the frame is covered by a dark car body with a curved top edge
                        (WoodScape side and rear cameras), label unchanged
  all                   4:3 + padding, 3 px shift and car body together

What it cannot test: WoodScape's lenses themselves (they stretch the outer rays where ours compress them, and
reach 190 degrees); that needs new renders.

Usage
-----
    python stress_test.py [--n 1000] [--extra "name=kind:dir:tag" ...]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import eval_v3_local as ev  # noqa: E402
import model_polar as mp  # noqa: E402

DATA = Path("D:/kltn_tmp/eval_data")
OUT = HERE.parents[1] / "models" / "kout" / "stress-test"
C = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
MODELS = {
    "Our model": ("polar", "fisheye-polar-w1-v3d", None),
    "TinyViT-21M (reference)": ("tinyvit", "fisheye-tinyvit-21m-v3-d", "D"),
}


def car_mask(h=640, w=640, top=0.62, bulge=0.10):
    """Dark car body: lower part of the frame below a curve that rises towards the middle."""
    x = np.linspace(-1, 1, w)
    edge = (top - bulge * (1 - x ** 2)) * h
    yy = np.arange(h)[:, None]
    return yy >= edge[None, :]


CAR = car_mask()


def apply(img, lab, cond):
    img, lab = img.copy(), lab.copy()
    if cond in ("pad", "all"):
        img[:78] = 0; img[-79:] = 0
    if cond in ("shift3", "shift10", "all"):
        d = 10 if cond == "shift10" else 3
        M = np.float32([[1, 0, d], [0, 1, -d]])
        img = cv2.warpAffine(img, M, (640, 640), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        lab[6] += d; lab[7] -= d
    if cond in ("car", "all"):
        img[CAR] = (img[CAR] * 0.15 + 20).astype(np.uint8)
    return img, lab


def predict(kind, m, st, imgs):
    out = []
    with torch.no_grad():
        for a in range(0, len(imgs), 64):
            fr = imgs[a:a + 64]
            if kind == "polar":
                x = mp.normalise(np.stack([mp.to_polar(f) for f in fr]))
                p = mp.coef_to_params(mp.predict_coef(m, x).double()).numpy()
            else:
                x = torch.stack([ev.TF(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in fr])
                p = m(x).double().numpy() * st[1] + st[0]
            out.append(p)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    models = dict(MODELS)
    for e in a.extra:
        n, spec = e.split("=", 1)
        kind, d, tag = spec.split(":")
        models[n] = (kind, d, None if tag in ("", "None") else tag)
    ev.import_heavy()
    stats = {"D": ev.norm_stats(DATA / "D" / "norm_stats.json")}
    lab = pd.read_csv(DATA / "D" / "test" / "labels.csv").sample(a.n, random_state=0).reset_index(drop=True)
    imgs0 = [cv2.imread(str(DATA / "D" / "test" / "images" / f)) for f in lab["filename"]]
    T0 = lab[C].to_numpy(np.float64)
    nets = {n: (k, ev.load_model(k, d), stats.get(t)) for n, (k, d, t) in models.items()}
    conds = {"unchanged": "none", "4:3 frame + padding": "pad", "centre shift 3 px": "shift3",
             "centre shift 10 px": "shift10", "car body": "car", "all three (3 px shift)": "all"}
    rows = []
    for cname, cond in conds.items():
        pairs = [apply(im, t, cond) for im, t in zip(imgs0, T0)]
        imgs = [p[0] for p in pairs]; T = np.stack([p[1] for p in pairs])
        r = {"condition": cname}
        mean_lens = np.tile(stats["D"][0], (len(T), 1))
        r["Mean lens"] = float(ev.grid_px(torch.tensor(mean_lens), torch.tensor(T)).mean())
        for n, (k, m, st) in nets.items():
            P = predict(k, m, st, imgs)
            r[n] = float(ev.grid_px(torch.tensor(P), torch.tensor(T)).mean())
        rows.append(r)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "stress_test.csv", index=False)
    cv2.imwrite(str(OUT / "example_all.jpg"), apply(imgs0[0], T0[0], "all")[0])
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
