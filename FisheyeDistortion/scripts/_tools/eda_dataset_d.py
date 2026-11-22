"""
EDA tables for dataset D (and C beside it): one small CSV per dashboard chart, written to --out.

  composition.csv   dataset, split, kind, images
  scenes.csv        dataset, kind, scenes, images, per_scene_median, per_scene_max
  reuse_hist.csv    dataset, bin, order, panoramas          squares cut from each panorama
  sources.csv       dataset, kind, source, images, share
  param_hist.csv    dataset, kind, param, bin, lo, hi, share  k1-k4 over the v3 lens box in tenths (the generator
                                                             aims for 10% per tenth), f, rim angle, view width, rim radius
  kgrid.csv         dataset, kind, k1_bin, k2_bin, share       k1 x k2 coverage, tenths of the box
  curve_band.csv    group, theta_deg, p05, p25, p50, p75, p95  pixel radius r(theta) on the 640 frame, each lens
                                                             only up to its own rim
  curve_ref.csv     group, theta_deg, r_px                     street camera (hand calibration) and WoodScape median
  look.csv          param, label, p05, p50, p95                camera-look augmentation ranges (D)

Usage
-----
    python eda_dataset_d.py --d D:/kltn_tmp/eval_data/D --c D:/kltn_tmp/eval_data/C --out ../../out/eda_d
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
K_BOX = {"k1": (-0.02, 0.014), "k2": (-0.08, 0.0115), "k3": (0.0, 0.02), "k4": (-0.0018, 0.001)}   # v3 lens box
THETAS = np.arange(0, 96, 5)
LOOK = [("exposure", "Exposure (gain)"), ("gamma", "Gamma"), ("haze", "Haze"), ("saturation", "Saturation"),
        ("hue_deg", "Hue shift (deg)"), ("sharpen", "Sharpen amount"), ("blur_sigma", "Blur sigma (px)"),
        ("motion_len", "Motion blur (px)"), ("noise_sigma", "Noise sigma"), ("jpeg_quality", "JPEG quality"),
        ("vignette", "Vignette"), ("roll_deg", "Roll (deg)"), ("pitch_deg", "Pitch (deg)")]


def load(d):
    if d is None or not Path(d).exists():
        return None
    frames = []
    for s in ("train", "val", "test"):
        f = Path(d) / f"labels_{s}.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(split=s))
    return pd.concat(frames, ignore_index=True) if frames else None


def flat_source(src):
    n = src.replace("flat:", "")
    stem = n.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{8}", stem):
        return "BDD100K"
    if re.fullmatch(r"[A-Za-z0-9_\-]{22}", stem):
        return "Mapillary Vistas"
    return "IDD"


def pano_source(src):
    f = src.rsplit("/", 1)[-1].lower()
    if "hdrmaps" in f:
        return "HDRMaps"
    return "Poly Haven (OpenPano)" if f.startswith("op_") else "Poly Haven"


def radius(df, th_deg):
    t = np.radians(th_deg)[None, :]
    t2 = t * t
    k = [df[c].to_numpy()[:, None] for c in ("k1", "k2", "k3", "k4")]
    r = df["fx"].to_numpy()[:, None] * t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
    r[t > np.radians(df["theta_rim_deg"].to_numpy())[:, None] + 1e-9] = np.nan
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=Path)
    ap.add_argument("--c", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {k: v for k, v in (("D", load(a.d)), ("C", load(a.c))) if v is not None}
    for v in data.values():
        v["kind"] = v["kind"].map({"flat": "flat", "pano_square": "panorama"})
        v["src_name"] = [flat_source(s) if k == "flat" else pano_source(s) for s, k in zip(v["source"], v["kind"])]
    main_name = "D" if "D" in data else "C"

    comp, scenes, reuse, srcs, ph, kg = [], [], [], [], [], []
    bins = [(1, 10), (11, 20), (21, 40), (41, 80), (81, 160), (161, 320), (321, 10 ** 6)]
    for name, v in data.items():
        comp += [{"dataset": name, "split": s, "kind": k, "images": int(n)}
                 for (s, k), n in v.groupby(["split", "kind"]).size().items()]
        for k, g in v.groupby("kind"):
            per = g["source"].value_counts()
            scenes.append({"dataset": name, "kind": k, "scenes": int(per.size), "images": int(len(g)),
                           "per_scene_median": float(per.median()), "per_scene_max": int(per.max())})
            if k == "panorama":
                for i, (lo, hi) in enumerate(bins):
                    reuse.append({"dataset": name, "bin": f"{lo}-{hi}" if hi < 10 ** 6 else f"{lo}+", "order": i,
                                  "panoramas": int(((per >= lo) & (per <= hi)).sum())})
            for s, n in g["src_name"].value_counts().items():
                srcs.append({"dataset": name, "kind": k, "source": s, "images": int(n), "share": n / len(g)})
            for p in ("k1", "k2", "k3", "k4"):
                lo, hi = K_BOX[p]
                e = np.linspace(lo, hi, 11)
                h, _ = np.histogram(g[p].clip(lo, hi), e)
                ph += [{"dataset": name, "kind": k, "param": p, "bin": i, "lo": e[i], "hi": e[i + 1],
                        "share": h[i] / len(g)} for i in range(10)]
            e1 = np.linspace(*K_BOX["k1"], 11)
            e2 = np.linspace(*K_BOX["k2"], 11)
            h2, _, _ = np.histogram2d(g["k1"].clip(*K_BOX["k1"]), g["k2"].clip(*K_BOX["k2"]), [e1, e2])
            kg += [{"dataset": name, "kind": k, "k1_bin": i, "k2_bin": j, "k1_lo": e1[i], "k2_lo": e2[j],
                    "share": h2[i, j] / len(g)} for i in range(10) for j in range(10)]
        for p, (lo, hi) in {"fx": (120, 320), "theta_rim_deg": (60, 90), "flat_hfov_deg": (135, 180),
                            "r_rim": (230, 320)}.items():
            e = np.linspace(lo, hi, 13)
            for k, g in v.groupby("kind"):
                h, _ = np.histogram(g[p].clip(lo, hi), e)
                ph += [{"dataset": name, "kind": k, "param": p, "bin": i, "lo": e[i], "hi": e[i + 1],
                        "share": h[i] / len(g)} for i in range(12)]
    pd.DataFrame(comp).to_csv(a.out / "composition.csv", index=False)
    pd.DataFrame(scenes).to_csv(a.out / "scenes.csv", index=False)
    pd.DataFrame(reuse).to_csv(a.out / "reuse_hist.csv", index=False)
    pd.DataFrame(srcs).round(4).to_csv(a.out / "sources.csv", index=False)
    pd.DataFrame(ph).round(5).to_csv(a.out / "param_hist.csv", index=False)
    pd.DataFrame(kg).round(5).to_csv(a.out / "kgrid.csv", index=False)

    v = data[main_name]
    band = []
    for k, g in v.groupby("kind"):
        r = radius(g, THETAS)
        q = np.nanpercentile(r, [5, 25, 50, 75, 95], axis=0)
        n = np.isfinite(r).sum(0)
        band += [{"group": f"{main_name} {k}", "theta_deg": int(t), "p05": q[0, i], "p25": q[1, i], "p50": q[2, i],
                  "p75": q[3, i], "p95": q[4, i], "lenses": int(n[i])} for i, t in enumerate(THETAS) if n[i] >= 50]
    pd.DataFrame(band).round(2).to_csv(a.out / "curve_band.csv", index=False)

    ref = []
    cal = json.loads((ROOT / "config" / "calib_street.json").read_text())["calibration"]
    st = pd.DataFrame([{**{c: cal[c] for c in ("k1", "k2", "k3", "k4")}, "fx": cal["domain_640"]["fx"],
                        "theta_rim_deg": cal["half_angle_at_rim_deg"]}])
    ref += [{"group": "Street camera", "theta_deg": int(t), "r_px": float(x)}
            for t, x in zip(THETAS, radius(st, THETAS)[0]) if np.isfinite(x)]
    ws_f = Path("D:/kltn_tmp/eval_data/woodscape/labels_v1_squashed.csv")
    if ws_f.exists():
        ws = pd.read_csv(ws_f)     # squashed frame: fx is the horizontal focal, the frame keeps 640 wide
        ws = ws.assign(theta_rim_deg=95.0)
        r = np.nanmedian(radius(ws, THETAS), axis=0)
        ref += [{"group": "WoodScape", "theta_deg": int(t), "r_px": float(x)} for t, x in zip(THETAS, r) if np.isfinite(x)]
    pd.DataFrame(ref).round(2).to_csv(a.out / "curve_ref.csv", index=False)

    look = [{"param": p, "label": lab, "p05": v[p].quantile(.05), "p50": v[p].quantile(.5), "p95": v[p].quantile(.95)}
            for p, lab in LOOK if p in v]
    pd.DataFrame(look).round(3).to_csv(a.out / "look.csv", index=False)
    print(f"wrote {len(list(a.out.glob('*.csv')))} tables for {list(data)} -> {a.out}")


if __name__ == "__main__":
    main()
