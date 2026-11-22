"""
Audit a v3-format dataset against the mistakes earlier versions made -> <out>/audit.csv
(check, earlier, value, rule, status) for the dataset dashboard.

  leakage      v1 split WoodScape frames randomly (same calibration in train and test); v3 put the same
               place under two names in different splits (zwartkops, cedar_bridge, signal_hill)
  reuse        v3 cut ~247 squares from each of 147 panoramas; every model overfitted
  labels       v1 had independent fx / fy, a free centre and 26% folding curves
  coverage     v1 content ended near 60 deg, where k3 / k4 barely move a pixel; v2 bent lines too weakly
  images       v1 frames were mostly black; v2 renders were soft (upsampled)

Label checks use every split; image checks use the test images (--images).

Usage
-----
    python audit_dataset.py --labels D:/kltn_tmp/eval_data/D --images D:/kltn_tmp/eval_data/D/test/images \
        --panoramas ../../kaggle_upload/dataset_v3_panoramas_v2 --out ../../out/eda_d
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from build_pano_set_v2 import place
from lens_v2 import line_bow

ROOT = Path(__file__).resolve().parents[2]
K_BOX = {"k1": (-0.02, 0.014), "k2": (-0.08, 0.0115), "k3": (0.0, 0.02), "k4": (-0.0018, 0.001)}
STREET_SHARPNESS = 810.0       # Laplacian variance of street-video frames at 640 (process log, 2026-10-31)
STREET_BOW = 42.7              # lens_v2.line_bow of the street camera


def kb_r(df, t):
    t2 = t * t
    k = [df[c].to_numpy()[:, None] for c in ("k1", "k2", "k3", "k4")]
    return df["fx"].to_numpy()[:, None] * t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def image_stats(path, r_rim):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]
    inside = np.hypot(xx - 319.5, yy - 319.5) < r_rim - 6
    lap = cv2.Laplacian(g, cv2.CV_64F)
    return float((g[inside] <= 4).mean()), float(lap[inside].var()), float(inside.mean())


def row(check, earlier, value, rule, ok, warn=False):
    return {"check": check, "earlier": earlier, "value": value, "rule": rule,
            "status": "Pass" if ok else ("Warn" if warn else "Fail")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--panoramas", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-images", type=int, default=2000)
    a = ap.parse_args()
    lab = pd.concat([pd.read_csv(a.labels / f"labels_{s}.csv").assign(split=s) for s in ("train", "val", "test")],
                    ignore_index=True)
    flat, pano = lab[lab.kind == "flat"], lab[lab.kind != "flat"]
    out = []

    # ---- leakage ----
    n_flat = int((flat.groupby("source")["split"].nunique() > 1).sum())
    out.append(row("Flat photo in two splits", "v1 split frames at random: one camera's frames in train and test",
                   f"{n_flat}", "0 photos", n_flat == 0))
    n_pano = int((pano.groupby("source")["split"].nunique() > 1).sum())
    out.append(row("Panorama in two splits", "v1 random split", f"{n_pano}", "0 panoramas", n_pano == 0))
    places = pano.assign(place=pano["source"].map(lambda s: place(s.rsplit("/", 1)[-1])))
    n_place = int((places.groupby("place")["split"].nunique() > 1).sum())
    out.append(row("Same place in two splits", "v3 had one place under two names in train and test (zwartkops, cedar_bridge)",
                   f"{n_place}", "0 places", n_place == 0))
    src_csv = pd.read_csv(a.panoramas / "panorama_sources.csv", on_bad_lines="skip")
    if "split" in src_csv:
        pinned = src_csv.set_index("file")["split"]
        first = pano.drop_duplicates("source")
        got = first.set_index(first["source"].str.rsplit("/", n=1).str[-1])["split"]
        n_pin = int((got != pinned.reindex(got.index)).sum())
        out.append(row("Panorama split as pinned", "v3 assigned splits by file name only", f"{n_pin} differ",
                       "0 differ", n_pin == 0))
    dup = int(lab.duplicated(["source", "yaw_deg", "pitch_deg", "roll_deg", "k1", "fx"]).sum())
    out.append(row("Identical render twice", "none before; guards the 2-account generation", f"{dup}", "0 renders", dup == 0))

    # ---- reuse ----
    per = pano["source"].value_counts()
    out.append(row("Squares per panorama", "v3 cut a median of 247 squares from each of 147 panoramas",
                   f"median {per.median():.0f}, max {per.max()}", "median at most 60", per.median() <= 60))

    # ---- labels ----
    th = np.linspace(0, np.radians(lab["theta_rim_deg"].to_numpy())[:, None], 200, axis=1)[..., 0]
    t2 = th * th
    k = [lab[c].to_numpy()[:, None] for c in ("k1", "k2", "k3", "k4")]
    r = lab["fx"].to_numpy()[:, None] * th * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))
    fold = float((np.diff(r, axis=1) <= 0).any(axis=1).mean())
    out.append(row("Folding lens curves", "v1: 26% of curves turned back before the rim", f"{fold:.2%}", "0%", fold == 0))
    dfx = float((lab.fx - lab.fy).abs().max())
    dc = float(np.maximum((lab.cx - 320).abs(), (lab.cy - 320).abs()).max())
    out.append(row("fx = fy, centre at (320, 320)", "v1 drew fx and fy independently", f"{dfx:.3f} / {dc:.3f} px",
                   "both 0", dfx < 1e-6 and dc < 1e-6))
    r_rim_lens = r[:, -1]
    drim = float(np.abs(r_rim_lens - lab["r_rim"].to_numpy()).max())
    out.append(row("Rim circle matches the lens", "label check: the drawn rim must be the lens at its rim angle",
                   f"max {drim:.2f} px", "under 1 px", drim < 1))

    # ---- coverage ----
    out.append(row("Outer lens visible (panorama rim)", "v1 content stopped near 60 deg, so k3 / k4 were unlearnable",
                   f"median {pano.theta_rim_deg.median():.1f} deg, min {pano.theta_rim_deg.min():.1f}",
                   "median at least 80 deg", pano.theta_rim_deg.median() >= 80))
    devs = []
    for kind, g in lab.groupby("kind"):
        for c, (lo, hi) in K_BOX.items():
            h, _ = np.histogram(g[c].clip(lo, hi), np.linspace(lo, hi, 11))
            devs.append(np.abs(h / len(g) - 0.1).max())
    out.append(row("Even k1-k4 spread", "before v3 lenses bunched where the sampler put them (user's even-spread rule)",
                   f"worst tenth off by {max(devs):.1%}", "every tenth 10% +- 3 points", max(devs) <= 0.03,
                   warn=max(devs) <= 0.05))
    samp = pano.sample(min(1500, len(pano)), random_state=0)
    bows = np.array([line_bow([s.k1, s.k2, s.k3, s.k4], s.fx, s.theta_rim_deg) for s in samp.itertuples()])
    out.append(row("Lines bend like the street camera", "v2 lines bent too weakly",
                   f"panorama bow median {np.median(bows):.1f}%, street {STREET_BOW}%",
                   f"street bow inside the middle 90%", np.percentile(bows, 5) <= STREET_BOW <= np.percentile(bows, 95)))
    cal = json.loads((ROOT / "config" / "calib_street.json").read_text())["calibration"]
    st = pd.DataFrame([{**{c: cal[c] for c in ("k1", "k2", "k3", "k4")}, "fx": cal["domain_640"]["fx"]}])
    ts = np.radians(np.arange(5, 86, 5))[None, :]
    rs = kb_r(st, ts)[0]
    band = kb_r(pano, ts)
    band[ts.repeat(len(pano), 0) > np.radians(pano["theta_rim_deg"].to_numpy())[:, None]] = np.nan
    lo, hi = np.nanpercentile(band, 5, axis=0), np.nanpercentile(band, 95, axis=0)
    inside = float(((rs >= lo) & (rs <= hi)).mean())
    out.append(row("Street lens inside the panorama lens band", "v2 / v3 checked the street lens by eye only",
                   f"{inside:.0%} of angles 5-85 deg", "100%", inside == 1.0, warn=inside >= 0.8))

    # ---- images ----
    if a.images and a.images.exists():
        test = lab[lab.split == "test"]
        test = test.sample(min(a.max_images, len(test)), random_state=0)
        with ThreadPoolExecutor(12) as ex:
            st_img = list(ex.map(lambda t: image_stats(a.images / t[0], t[1]), zip(test.filename, test.r_rim)))
        black, sharp, fill = (np.array(x) for x in zip(*st_img))
        out.append(row("Black pixels inside the image circle", "v1 frames were mostly black",
                       f"median {np.median(black):.2%}, 95th pct {np.percentile(black, 95):.1%}", "median under 1%",
                       np.median(black) < 0.01))
        out.append(row("Image circle fills the frame", "v1 circle covered little of the frame",
                       f"median {np.median(fill):.0%} of the frame", "median at least 40%", np.median(fill) >= 0.4))
        tk = test["kind"].to_numpy()
        msg = ", ".join(f"{'flat' if kk == 'flat' else 'panorama'} {np.median(sharp[tk == kk]):.0f}" for kk in ("flat", "pano_square") if (tk == kk).any())
        out.append(row("Sharpness (Laplacian variance)", "v2 renders were soft from upsampling",
                       msg + f"; street frames {STREET_SHARPNESS:.0f}", "each median at least half the street frames",
                       all(np.median(sharp[tk == kk]) >= STREET_SHARPNESS / 2 for kk in ("flat", "pano_square") if (tk == kk).any())))
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(a.out / "audit.csv", index=False)
    for o in out:
        print(f"{o['status']:4s}  {o['check']:42s} {o['value']}")


if __name__ == "__main__":
    main()
