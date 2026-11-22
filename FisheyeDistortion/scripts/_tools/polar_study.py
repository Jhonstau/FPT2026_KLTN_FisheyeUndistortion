"""
Polar run_5 (v3 D dataset) on the v3 D test set: where its error sits, and what test-time changes buy.

Arms (no retraining)
- base:          one forward pass
- flip:          the polar image mirrored along angle (= the frame mirrored); a radial lens is unchanged
- shift x4:      angle rolls of 0/16/32/48 rows (the net strides angle by 64, so these are not identical)
- TTA x8:        shift x4 with and without flip, radii averaged
- + Polar run_2: TTA x8 of run_5 and run_2 averaged (two 0.33M nets)
- calibrated:    per ray angle, r_true = a + b r_pred fitted on one half of the panorama places (flat images
                 split by filename hash) and applied to the other half, both ways; checks whether the
                 predictions are pulled toward the mean lens

Diagnostics: signed radius error and slope per ray angle (inside the true rim only), error by true rim angle
and by focal length. PSNR / SSIM as in eval_v3_local.py (640 px, 90 deg pinhole view).

Usage
-----
    python scripts/_tools/polar_study.py --data D:/kltn_tmp/eval_data
"""

import argparse
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import model_polar as mp  # noqa: E402
from curv_loss import grid_px  # noqa: E402
from eval_v3_local import KOUT, place, psnr_job  # noqa: E402

C = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
OUT = KOUT / "fisheye-polar-study"
SHIFTS = (0, 16, 32, 48)


def true_radii(lab):
    """Label lens -> radius (px) at each of mp.TH_OUT, (N, 12)."""
    th = mp.TH_OUT.double().numpy()[None]
    k = lab[["k1", "k2", "k3", "k4"]].to_numpy(np.float64)
    poly = th + k[:, :1] * th ** 3 + k[:, 1:2] * th ** 5 + k[:, 2:3] * th ** 7 + k[:, 3:4] * th ** 9
    return lab["fx"].to_numpy(np.float64)[:, None] * poly


def radii_arms(m, P, chunk=64):
    """P: (N, A, R) uint8 polar images -> {arm: (N, 12) radii as the checkpoint's LS layer sees them}."""
    out = {f"s{s}{'f' if fl else ''}": [] for s in SHIFTS for fl in (0, 1)}
    with torch.no_grad():
        for a in range(0, len(P), chunk):
            x = mp.normalise(P[a:a + chunk])
            for s in SHIFTS:
                for fl in (0, 1):
                    xi = torch.roll(x, s, 2)
                    out[f"s{s}{'f' if fl else ''}"].append(m.radii(xi.flip(2) if fl else xi).double().numpy())
            print(f"  {min(a + chunk, len(P))}/{len(P)}", end="\r", flush=True)
    print()
    return {k: np.concatenate(v) for k, v in out.items()}


def to_params(m, radii):
    """Radii -> 8 KB params through the checkpoint's own LS layer (fp16 emulation for run_1-3)."""
    r = torch.tensor(radii, dtype=torch.float32)
    coef = mp.ls_layer(r) if getattr(m, "ls_fp16", False) else r @ m.pinv.T
    return mp.coef_to_params(coef.double()).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/kltn_tmp/eval_data")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count()))
    args = ap.parse_args()
    data = Path(args.data)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    lab = pd.read_csv(data / "D" / "test" / "labels.csv")
    paths = [str(data / "D" / "test" / "images" / f) for f in lab["filename"]]
    T = lab[C].to_numpy(np.float64)

    pcache = OUT / "polar_D_test.npy"
    if pcache.exists():
        P = np.load(pcache)
    else:
        with ThreadPoolExecutor(8) as ex:
            P = np.stack(list(ex.map(lambda p: mp.to_polar(cv2.imread(p, cv2.IMREAD_COLOR)), paths)))
        np.save(pcache, P)

    nets = {"run_5": mp.load(KOUT / "fisheye-polar-w1-v3d" / "best.pt"),
            "run_2": mp.load(KOUT / "fisheye-polar-w1-v3c" / "best.pt")}
    rcache = OUT / "radii.pkl"
    R = pd.read_pickle(rcache) if rcache.exists() else {}
    for n, m in nets.items():
        if n not in R:
            print("predicting", n)
            R[n] = radii_arms(m, P)
    pd.to_pickle(R, rcache)

    r5, r2 = R["run_5"], R["run_2"]
    tta = lambda d, keys: np.mean([d[k] for k in keys], 0)
    all8 = list(r5)
    arms = {
        "base": to_params(nets["run_5"], r5["s0"]),
        "flip": to_params(nets["run_5"], r5["s0f"]),
        "base + flip (x2)": to_params(nets["run_5"], tta(r5, ["s0", "s0f"])),
        "shift x4": to_params(nets["run_5"], tta(r5, [f"s{s}" for s in SHIFTS])),
        "TTA x8": to_params(nets["run_5"], tta(r5, all8)),
        "Polar run_2 base": to_params(nets["run_2"], r2["s0"]),
    }
    # ensemble: average the two nets' curves (each through its own LS layer), as params via radii space
    p5, p2 = arms["TTA x8"], to_params(nets["run_2"], tta(r2, all8))
    coef = lambda p: np.concatenate([p[:, 4:5], p[:, :4] * p[:, 4:5]], 1)
    arms["TTA x8 + Polar run_2 TTA x8"] = mp.coef_to_params(torch.tensor((coef(p5) + coef(p2)) / 2)).numpy()
    arms["base + Polar run_2 base"] = mp.coef_to_params(
        torch.tensor((coef(arms["base"]) + coef(arms["Polar run_2 base"])) / 2)).numpy()

    # radius diagnostics on the base arm (radii recovered from its params, so the LS layer is included)
    rt = true_radii(lab)
    th_deg = np.degrees(mp.TH_OUT.numpy())
    inside = th_deg[None] <= lab["theta_rim_deg"].to_numpy()[:, None]
    rp = true_radii(pd.DataFrame(arms["base"], columns=C))
    diag = []
    for j, t in enumerate(th_deg):
        msk = inside[:, j]
        if msk.sum() < 10:                                       # no test lens reaches this ray
            continue
        e = rp[msk, j] - rt[msk, j]
        b = np.polyfit(rt[msk, j], rp[msk, j], 1)[0]
        diag.append({"theta_deg": round(float(t), 1), "n": int(msk.sum()), "true_r_mean": float(rt[msk, j].mean()),
                     "signed_err_px": float(e.mean()), "abs_err_px": float(np.abs(e).mean()),
                     "slope_pred_vs_true": float(b)})

    # calibration, 2-fold by place (flat: filename hash)
    key = np.where(lab["kind"] == "pano_square", lab["source"].map(place), lab["filename"])
    fold = np.array([zlib.crc32(str(k).encode()) % 2 for k in key])     # deterministic, unlike hash()
    rcal = rp.copy()
    for f in (0, 1):
        fit, app = fold != f, fold == f
        for j in range(12):
            msk = fit & inside[:, j]
            if msk.sum() >= 50:                                  # rays no lens reaches stay as predicted
                b, a = np.polyfit(rp[msk, j], rt[msk, j], 1)
                rcal[app, j] = a + b * rp[app, j]
    rcal = np.maximum.accumulate(rcal, 1)                       # keep the curve monotone
    arms["calibrated (2-fold by place)"] = mp.coef_to_params(
        torch.tensor(rcal) @ mp.PINV.double().T).numpy()

    px = {a: grid_px(torch.tensor(p), torch.tensor(T)).numpy() for a, p in arms.items()}
    score_arms = ["base", "TTA x8", "TTA x8 + Polar run_2 TTA x8", "calibrated (2-fold by place)"]
    tasks = [(paths[i], None, T[i], {a: arms[a][i] for a in score_arms}) for i in range(len(T))]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(psnr_job, tasks, chunksize=16))
    psnr = {a: np.array([r[a][0] for r in res]) for a in score_arms}

    kind = lab["kind"].to_numpy()
    fresh = (kind != "pano_square") | ~lab["source"].map(place).isin(
        set(pd.concat([pd.read_csv(data / "C" / f"labels_{s}.csv") for s in ("train", "val")])
            .query("kind == 'pano_square'")["source"].map(place))).to_numpy()
    rows = []
    for a in arms:
        r = {"arm": a, "passes": {"base": 1, "flip": 1, "base + flip (x2)": 2, "shift x4": 4, "TTA x8": 8,
                                  "Polar run_2 base": 1, "TTA x8 + Polar run_2 TTA x8": 16,
                                  "base + Polar run_2 base": 2, "calibrated (2-fold by place)": 1}[a],
             "px_mean": float(px[a].mean()), "px_median": float(np.median(px[a])),
             "px_unseen_places": float(px[a][fresh].mean()),
             "px_flat": float(px[a][kind == "flat"].mean()), "px_pano": float(px[a][kind != "flat"].mean())}
        if a in psnr:
            r["psnr_median"] = float(np.nanmedian(psnr[a]))
            r["psnr_ge_30_pct"] = float(100 * np.nanmean(psnr[a] >= 30))
        rows.append(r)

    # where the base error sits
    by = []
    for col, label in (("theta_rim_deg", "true rim angle (deg)"), ("fx", "true focal length (px)")):
        q = pd.qcut(lab[col], 5)
        for b, idx in lab.groupby(q, observed=True).groups.items():
            by.append({"by": label, "bin": str(b), "n": len(idx), "px_mean": float(px["base"][idx].mean()),
                       "psnr_median": float(np.nanmedian(psnr["base"][idx]))})

    df, dd, db = pd.DataFrame(rows), pd.DataFrame(diag), pd.DataFrame(by)
    json.dump({"arms": rows, "radius_by_angle": diag, "error_by": by}, open(OUT / "study.json", "w"), indent=1)
    pd.DataFrame({"filename": lab["filename"], "kind": kind, "unseen_place": fresh,
                  **{f"px_{a}": px[a] for a in arms}, **{f"psnr_{a}": psnr[a] for a in psnr}}).to_csv(
        OUT / "per_image.csv", index=False)
    pd.set_option("display.width", 220)
    for t in (df, dd, db):
        print(t.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
