"""
Report figures for the two shortlisted models, TinyViT-21M run_3 and Polar run_5 (both v3 D dataset).

out/final/
  fig1_dataset.png          dataset D: images per split and kind, flat-image sources, lens curves (median and
                            5th-95th percentile band, street camera for reference), true rim angle per kind
  fig2_training.png         validation grid error per epoch (both), training versus validation for each model
  fig3_test_results.png     D test, unseen places: cumulative share of images by grid error and by peak
                            signal-to-noise ratio, mean error per image kind, peak signal-to-noise ratio
                            against grid error
  fig4_cost_accuracy.png    every v3 model: peak signal-to-noise ratio against parameters and against latency
  fig5_error_breakdown.png  grid error by true rim angle and by true focal length (quintiles), Polar run_5
                            radius error per ray angle, Polar run_5 test-time averaging and ensembling
  metrics_summary.csv       one row per model: accuracy, image quality and cost together

Inputs: models/kout/fisheye-v3-eval2 (eval_v3_local.py), models/kout/fisheye-polar-study (polar_study.py),
out/eda_d (eda_dataset_d.py), the kernel logs and metrics.json of each run, D labels in --data.

Usage
-----
    python scripts/_tools/report_figures.py --data D:/kltn_tmp/eval_data
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
K = ROOT / "models" / "kout"
OUT = ROOT / "out" / "final"
EDA = ROOT / "out" / "eda_d"

TV, PO = "TinyViT-21M run_3 (v3 D dataset)", "Polar run_5 (v3 D dataset)"
SHORT = {TV: "TinyViT-21M run_3", PO: "Polar run_5"}
# categorical slots 1-3 of the validated palette (all-pairs safe); context series in neutral grey
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
COL = {TV: BLUE, PO: ORANGE}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#ffffff"
PSNR_LABEL = "Peak signal-to-noise ratio (decibels)"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "legend.frameon": False, "figure.facecolor": SURF})


def style(ax, xlabel, ylabel, ygrid=True):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def label_end(ax, x, y, text, color=INK, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=color)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------- fig 1: dataset ----------
def fig_dataset(data):
    comp = pd.read_csv(EDA / "composition.csv").query("dataset == 'D'")
    src = pd.read_csv(EDA / "sources.csv").query("dataset == 'D'")
    band = pd.read_csv(EDA / "curve_band.csv")
    ref = pd.read_csv(EDA / "curve_ref.csv")
    lab = pd.read_csv(data / "D" / "labels_train.csv")
    fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    a = ax[0, 0]
    splits = ["train", "val", "test"]
    names = {"train": "Training", "val": "Validation", "test": "Test"}
    piv = comp.pivot_table(index="split", columns="kind", values="images", aggfunc="sum").reindex(splits)
    x = np.arange(len(splits))
    a.bar(x, piv["flat"], width=0.6, color=BLUE, label="Flat images", edgecolor=SURF, lw=2)
    a.bar(x, piv["panorama"], width=0.6, bottom=piv["flat"], color=ORANGE, label="Panorama squares", edgecolor=SURF, lw=2)
    for i, s in enumerate(splits):
        a.text(i, piv.loc[s].sum(), f"{int(piv.loc[s].sum()):,}", ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks(x, [names[s] for s in splits])
    a.legend(loc="upper right")
    a.set_title("(a) Images per split")
    style(a, "", "Images")

    a = ax[0, 1]
    s = src.query("kind == 'flat'").sort_values("images")
    a.barh(s["source"], s["images"], color=BLUE, height=0.55)
    for y, (n, sh) in enumerate(zip(s["images"], s["share"])):
        a.text(n, y, f"  {n:,} ({sh * 100:.0f}%)", va="center", fontsize=9, color=INK)
    p = src.query("kind != 'flat'")
    a.set_title(f"(b) Flat-image sources (panorama squares: {int(p['images'].sum()):,} from 612 panoramas)")
    a.set_xlim(0, s["images"].max() * 1.35)
    style(a, "Images", "", ygrid=False)
    a.grid(axis="x", color=GRID, lw=0.8)

    a = ax[1, 0]
    for grp, col, name in (("D flat", BLUE, "Flat images"), ("D panorama", ORANGE, "Panorama squares")):
        b = band[band.group == grp]
        a.fill_between(b.theta_deg, b.p05, b.p95, color=col, alpha=0.15, lw=0)
        a.plot(b.theta_deg, b.p50, color=col, lw=2, label=f"{name} (median, 5th to 95th percentile band)")
    r = ref[ref.group == "Street camera"]
    a.plot(r.theta_deg, r.r_px, color=INK, lw=1.5, ls="--", label="Street camera (hand calibration)")
    a.legend(loc="upper left")
    a.set_title("(c) Lens curves: image radius of a ray")
    style(a, "Ray angle from the optical axis (degrees)", "Image radius (pixels, 640-pixel frame)")

    a = ax[1, 1]
    bins = np.arange(50, 92, 1.5)
    for kind, col, name in (("flat", BLUE, "Flat images"), ("pano_square", ORANGE, "Panorama squares")):
        v = lab.loc[lab.kind == kind, "theta_rim_deg"]
        a.hist(v, bins=bins, color=col, alpha=0.75, label=f"{name} (median {v.median():.0f}°)", edgecolor=SURF, lw=0.6)
    a.axvline(85.8, color=INK, ls="--", lw=1.2)
    a.text(85.6, a.get_ylim()[1] * 0.95, "Street camera 85.8°", ha="right", va="top", fontsize=9, color=INK)
    a.legend(loc="upper left")
    a.set_title("(d) True rim angle, training split")
    style(a, "Half-angle at the image-circle rim (degrees)", "Images")
    fig.suptitle("Dataset D (v3): 70,000 synthetic fisheye images", x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig1_dataset.png")


# ---------- fig 2: training ----------
def tinyvit_history():
    log = (K / "fisheye-tinyvit-21m-v3-d" / "fisheye-tinyvit-21m-v3-d.log").read_text(encoding="utf-8")
    rows = re.findall(r"\[(\d+)/\d+\] train=([\d.]+) val_norm=([\d.]+) \| MAE px ([\d.]+)", log)
    return pd.DataFrame([(int(e), float(t), float(v), float(p)) for e, t, v, p in rows],
                        columns=["epoch", "train_loss", "val_loss", "val_px"])


def fig_training():
    tv, po = tinyvit_history(), pd.read_csv(K / "fisheye-polar-w1-v3d" / "history.csv")
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)

    # Polar validation jumps from epoch to epoch until the learning rate decays (~epoch 125): raw values thin,
    # best-so-far bold, so the trend stays readable
    po_best = po.val_px.cummin()
    a = ax[0]
    a.plot(tv.epoch, tv.val_px, color=BLUE, lw=2, label=SHORT[TV])
    a.plot(po.epoch, po.val_px, color=ORANGE, lw=0.8, alpha=0.35, label=f"{SHORT[PO]} (each epoch)")
    a.plot(po.epoch, po_best, color=ORANGE, lw=2.2, label=f"{SHORT[PO]} (best so far)")
    for d, m, col in ((tv, TV, BLUE), (po, PO, ORANGE)):
        i = int(d.val_px.idxmin())
        a.scatter(d.epoch[i], d.val_px[i], s=60, color=col, edgecolor=SURF, lw=2, zorder=3)
        a.annotate(f"best {d.val_px[i]:.2f} (epoch {d.epoch[i]})", (d.epoch[i], d.val_px[i]), xytext=(0, -16),
                   textcoords="offset points", ha="center", fontsize=9, color=INK)
    a.set_ylim(4, 10)
    a.legend(loc="upper right", facecolor=SURF, framealpha=0.9, frameon=True, edgecolor=SURF)
    a.set_title("(a) Validation mean grid error")
    style(a, "Epoch", "Mean grid error (pixels)")

    a = ax[1]
    a.fill_between(po.epoch, po.train_px, po_best, color=ORANGE, alpha=0.12, lw=0,
                   label="Gap between validation and training")
    a.plot(po.epoch, po.val_px, color=ORANGE, lw=0.8, alpha=0.35, label="Validation (each epoch)")
    a.plot(po.epoch, po_best, color=ORANGE, lw=2.2, label="Validation (best so far)")
    a.plot(po.epoch, po.train_px, color=ORANGE, lw=2, ls="--", label="Training (augmented images)")
    label_end(a, po.epoch.iloc[-1], po.train_px.iloc[-1], f"{po.train_px.iloc[-1]:.2f}")
    label_end(a, po.epoch.iloc[-1], po_best.iloc[-1], f"{po_best.iloc[-1]:.2f}")
    a.set_ylim(3, 10)
    a.set_xlim(0, 165)
    a.legend(loc="upper right", facecolor=SURF, framealpha=0.9, frameon=True, edgecolor=SURF)
    a.set_title("(b) Polar run_5: training versus validation")
    style(a, "Epoch", "Mean grid error (pixels)")

    a = ax[2]
    a.fill_between(tv.epoch, tv.val_loss, tv.train_loss, color=BLUE, alpha=0.12, lw=0,
                   label="Gap between training and validation")
    a.plot(tv.epoch, tv.train_loss, color=BLUE, lw=2, ls="--", label="Training (augmented images)")
    a.plot(tv.epoch, tv.val_loss, color=BLUE, lw=2, label="Validation")
    label_end(a, tv.epoch.iloc[-1], tv.train_loss.iloc[-1], f"{tv.train_loss.iloc[-1]:.3f}")
    label_end(a, tv.epoch.iloc[-1], tv.val_loss.iloc[-1], f"{tv.val_loss.iloc[-1]:.3f}")
    a.set_ylim(0, 1.2)
    a.set_xlim(0, 56)
    a.legend(loc="upper right")
    a.set_title("(c) TinyViT-21M run_3: training versus validation")
    style(a, "Epoch", "Loss (grid error / 10 + 0.3 × Huber)")
    fig.suptitle("Training curves (dataset D). Polar run_5: 150 epochs; TinyViT-21M run_3: 50 epochs; both cosine learning-rate schedule",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, "fig2_training.png")


# ---------- fig 3: test results ----------
def per_image():
    d = pd.read_csv(K / "fisheye-v3-eval2" / "per_image.csv")
    d = d[(d.test == "v3 D test") & d.model.isin([TV, PO])]
    d["unseen_place"] = d["unseen_place"].astype(str).str.lower() == "true"
    return d


def ecdf(a, v, col, label):
    v = np.sort(v[np.isfinite(v)])
    a.plot(v, np.arange(1, len(v) + 1) / len(v) * 100, color=col, lw=2, label=label)


def fig_test():
    d = per_image()
    u = d[d.unseen_place]
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)

    a = ax[0, 0]
    for m in (TV, PO):
        v = u[u.model == m].grid_px.to_numpy()
        ecdf(a, v, COL[m], f"{SHORT[m]} (mean {v.mean():.2f}, median {np.median(v):.2f})")
    a.set_xlim(0, 15)
    a.legend(loc="lower right")
    a.set_title("(a) Share of images below a grid error")
    style(a, "Grid error (pixels)", "Images (%)")
    a.grid(axis="x", color=GRID, lw=0.8)

    a = ax[0, 1]
    for m in (TV, PO):
        v = u[u.model == m].psnr.to_numpy()
        ecdf(a, -v, COL[m], f"{SHORT[m]} (median {np.nanmedian(v):.1f}, {np.nanmean(v >= 30) * 100:.1f}% at 30 or more)")
    a.axvline(-30, color=INK, ls="--", lw=1.2)
    a.text(-30.3, 50, "30 decibels", rotation=90, va="center", ha="right", fontsize=9, color=INK)
    ticks = np.arange(-45, -14, 5)
    a.set_xticks(ticks, [str(-t) for t in ticks])
    a.set_xlim(-45, -15)
    a.legend(loc="upper left")
    a.set_title("(b) Share of images at or above a peak signal-to-noise ratio")
    style(a, PSNR_LABEL + ", higher to the left", "Images (%)")
    a.grid(axis="x", color=GRID, lw=0.8)

    a = ax[1, 0]
    groups = [("All", u), ("Flat images", u[u.kind == "flat"]), ("Panorama squares", u[u.kind == "pano_square"])]
    x = np.arange(len(groups))
    w = 0.36
    for j, m in enumerate((TV, PO)):
        vals = [g[g.model == m].grid_px.mean() for _, g in groups]
        bars = a.bar(x + (j - 0.5) * w, vals, w, color=COL[m], label=SHORT[m], edgecolor=SURF, lw=2)
        for b, v in zip(bars, vals):
            a.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks(x, [f"{n}\n({len(g) // 2:,} images)" for n, g in groups])
    a.legend(loc="upper left")
    a.set_ylim(0, 6.5)
    a.set_title("(c) Mean grid error per image kind")
    style(a, "", "Mean grid error (pixels)")

    a = ax[1, 1]
    bins = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 15, 30])
    for m in (TV, PO):
        g = u[u.model == m]
        a.scatter(g.grid_px, g.psnr, s=4, color=COL[m], alpha=0.15, lw=0)
        c = pd.cut(g.grid_px, bins)
        med = g.groupby(c, observed=True).psnr.median()
        mid = [iv.mid for iv in med.index]
        a.plot(mid, med.values, color=COL[m], lw=2.5, marker="o", ms=5, mec=SURF, label=f"{SHORT[m]} (median per bin)")
    a.axhline(30, color=INK, ls="--", lw=1.2)
    a.set_xscale("log")
    a.set_xlim(0.2, 30)
    a.set_xticks([0.25, 0.5, 1, 2, 5, 10, 20], ["0.25", "0.5", "1", "2", "5", "10", "20"])
    a.legend(loc="upper right")
    a.set_title("(d) Peak signal-to-noise ratio against grid error, per image")
    style(a, "Grid error (pixels, logarithmic)", PSNR_LABEL)
    fig.suptitle(f"Test results: dataset D test, places unseen in training ({len(u) // 2:,} images)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig3_test_results.png")


# ---------- fig 4: cost versus accuracy ----------
def costs():
    """name -> (parameters in millions, T4 latency ms, CPU latency ms or nan) from each run's metrics.json."""
    import eval_v3_local as ev
    out = {}
    for name, (kind, kdir, _) in ev.MODELS.items():
        mj = K / kdir / "metrics.json"
        if not mj.exists() or not (K / kdir / "best.pt").exists():
            continue
        m = json.loads(mj.read_text())
        if kind == "polar":
            c = m.get("cost", {})
            out[name] = (c.get("params_M", 0.327), c.get("t4_fp32_ms", np.nan), c.get("cpu_fp32_ms", np.nan))
        else:
            ms = m.get("fps", {}).get("model_ms", np.nan)
            p = {"dino": 23.1, "tinycnn": 0.286, "tinyvit": 5.07 if "5m" in kdir else 20.6}[kind]
            out[name] = (p, ms, np.nan)
    return out


def fig_cost():
    import sys
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "_tools")]
    res = pd.DataFrame(json.load(open(K / "fisheye-v3-eval2" / "eval.json"))["results"])
    res = res[res.test == "D test, unseen places"].set_index("model")
    c = costs()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for a, idx, xl, logx in ((ax[0], 0, "Parameters (millions, logarithmic)", True),
                             (ax[1], 1, "Latency on an NVIDIA T4 graphics card, batch 1 (milliseconds)", False)):
        for name, cc in c.items():
            if name not in res.index or "B dataset" in name or "seed" in name:   # extra seeds: fig10_seeds_cost.png
                continue
            y, x = res.loc[name, "psnr_median"], cc[idx]
            hi = name in COL
            a.scatter(x, y, s=120 if hi else 55, color=COL.get(name, GREY), edgecolor=SURF, lw=2, zorder=3 if hi else 2)
            a.annotate(name.replace(" dataset)", ")"), (x, y), xytext=(8, 0), textcoords="offset points", va="center",
                       fontsize=9 if hi else 8, color=INK if hi else INK2, fontweight="bold" if hi else "normal")
        if logx:
            a.set_xscale("log")
            a.set_xlim(0.15, 120)
        else:
            a.set_xlim(0, 20)
        style(a, xl, PSNR_LABEL + ", median")
        a.grid(axis="x", color=GRID, lw=0.8)
    ax[0].set_title("(a) Image quality against model size")
    ax[1].set_title("(b) Image quality against speed")
    b = res.loc[[n for n in res.index if "B dataset" in n][0], "psnr_median"]
    fig.suptitle(f"Cost against accuracy, v3 models (dataset D test, unseen places). Not shown: DINOv2 run_3, trained without panoramas "
                 f"({b:.1f} decibels)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, "fig4_cost_accuracy.png")
    return c, res


# ---------- fig 5: error breakdown ----------
def fig_breakdown(data):
    d = per_image()
    lab = pd.read_csv(data / "D" / "test" / "labels.csv")[["filename", "theta_rim_deg", "fx"]]
    d = d.merge(lab, on="filename")
    study = json.load(open(K / "fisheye-polar-study" / "study.json"))
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)

    for a, col, title, xl in ((ax[0, 0], "theta_rim_deg", "(a) Grid error by true rim angle", "True rim angle, quintile (degrees)"),
                              (ax[0, 1], "fx", "(b) Grid error by true focal length", "True focal length, quintile (pixels)")):
        q = pd.qcut(d.loc[d.model == PO, col], 5)
        edges = [iv for iv in q.cat.categories]
        x = np.arange(5)
        w = 0.36
        for j, m in enumerate((TV, PO)):
            g = d[d.model == m]
            v = g.groupby(pd.cut(g[col], pd.IntervalIndex(edges)), observed=False).grid_px.mean().to_numpy()
            a.bar(x + (j - 0.5) * w, v, w, color=COL[m], label=SHORT[m], edgecolor=SURF, lw=2)
        a.set_xticks(x, [f"{iv.left:.0f} to {iv.right:.0f}" for iv in edges])
        a.set_ylim(0, 6.5)
        a.legend(loc="upper left")
        a.set_title(title)
        style(a, xl, "Mean grid error (pixels)")

    a = ax[1, 0]
    r = pd.DataFrame(study["radius_by_angle"])
    a.bar(r.theta_deg, r.abs_err_px, width=5.5, color=ORANGE, edgecolor=SURF, lw=2, label="Mean absolute radius error")
    a.plot(r.theta_deg, r.signed_err_px, color=INK, lw=1.8, marker="o", ms=5, label="Mean signed radius error (bias)")
    a.axhline(0, color=INK2, lw=0.8)
    a.set_ylim(-0.5, 8.5)
    a.legend(loc="upper left")
    a.set_title("(c) Polar run_5: radius error per ray angle")
    style(a, "Ray angle from the optical axis (degrees)", "Radius error (pixels)")

    a = ax[1, 1]
    arms = pd.DataFrame(study["arms"]).set_index("arm")
    show = [("base", "Single\npass", 1), ("base + flip (x2)", "With\nmirrored\ninput", 2),
            ("TTA x8", "8 rotated\nor mirrored\ninputs", 8), ("base + Polar run_2 base", "With\nPolar\nrun_2", 2),
            ("TTA x8 + Polar run_2 TTA x8", "Both\nmodels,\n8 inputs each", 16)]
    x = np.arange(len(show))
    vals = [arms.loc[k, "px_mean"] for k, _, _ in show]
    a.bar(x, vals, color=[ORANGE] + [AQUA] * (len(show) - 1), width=0.6, edgecolor=SURF, lw=2)
    for xx, v, (k, _, n) in zip(x, vals, show):
        ps = arms.loc[k, "psnr_median"]
        txt = f"{v:.2f}" + (f"\n{ps:.1f} decibels" if np.isfinite(ps) else "") + f"\n{n} pass{'es' if n > 1 else ''}"
        a.text(xx, v + 0.08, txt, ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks(x, [lab for _, lab, _ in show])
    a.set_ylim(0, 6.5)
    a.set_title("(d) Polar run_5: averaging predictions at test time")
    style(a, "", "Mean grid error, dataset D test (pixels)")
    fig.suptitle("Where the error sits (dataset D test)", x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig5_error_breakdown.png")


def summary(c, res):
    rows = []
    for name in res.index:
        if name not in c and "Null" not in name:
            continue
        r = res.loc[name]
        p, t4, cpu = c.get(name, (np.nan, np.nan, np.nan))
        rows.append({"model": name, "mean_grid_error_pixels": r.grid_px_mean, "median_grid_error_pixels": r.grid_px_median,
                     "psnr_median_db": r.psnr_median, "ssim_median": r.ssim_median, "parameters_millions": p,
                     "t4_latency_ms": t4, "cpu_latency_ms": cpu})
    df = pd.DataFrame(rows).sort_values("mean_grid_error_pixels")
    df.round(3).to_csv(OUT / "metrics_summary.csv", index=False)
    print(df.round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/kltn_tmp/eval_data")
    a = ap.parse_args()
    data = Path(a.data)
    OUT.mkdir(parents=True, exist_ok=True)
    fig_dataset(data)
    fig_training()
    fig_test()
    c, res = fig_cost()
    fig_breakdown(data)
    summary(c, res)


if __name__ == "__main__":
    main()
