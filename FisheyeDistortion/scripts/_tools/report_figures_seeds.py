"""
Report figures for the five dataset-D models, with seed spread where a model has three seeds
(Polar run_5 / 6 / 7, TinyViT-5M run_2 / 3 / 4, TinyCNN-224 run_4 / 5 / 6; TinyViT-21M run_3 and DINOv2 run_4
have seed 42 only). Companion of report_figures.py (fig1-fig5), same style.

out/final/
  fig6_dataset_params.png   dataset D lens and view parameters, flat images against panorama squares
  fig7_training_seeds.png   validation grid error per epoch, one panel per model (each seed, mean of seeds),
                            plus the best-so-far mean of every model on one axis
  fig8_baseline_losses.png  TinyViT-5M and TinyCNN-224: training against validation loss (Huber on z-scored
                            parameters), each seed and the mean, best epoch per seed
  fig9_seeds_results.png    mean of seeds with standard deviation on every test set: grid error, peak
                            signal-to-noise ratio, WoodScape, share of images below a grid error
  fig10_seeds_cost.png      grid error (mean, standard deviation) against parameters and against latency
  seeds_summary.csv         one row per model and test: mean, standard deviation and number of seeds

Inputs: models/kout/fisheye-v3-eval2 (eval_v3_local.py), out/eda_d (eda_dataset_d.py), kernel logs,
history.csv and metrics.json of each run.

Usage
-----
    python scripts/_tools/report_figures_seeds.py
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report_figures import EDA, GRID, GREY, INK, INK2, K, OUT, PSNR_LABEL, SURF, label_end, save, style

# categorical slots 1-5 of the validated palette in fixed order (adjacent-pair safe for bars and lines);
# slots 4-5 sit below 3:1 contrast on white, so every bar and line carries a direct label
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"

# family -> color, parameters (millions), runs as (eval name, kernel dir, seed); ordered by D test error
FAM = {
    "TinyViT-21M": (BLUE, 20.63, [("TinyViT-21M run_3 (v3 D dataset)", "fisheye-tinyvit-21m-v3-d", 42)]),
    "Polar": (ORANGE, 0.327, [("Polar run_5 (v3 D dataset)", "fisheye-polar-w1-v3d", 42),
                              ("Polar run_6 (v3 D dataset, seed 1)", "fisheye-polar-w1-v3d-seed1", 1),
                              ("Polar run_7 (v3 D dataset, seed 2)", "fisheye-polar-w1-v3d-seed2", 2)]),
    "DINOv2-S14": (AQUA, 23.14, [("DINOv2 run_4 (v3 D dataset)", "fisheye-dinov2-s14-v3-d", 42)]),
    "TinyViT-5M": (YELLOW, 5.07, [("TinyViT-5M run_2 (v3 D dataset)", "fisheye-tinyvit-5m-v3-d", 42),
                                  ("TinyViT-5M run_3 (v3 D dataset, seed 1)", "fisheye-tinyvit-5m-v3-d-seed1", 1),
                                  ("TinyViT-5M run_4 (v3 D dataset, seed 2)", "fisheye-tinyvit-5m-v3-d-seed2", 2)]),
    "TinyCNN-224": (MAGENTA, 0.286, [("TinyCNN-224 run_4 (v3 D dataset)", "fisheye-tinycnn-224-v3-d", 42),
                                     ("TinyCNN-224 run_5 (v3 D dataset, seed 1)", "fisheye-tinycnn-224-v3-d-seed1", 1),
                                     ("TinyCNN-224 run_6 (v3 D dataset, seed 2)", "fisheye-tinycnn-224-v3-d-seed2", 2)]),
}
NULL = "Null (C train mean lens)"
TESTS = [("D test, unseen places", "D test,\nunseen places"), ("D test", "D test"), ("A test", "A test"),
         ("B test", "B test")]
WS = [("WoodScape (image centre)", "Padded around\nthe image centre"),
      ("WoodScape (true centre)", "Padded around the\ntrue optical centre")]


def seeds_label(fam):
    n = len(FAM[fam][2])
    return f"{fam} ({n} seeds)" if n > 1 else f"{fam} (1 seed)"


# ---------- histories ----------
def history(kdir):
    """Per-epoch validation grid px (+ training px for Polar, losses for the others)."""
    h = K / kdir / "history.csv"
    if h.exists():
        return pd.read_csv(h)
    log = (K / kdir / f"{kdir}.log").read_text(encoding="utf-8")
    rows = re.findall(r"\[(\d+)/\d+\] train=([\d.]+) val_norm=([\d.]+) \| MAE px ([\d.]+)", log)
    return pd.DataFrame([(int(e), float(t), float(v), float(p)) for e, t, v, p in rows],
                        columns=["epoch", "train_loss", "val_loss", "val_px"])


def seed_stack(hs, col):
    """Epochs that every seed reached -> (epochs, array seeds x epochs)."""
    n = min(len(h) for h in hs)
    return hs[0].epoch.to_numpy()[:n], np.stack([h[col].to_numpy()[:n] for h in hs])


# ---------- fig 6: dataset parameters ----------
def fig_params():
    ph = pd.read_csv(EDA / "param_hist.csv").query("dataset == 'D'")
    show = [("k1", "Distortion coefficient k1"), ("k2", "Distortion coefficient k2"),
            ("k3", "Distortion coefficient k3"), ("k4", "Distortion coefficient k4"),
            ("fx", "Focal length (pixels)"), ("theta_rim_deg", "Rim angle (degrees)"),
            ("r_rim", "Image-circle radius (pixels)"), ("flat_hfov_deg", "View width of the source image (degrees)")]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5), constrained_layout=True)
    for a, (p, xl) in zip(ax.flat, show):
        for kind, col, name in (("flat", BLUE, "Flat images"), ("panorama", ORANGE, "Panorama squares")):
            g = ph[(ph.param == p) & (ph.kind == kind)].sort_values("bin")
            if g.empty:
                continue
            a.stairs(g.share.to_numpy() * 100, np.r_[g.lo.to_numpy(), g.hi.to_numpy()[-1]], color=col, lw=2,
                     baseline=None, label=name)
        if p.startswith("k"):
            a.axhline(10, color=INK2, ls="--", lw=1)
            a.set_ylim(0, 12.5)
        a.set_title(xl, fontsize=10)
        style(a, "", "Images (%)")
    ax[0, 0].text(0.02, 0.97, "Dashed: generator target, 10% of images per tenth of the range", transform=ax[0, 0].transAxes,
                  fontsize=8, color=INK2, va="top")
    ax[0, 0].legend(loc="lower left")
    fig.suptitle("Dataset D: distribution of lens and view parameters (all splits)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    save(fig, "fig6_dataset_params.png")


# ---------- fig 7: training curves with seeds ----------
def fig_training():
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5), constrained_layout=True, sharey=True)
    best_so_far = {}
    for a, (fam, (col, _, runs)) in zip(ax.flat, FAM.items()):
        hs = [history(k) for _, k, _ in runs]
        for h in hs:
            a.plot(h.epoch, h.val_px, color=col, lw=0.9, alpha=0.45)
            i = int(h.val_px.idxmin())
            a.scatter(h.epoch[i], h.val_px[i], s=40, color=col, edgecolor=SURF, lw=1.5, zorder=3)
        e, v = seed_stack(hs, "val_px")
        best_so_far[fam] = (e, np.minimum.accumulate(v, axis=1).mean(0))
        if fam == "Polar":
            # validation jumps from epoch to epoch until the learning rate decays: mean of seeds thin,
            # best-so-far mean bold, so the trend stays readable
            a.plot(e, v.mean(0), color=col, lw=1, label="Validation, mean of seeds")
            a.plot(e, best_so_far[fam][1], color=col, lw=2.4, label="Validation best so far, mean of seeds")
            a.plot([], [], color=col, lw=0.9, alpha=0.45, label="Validation, each seed")
        elif len(hs) > 1:
            a.plot(e, v.mean(0), color=col, lw=2.2, label="Validation, mean of seeds")
            a.plot([], [], color=col, lw=0.9, alpha=0.45, label="Validation, each seed")
        else:
            a.plot(e, v[0], color=col, lw=2.2, label="Validation")
        if "train_px" in hs[0]:
            et, t = seed_stack(hs, "train_px")
            a.plot(et, t.mean(0), color=col, lw=1.8, ls="--", label="Training (augmented images), mean of seeds")
            label_end(a, et[-1], t.mean(0)[-1], f"{t.mean(0)[-1]:.2f}")
        a.scatter([], [], s=40, color=col, label="Best epoch (checkpoint kept)")
        stops = ", ".join(str(len(h)) for h in hs)
        a.set_title(f"{seeds_label(fam)}: stopped at epoch {stops}", fontsize=10)
        a.legend(loc="upper right", fontsize=8.5)
        style(a, "Epoch", "Mean grid error, validation (pixels)")
    a = ax.flat[5]
    ends = sorted(best_so_far, key=lambda f: best_so_far[f][1][-1])
    y_lab = []
    for fam in ends:                      # labels at least 0.45 px apart so the close finishers stay readable
        y = best_so_far[fam][1][-1]
        y_lab.append(max(y, y_lab[-1] + 0.45) if y_lab else y)
    for fam, yl in zip(ends, y_lab):
        e, b = best_so_far[fam]
        a.plot(e, b, color=FAM[fam][0], lw=2.2)
        a.annotate(f"{fam} {b[-1]:.2f}", (e[-1], b[-1]), xytext=(e[-1] * 1.12, yl), va="center", fontsize=9, color=INK)
    a.set_xscale("log")
    a.set_xlim(1, 500)
    a.set_title("Best validation error so far, mean of seeds", fontsize=10)
    style(a, "Epoch (logarithmic)", "Mean grid error, validation (pixels)")
    ax[0, 0].set_ylim(3, 15)
    fig.suptitle("Training curves on dataset D. Polar: 150 epochs; TinyViT-21M and DINOv2: 50; TinyViT-5M: 15 "
                 "and TinyCNN-224: 60, both with early stopping", x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, "fig7_training_seeds.png")


# ---------- fig 8: baseline losses ----------
def fig_baselines():
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for a, fam in zip(ax, ("TinyViT-5M", "TinyCNN-224")):
        col, _, runs = FAM[fam]
        hs = [history(k) for _, k, _ in runs]
        for h in hs:
            a.plot(h.epoch, h.train_loss, color=col, lw=0.9, ls="--", alpha=0.5)
            a.plot(h.epoch, h.val_loss, color=col, lw=0.9, alpha=0.5)
            i = int(h.val_loss.idxmin())
            a.scatter(h.epoch[i], h.val_loss[i], s=40, color=col, edgecolor=SURF, lw=1.5, zorder=3)
        e, t = seed_stack(hs, "train_loss")
        _, v = seed_stack(hs, "val_loss")
        a.fill_between(e, t.mean(0), v.mean(0), where=v.mean(0) > t.mean(0), color=col, alpha=0.15, lw=0,
                       label="Validation above training")
        a.plot(e, t.mean(0), color=col, lw=2.2, ls="--", label="Training (augmented images), mean of seeds")
        a.plot(e, v.mean(0), color=col, lw=2.2, label="Validation, mean of seeds")
        a.scatter([], [], s=40, color=col, label="Best epoch per seed")
        label_end(a, e[-1], t.mean(0)[-1], f"{t.mean(0)[-1]:.3f}")
        label_end(a, e[-1], v.mean(0)[-1], f"{v.mean(0)[-1]:.3f}")
        a.set_title(f"{seeds_label(fam)}: best epochs " + ", ".join(str(int(h.epoch[h.val_loss.idxmin()])) for h in hs),
                    fontsize=10)
        a.legend(loc="upper right", fontsize=8.5)
        style(a, "Epoch", "Huber loss on z-scored parameters")
    fig.suptitle("Baselines on dataset D: training against validation loss (original recipe, only the data changed)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, "fig8_baseline_losses.png")


# ---------- results ----------
def results():
    res = pd.DataFrame(json.load(open(K / "fisheye-v3-eval2" / "eval.json"))["results"])
    rows = []
    for fam, (_, params, runs) in FAM.items():
        names = [n for n, _, _ in runs]
        for test, g in res[res.model.isin(names)].groupby("test"):
            r = {"model": fam, "test": test, "seeds": len(g), "parameters_millions": params,
                 "t4_latency_ms": np.mean([latency(k) for _, k, _ in runs])}
            for m in ("grid_px_mean", "grid_px_median", "psnr_median", "ssim_median"):
                r[m] = g[m].mean()
                r[m + "_std"] = g[m].std() if len(g) > 1 else np.nan
                r[m + "_seeds"] = list(g[m])
            rows.append(r)
    for test, g in res[res.model == NULL].groupby("test"):
        rows.append({"model": "Null", "test": test, "seeds": 1, **{m: g[m].iloc[0] for m in
                     ("grid_px_mean", "grid_px_median", "psnr_median", "ssim_median")}})
    return pd.DataFrame(rows)


def latency(kdir):
    m = json.loads((K / kdir / "metrics.json").read_text())
    return m["cost"]["t4_fp32_ms"] if "cost" in m else m["fps"]["model_ms"]


def bar_group(a, df, tests, metric, fmt):
    x = np.arange(len(tests))
    w = 0.8 / len(FAM)
    for j, (fam, (col, _, _)) in enumerate(FAM.items()):
        xs = x + (j - (len(FAM) - 1) / 2) * w
        rs = [df[(df.model == fam) & (df.test == t)].iloc[0] for t, _ in tests]
        v = np.array([r[metric] for r in rs])
        sd = np.array([r[metric + "_std"] for r in rs], float)
        a.bar(xs, v, w, color=col, edgecolor=SURF, lw=2, label=seeds_label(fam))
        a.errorbar(xs, v, yerr=np.nan_to_num(sd), fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
        for xx, r in zip(xs, rs):
            a.scatter([xx] * len(r[metric + "_seeds"]), r[metric + "_seeds"], s=9, color=INK, zorder=3, lw=0)
        for xx, vv, s in zip(xs, v, sd):
            a.annotate(fmt(vv), (xx, vv + np.nan_to_num(s)), xytext=(0, 3), textcoords="offset points", ha="center",
                       va="bottom", fontsize=7.5, color=INK)
    a.set_xticks(x, [lab for _, lab in tests])


def fig_results(df):
    fig, ax = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

    a = ax[0, 0]
    bar_group(a, df, TESTS, "grid_px_mean", lambda v: f"{v:.2f}")
    a.set_ylim(0, 12.5)
    a.legend(loc="upper left", ncol=3, fontsize=8.5)
    a.set_title("(a) Mean grid error, synthetic test sets")
    style(a, "", "Mean grid error (pixels)")

    a = ax[0, 1]
    x = np.arange(len(TESTS))
    w = 0.8 / len(FAM)
    for j, (fam, (col, _, _)) in enumerate(FAM.items()):
        xs = x + (j - (len(FAM) - 1) / 2) * w
        rs = [df[(df.model == fam) & (df.test == t)].iloc[0] for t, _ in TESTS]
        v = np.array([r["psnr_median"] for r in rs])
        sd = np.nan_to_num(np.array([r["psnr_median_std"] for r in rs], float))
        a.errorbar(xs, v, yerr=sd, fmt="o", ms=8, color=col, mec=SURF, mew=1.5, ecolor=INK, elinewidth=1.2, capsize=3,
                   label=seeds_label(fam))
        for xx, vv, s in zip(xs, v, sd):
            a.annotate(f"{vv:.1f}", (xx, vv + s), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                       fontsize=7.5, color=INK)
    for i, (t, _) in enumerate(TESTS):
        nv = df[(df.model == "Null") & (df.test == t)].psnr_median.iloc[0]
        a.hlines(nv, i - 0.42, i + 0.42, color=GREY, ls="--", lw=1.2)
    a.text(len(TESTS) - 0.58, df[(df.model == "Null") & (df.test == TESTS[-1][0])].psnr_median.iloc[0] - 0.1,
           "Null (average lens)", fontsize=8, color=INK2, va="top", ha="left")
    a.set_xticks(x, [lab for _, lab in TESTS])
    a.set_ylim(19.5, 24.2)
    a.set_title("(b) Median peak signal-to-noise ratio, synthetic test sets")
    style(a, "", PSNR_LABEL)

    a = ax[1, 0]
    bar_group(a, df, WS, "grid_px_mean", lambda v: f"{v:.1f}")
    for i, (t, _) in enumerate(WS):
        nv = df[(df.model == "Null") & (df.test == t)].grid_px_mean.iloc[0]
        a.hlines(nv, i - 0.42, i + 0.42, color=INK, ls="--", lw=1.4)
        a.text(i + 0.42, nv, f" Null\n {nv:.1f}", fontsize=8, color=INK, va="center")
    a.set_xlim(-0.5, 1.65)
    a.set_ylim(0, 47)
    a.set_title("(c) Mean grid error on WoodScape (500 real fisheye frames)")
    style(a, "", "Mean grid error (pixels)")

    a = ax[1, 1]
    d = pd.read_csv(K / "fisheye-v3-eval2" / "per_image.csv", usecols=["model", "test", "unseen_place", "grid_px"])
    d = d[(d.test == "v3 D test") & (d.unseen_place.astype(str).str.lower() == "true")]
    for fam, (col, _, runs) in FAM.items():
        v = np.sort(d[d.model.isin([n for n, _, _ in runs])].grid_px.to_numpy())
        a.plot(v, np.arange(1, len(v) + 1) / len(v) * 100, color=col, lw=2,
               label=f"{seeds_label(fam)}: median {np.median(v):.2f} (images of all seeds pooled)")
    a.set_xlim(0, 20)
    a.legend(loc="lower right", fontsize=8.5)
    a.set_title("(d) Share of images below a grid error, D test unseen places")
    style(a, "Grid error (pixels)", "Images (%)")
    a.grid(axis="x", color=GRID, lw=0.8)
    fig.suptitle("Test results of the dataset-D models. Bar or dot: mean of seeds (42, 1, 2 where available); "
                 "whisker: standard deviation; small dots: each seed",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "fig9_seeds_results.png")


def fig_cost(df):
    u = df[df.test == "D test, unseen places"].set_index("model")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for a, col_x, xl, logx in ((ax[0], "parameters_millions", "Parameters (millions, logarithmic)", True),
                               (ax[1], "t4_latency_ms", "Latency on an NVIDIA T4 graphics card, batch 1 (milliseconds)", False)):
        for fam, (col, _, _) in FAM.items():
            r = u.loc[fam]
            a.errorbar(r[col_x], r.grid_px_mean, yerr=np.nan_to_num(r.grid_px_mean_std), fmt="o", ms=11, color=col,
                       mec=SURF, mew=2, ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
            sd = f" ± {r.grid_px_mean_std:.2f}" if np.isfinite(r.grid_px_mean_std) else " (1 seed)"
            left = logx and fam == "TinyViT-21M"     # DINOv2 sits just above it on the size axis
            a.annotate(f"{fam}\n{r.grid_px_mean:.2f}{sd}", (r[col_x], r.grid_px_mean), xytext=(-10 if left else 10, 0),
                       textcoords="offset points", va="center", ha="right" if left else "left", fontsize=9, color=INK)
        if logx:
            a.set_xscale("log")
            a.set_xlim(0.15, 120)
        else:
            a.set_xlim(0, 17)
        a.axhline(u.loc["Null", "grid_px_mean"], color=GREY, ls="--", lw=1.2)
        a.text(0.01, u.loc["Null", "grid_px_mean"] - 0.2, "Null (average lens)", transform=a.get_yaxis_transform(),
               fontsize=8, color=INK2, va="top")
        a.set_ylim(0, 16)
        style(a, xl, "Mean grid error (pixels), lower is better")
        a.grid(axis="x", color=GRID, lw=0.8)
    ax[0].set_title("(a) Error against model size")
    ax[1].set_title("(b) Error against speed")
    fig.suptitle("Cost against accuracy, dataset D test unseen places (mean of seeds; whisker: standard deviation)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, "fig10_seeds_cost.png")


def summary(df):
    keep = ["model", "test", "seeds", "grid_px_mean", "grid_px_mean_std", "grid_px_median", "grid_px_median_std",
            "psnr_median", "psnr_median_std", "ssim_median", "ssim_median_std", "parameters_millions", "t4_latency_ms"]
    order = {t: i for i, t in enumerate([t for t, _ in TESTS] + [t for t, _ in WS])}
    s = df[df.test.isin(order)][keep].copy()
    s["o"] = s.test.map(order)
    s = s.sort_values(["o", "grid_px_mean"]).drop(columns="o")
    s.round(3).to_csv(OUT / "seeds_summary.csv", index=False)
    print(s[s.test == "D test, unseen places"].round(3).to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_params()
    fig_training()
    fig_baselines()
    df = results()
    fig_results(df)
    fig_cost(df)
    summary(df)


if __name__ == "__main__":
    main()
