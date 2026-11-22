"""
Per-epoch training curves of the DINOv2 and Tiny runs, parsed from the Kaggle kernel logs.

Runs trained with the original loss (Huber only) have no per-epoch grid pixel error and a training loss
on a different formula, so they get their own training-loss panel and only their final test grid px
(a hollow marker at the best epoch) in the grid panel. Dashed lines: always predicting the test set's
average lens. Also writes history_from_log.csv next to each log.

Usage
-----
    python scripts/_tools/plot_training_curves.py --out out/dino_vs_tiny_training_curves.png
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from curv_loss import grid_px  # noqa: E402

C = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
K = ROOT / "models" / "kout"
# name, log, metrics.json, predictions.csv, color (validated categorical order), grid loss?, v1 test set?
RUNS = [
    ("DINOv2 run_1 (v1 dataset)", K / "fisheye-dinov2-s14-grid-loss/fisheye-dinov2-s14-grid-loss.log",
     K / "fisheye-dinov2-s14-grid-loss/metrics.json", K / "fisheye-dinov2-s14-grid-loss/predictions.csv", "#2a78d6", True, True),
    ("DINOv2 run_2 (v3 A dataset)", K / "fisheye-dinov2-s14-v3-a/fisheye-dinov2-s14-v3-a.log",
     K / "fisheye-dinov2-s14-v3-a/metrics.json", K / "fisheye-dinov2-s14-v3-a/predictions.csv", "#1baf7a", True, False),
    ("DINOv2 run_3 (v3 B dataset)", K / "fisheye-dinov2-s14-v3-b/fisheye-dinov2-s14-v3-b.log",
     K / "fisheye-dinov2-s14-v3-b/metrics.json", K / "fisheye-dinov2-s14-v3-b/predictions.csv", "#eb6834", True, False),
    ("TinyViT-21M run_1 (v1 dataset, grid loss)", K / "fisheye-tinyvit-21m-grid-loss/fisheye-tinyvit-21m-grid-loss.log",
     K / "fisheye-tinyvit-21m-grid-loss/metrics.json", K / "fisheye-tinyvit-21m-grid-loss/predictions.csv", "#eda100", True, True),
    ("TinyCNN-224 run_1 (v1 dataset, original loss)", Path("D:/kltn_tmp/kout/fisheye-tinycnn-224/fisheye-tinycnn-224.log"),
     ROOT / "models/tinycnn_224/metrics.json", ROOT / "models/tinycnn_224/predictions.csv", "#e87ba4", False, True),
    # polar runs log only grid px (history.csv): they appear in the validation grid px panel only
    ("Polar run_1 (v3 A dataset)", K / "fisheye-polar-w1-v3a/history.csv",
     K / "fisheye-polar-w1-v3a/metrics.json", K / "fisheye-polar-w1-v3a/predictions_test.csv", "#008300", True, False),
    ("Polar run_2 (v3 C dataset)", K / "fisheye-polar-w1-v3c/history.csv",
     K / "fisheye-polar-w1-v3c/metrics.json", K / "fisheye-polar-w1-v3c/predictions_test.csv", "#6250d6", True, False),
    ("Polar run_3 (v3 C dataset, width 2)", K / "fisheye-polar-w2-v3c/history.csv",
     K / "fisheye-polar-w2-v3c/metrics.json", K / "fisheye-polar-w2-v3c/predictions_test.csv", "#e34948", True, False),
]
RUNS = [r for r in RUNS if r[1].exists()]
PAT = re.compile(r"\[(\d+)/\d+\] train=([\d.]+) val_norm=([\d.]+) \| MAE (?:px ([\d.]+) \| )?(.*?) \((\d+)s\)")
INK, INK2, GRID = "#1b1b1a", "#5f5e5a", "#e6e5e1"


def parse(path):
    if path.suffix == ".csv":                       # polar kernels: epoch, train_px, val_px, val_px_median
        h = pd.read_csv(path).rename(columns={"val_px": "val_grid_px"})
        for col in ("train_loss", "val_huber", "k1", "k2", "fx"):
            h[col] = np.nan
        return h
    rows = []
    for m in PAT.finditer(path.read_text(encoding="utf-8")):
        r = {"epoch": int(m[1]), "train_loss": float(m[2]), "val_huber": float(m[3]),
             "val_grid_px": float(m[4]) if m[4] else np.nan, "sec": int(m[6])}
        r.update({k: float(v) for k, v in re.findall(r"(\w+):([\d.]+)", m[5])})
        rows.append(r)
    return pd.DataFrame(rows).drop_duplicates("epoch", keep="last")


def load():
    out = []
    for name, log, mj, pr, color, grid, v1 in RUNS:
        df = parse(log)
        if log.suffix != ".csv":
            df.to_csv(log.with_name("history_from_log.csv"), index=False)
        p = pd.read_csv(pr)
        P, T = (torch.tensor(p[[f"{s}_{c}" for c in C]].values) for s in ("pred", "true"))
        base = {"val_grid_px": grid_px(T.mean(0, keepdim=True).expand_as(T).clone(), T).mean().item()}
        base.update({c: float((T[:, i] - T[:, i].mean()).abs().mean()) for i, c in enumerate(C)})
        out.append(dict(name=name, df=df, color=color, grid=grid, v1=v1, met=json.loads(mj.read_text()),
                        base=base, test_px=grid_px(P, T).mean().item()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "dino_vs_tiny_training_curves.png")
    a = ap.parse_args()
    runs = load()
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    minor = matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if round(v, 3) in (0.2, 0.3, 0.5, 2, 3, 5, 20, 30, 50) else "")
    # column, title, log scale, no-model line, which runs (grid / original / all)
    panels = [("train_loss", "Training loss, grid-loss runs (grid px / 10 + 0.3 x Huber), log scale", True, False, "grid"),
              ("train_loss", "Training loss, original-loss run (Huber on z-scored labels)", False, False, "original"),
              ("val_grid_px", "Validation grid pixel error (px), log scale", True, True, "all"),
              ("val_huber", "Validation Huber on z-scored labels", False, False, "all"),
              ("k1", "Validation k1 mean absolute error", False, True, "all"),
              ("k2", "Validation k2 mean absolute error", False, True, "all"),
              ("fx", "Validation fx mean absolute error (px), log scale", True, True, "all")]
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(3, 6)
    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 0:3], gs[1, 3:6], gs[2, 0:3], gs[2, 3:6]]
    order = [0, 1, 2, 3, 4, 5, 6]
    axes = [fig.add_subplot(slots[i]) for i in order]
    for ax, (col, title, log, ref, which) in zip(axes, panels):
        drawn = set()
        for r in runs:
            if (which == "grid" and not r["grid"]) or (which == "original" and r["grid"]):
                continue
            df = r["df"]
            if df[col].isna().all() and (col != "val_grid_px" or r["grid"]):   # metric not logged by this run
                continue
            if col == "val_grid_px" and not r["grid"]:          # no per-epoch grid px: final test value only
                ax.plot([r["met"]["best_epoch"]], [r["test_px"]], "o", ms=9, mfc="white", mec=r["color"], mew=2.5, zorder=3)
                ax.annotate("test only", (r["met"]["best_epoch"], r["test_px"]), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=9, color=INK2)
            else:
                ax.plot(df.epoch, df[col], color=r["color"], lw=2, solid_capstyle="round")
                if col == "val_grid_px":
                    b = df.loc[df.epoch == r["met"]["best_epoch"]]
                    ax.plot(b.epoch, b[col], "o", ms=8, color=r["color"], mec="white", mew=2, zorder=3)
            key = round(r["base"][col], 6) if ref else None     # runs sharing a test set share one line
            if ref and key not in drawn:
                ax.axhline(r["base"][col], color="#2a78d6" if r["v1"] else r["color"], lw=1.2, ls=(0, (4, 3)), alpha=0.9)
                drawn.add(key)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(fmt)
            ax.yaxis.set_minor_formatter(minor)
        if col == "val_grid_px":
            ax.set_ylim(3.5, 90)
    handles = [plt.Line2D([], [], color=r["color"], lw=2) for r in runs]
    labels = [f"{r['name']}: best epoch {r['met']['best_epoch']} of {len(r['df'])}, test {r['test_px']:.2f} px" for r in runs]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=2, frameon=False, fontsize=10)
    fig.suptitle("DINOv2, Tiny and Polar runs: per-epoch metrics", x=0.01, y=0.997, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.004,
             "Dashed: always predicting the test set's average lens (no model); runs scored on the same test set share one line. "
             "Polar runs log only grid px, so they appear in the grid panel only.\nTinyCNN-224 trained with the original loss: its training loss has its own panel, and its log has no per-epoch "
             "grid px, so the grid panel shows only its final test value (hollow marker).\nTinyCNN-160's log was saved empty, so TinyCNN-224 stands in. "
             "The log prints k1 to 3 decimals, so the DINOv2 run_2 and run_3 k1 curves look flat at about 0.009, on the no-model line.",
             fontsize=9, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.925))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=120)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
