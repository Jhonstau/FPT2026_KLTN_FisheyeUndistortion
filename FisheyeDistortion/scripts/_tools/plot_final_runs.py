"""
Training curves of the two shortlisted models: TinyViT-21M run_3 and Polar run_5 (both v3 D dataset).

  out/final_runs_training_curves.png
    (a) validation grid px per epoch, both runs
    (b) Polar run_5: training vs validation grid px (training on augmented images)
    (c) TinyViT-21M run_3: training vs validation loss (grid px / 10 + 0.3 Huber on z-scored parameters;
        training on augmented images)
Also prints cost: parameters, multiply-accumulates and CPU latency (this machine, batch 1, fp32).

Usage
-----
    python scripts/_tools/plot_final_runs.py
"""

import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import model_polar as mp  # noqa: E402

K = ROOT / "models" / "kout"
BLUE, GREEN, INK, INK2, GRID = "#2a78d6", "#1baf7a", "#1b1b1a", "#5f5e5a", "#e6e5e0"


def tinyvit_history():
    log = (K / "fisheye-tinyvit-21m-v3-d" / "fisheye-tinyvit-21m-v3-d.log").read_text(encoding="utf-8")
    rows = re.findall(r"\[(\d+)/\d+\] train=([\d.]+) val_norm=([\d.]+) \| MAE px ([\d.]+)", log)
    return pd.DataFrame([(int(e), float(t), float(v), float(p)) for e, t, v, p in rows],
                        columns=["epoch", "train_loss", "val_loss", "val_px"])


def cost():
    out = {}
    tv = timm.create_model("tiny_vit_21m_224.dist_in22k_ft_in1k", pretrained=False, num_classes=8).eval()
    pol = mp.load(K / "fisheye-polar-w1-v3d" / "best.pt")
    for name, m, x in (("TinyViT-21M run_3", tv, torch.randn(1, 3, 224, 224)),
                       ("Polar run_5", pol, torch.randn(1, 1, mp.N_ANG, mp.N_RAD))):
        with torch.no_grad():
            fc = FlopCounterMode(display=False)
            with fc:
                m(x)
            for _ in range(5):
                m(x)
            t0 = time.perf_counter()
            for _ in range(30):
                m(x)
            ms = (time.perf_counter() - t0) / 30 * 1000
        out[name] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                     "GMAC": fc.get_total_flops() / 2e9, "cpu_ms": ms}
    return out


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("Epoch", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)


def main():
    tv = tinyvit_history()
    po = pd.read_csv(K / "fisheye-polar-w1-v3d" / "history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)

    ax = axes[0]
    ax.plot(tv.epoch, tv.val_px, color=BLUE, lw=2, label="TinyViT-21M run_3")
    ax.plot(po.epoch, po.val_px, color=GREEN, lw=2, label="Polar run_5")
    ax.set_ylim(4, 8)
    end_label(ax, tv.epoch.iloc[-1], tv.val_px.iloc[-1], "TinyViT-21M run_3")
    end_label(ax, po.epoch.iloc[-1], po.val_px.iloc[-1], "Polar run_5")
    ax.set_xlim(0, 185)
    ax.legend(frameon=False, loc="upper right")
    style(ax, "(a) Validation grid error", "Mean grid error (pixels)")

    ax = axes[1]
    ax.plot(po.epoch, po.train_px, color=GREEN, lw=2, ls="--", label="Training (augmented)")
    ax.plot(po.epoch, po.val_px, color=GREEN, lw=2, label="Validation")
    ax.set_ylim(3, 8)
    ax.set_xlim(0, 175)
    end_label(ax, po.epoch.iloc[-1], po.train_px.iloc[-1], "Training")
    end_label(ax, po.epoch.iloc[-1], po.val_px.iloc[-1], "Validation")
    ax.legend(frameon=False, loc="upper right")
    style(ax, "(b) Polar run_5: training vs validation", "Mean grid error (pixels)")

    ax = axes[2]
    ax.plot(tv.epoch, tv.train_loss, color=BLUE, lw=2, ls="--", label="Training (augmented)")
    ax.plot(tv.epoch, tv.val_loss, color=BLUE, lw=2, label="Validation")
    ax.set_ylim(0, 1.2)
    ax.set_xlim(0, 58)
    end_label(ax, tv.epoch.iloc[-1], tv.train_loss.iloc[-1], "Training")
    end_label(ax, tv.epoch.iloc[-1], tv.val_loss.iloc[-1], "Validation")
    ax.legend(frameon=False, loc="upper right")
    style(ax, "(c) TinyViT-21M run_3: training vs validation", "Loss (grid px / 10 + 0.3 Huber)")

    out = ROOT / "out" / "final_runs_training_curves.png"
    fig.savefig(out, dpi=160, facecolor="white")
    print("wrote", out)
    pd.concat({"TinyViT-21M run_3": tv.iloc[[0, 9, 19, 29, 39, 49]].set_index("epoch"),
               "Polar run_5": po.iloc[[0, 29, 59, 89, 119, 149]].set_index("epoch")}).to_csv(
        ROOT / "out" / "final_runs_history_excerpt.csv")
    for k, v in cost().items():
        print(k, {a: round(b, 3) for a, b in v.items()})


if __name__ == "__main__":
    main()
