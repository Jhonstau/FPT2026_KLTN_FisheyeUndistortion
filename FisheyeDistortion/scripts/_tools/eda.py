"""
EDA + preprocessing stats for the assembled fisheye dataset.

Reads dataset/train|val|test/labels.csv and produces:
  - Label distribution plots (histograms + KDE for each of the 8 params)
  - Per-source breakdown (count + param statistics)
  - Split size summary
  - Normalization constants (mean + std per param) saved to dataset/norm_stats.json
  - A random 4x4 image grid for visual sanity check

Usage
-----
    python eda.py
"""

import json
import random
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SPLITS      = ["train", "val", "test"]
LABEL_COLS  = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
OUT_DIR     = Path(__file__).resolve().parents[2] / "dataset" / "eda"


def load_all_labels(dataset_dir: Path) -> pd.DataFrame:
    dfs = []
    for split in SPLITS:
        p = dataset_dir / split / "labels.csv"
        if p.exists():
            df       = pd.read_csv(p)
            df["split"] = split
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def plot_label_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.flatten()
    for i, col in enumerate(LABEL_COLS):
        ax = axes[i]
        for source, grp in df.groupby("source"):
            sns.kdeplot(grp[col], ax=ax, label=source, fill=True, alpha=0.3)
        ax.set_title(col)
        ax.legend(fontsize=7)
    fig.suptitle("Label distributions by source")
    fig.tight_layout()
    fig.savefig(out_dir / "label_distributions.png", dpi=120)
    plt.close(fig)
    print("[OK] label_distributions.png")


def plot_split_sizes(df: pd.DataFrame, out_dir: Path) -> None:
    counts = df.groupby(["split", "source"]).size().reset_index(name="count")
    fig, ax = plt.subplots(figsize=(8, 4))
    pivot = counts.pivot(index="split", columns="source", values="count").fillna(0)
    pivot.plot(kind="bar", stacked=True, ax=ax, colormap="tab10")
    ax.set_title("Images per split / source")
    ax.set_xlabel("")
    ax.legend(title="source")
    fig.tight_layout()
    fig.savefig(out_dir / "split_sizes.png", dpi=120)
    plt.close(fig)
    print("[OK] split_sizes.png")


def plot_param_correlations(df: pd.DataFrame, out_dir: Path) -> None:
    sample = df[LABEL_COLS].sample(min(5000, len(df)), random_state=0)
    corr   = sample.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, vmin=-1, vmax=1)
    ax.set_title("Label correlation matrix (sample)")
    fig.tight_layout()
    fig.savefig(out_dir / "label_correlations.png", dpi=120)
    plt.close(fig)
    print("[OK] label_correlations.png")


def plot_sample_grid(dataset_dir: Path, out_dir: Path, n: int = 16) -> None:
    train_img_dir = dataset_dir / "train" / "images"
    paths = list(train_img_dir.glob("*.jpg"))
    if not paths:
        return
    chosen = random.sample(paths, min(n, len(paths)))
    side   = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(side, side, figsize=(side * 2, side * 2))
    for ax, path in zip(axes.flatten(), chosen):
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.axis("off")
    for ax in axes.flatten()[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Random training samples")
    fig.tight_layout()
    fig.savefig(out_dir / "sample_grid.png", dpi=100)
    plt.close(fig)
    print("[OK] sample_grid.png")


def compute_norm_stats(df: pd.DataFrame, dataset_dir: Path) -> None:
    train_df = df[df["split"] == "train"]
    stats = {}
    for col in LABEL_COLS:
        stats[col] = {
            "mean": float(train_df[col].mean()),
            "std":  float(train_df[col].std()),
            "min":  float(train_df[col].min()),
            "max":  float(train_df[col].max()),
        }
    out_path = dataset_dir / "norm_stats.json"
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[OK] norm_stats.json  (use train split mean/std to normalise labels)")


def print_summary(df: pd.DataFrame) -> None:
    print("\n-- Dataset summary --")
    print(df.groupby(["split", "source"]).size().to_string())
    print(f"\nTotal images: {len(df)}")
    print("\n-- Label statistics (train) --")
    print(df[df["split"] == "train"][LABEL_COLS].describe().round(4).to_string())


def main():
    root        = Path(__file__).resolve().parents[2]
    dataset_dir = root / "dataset"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_all_labels(dataset_dir)
    if df.empty:
        print("[!] No labels found. Run organize.py first.")
        sys.exit(1)

    print_summary(df)
    plot_label_distributions(df, OUT_DIR)
    plot_split_sizes(df, OUT_DIR)
    plot_param_correlations(df, OUT_DIR)
    plot_sample_grid(dataset_dir, OUT_DIR)
    compute_norm_stats(df, dataset_dir)

    print(f"\n[OK] All EDA outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
