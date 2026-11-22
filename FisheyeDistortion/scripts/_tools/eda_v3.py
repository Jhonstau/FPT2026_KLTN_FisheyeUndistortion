"""
Pre-generation EDA for the v3 dataset: what the 50,000 labels and images will look like, before the
Kaggle run. Uses the generator's own code (LensBank, LOOK, SynthConfig, split_of).

  Labels  : N simulated label rows (half flat, half panorama square) drawn exactly like gen_v3, without
            rendering. Marginals, correlation heatmap, 2-D density heatmaps of k pairs, fx vs rim angle.
  Learnability : pixels each k term moves the rim (k_i term at the rim angle x fx); share below 1 pixel.
  Ambiguity : nearest lens by curve (radius in pixels, 0-70 deg) vs its distance in z-scored labels.
  Images  : a rendered sample (gen_v3 output folder) against the street frames (media/street_ref):
            brightness, saturation, sharpness, black share inside the circle.
  Splits  : source scenes and expected samples per split.

Writes out/v3_eda/*.png and summary.txt.

Usage
-----
    python eda_v3.py --n 50000 --sample ../../out/v3_eda_sample
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lens_v2 import (LensBank, KB_BOX_V3, FLAT_HFOV_DEG, PANO_SQUARE_HFOV_DEG, _kb_poly,   # noqa: E402
                     edge_stretch, line_bow)
from synth_v3 import SynthConfig, look_augment                                           # noqa: E402
from gen_v3 import split_of, list_images, SPLITS                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "v3_eda"
K = ["k1", "k2", "k3", "k4"]
COL = {"flat": "#eb6834", "pano_square": "#1baf7a"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
STREET = dict(k1=0.19703, k2=-0.05771, k3=0.0, k4=0.0, fx=143.5, rim=85.8)


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.set_axisbelow(True)


def simulate_labels(n, seed):
    """Label rows as gen_v3 would write them (lens, rim, view, look), without rendering."""
    rng = np.random.default_rng(seed)
    cfg = SynthConfig()
    banks = {"flat": LensBank(rng, FLAT_HFOV_DEG, pool=max(200_000, 4 * n)),
             "pano_square": LensBank(rng, PANO_SQUARE_HFOV_DEG, pool=max(200_000, 4 * n))}
    dummy = np.full((48, 48, 3), 128, np.uint8)
    rows = []
    for i in range(n):
        kind = "flat" if rng.random() < cfg.mix_flat else "pano_square"
        L = banks[kind].draw(rng)
        p = L.params
        th = L.theta_max
        _, look = look_augment(dummy, rng, 24, 24, 24)
        rows.append(dict(kind=kind, k1=p.k1, k2=p.k2, k3=p.k3, k4=p.k4, fx=p.fx, rim_deg=np.degrees(th),
                         r_rim=L.r_rim, hfov_deg=2 * np.degrees(L.flat_half_fov),
                         stretch=edge_stretch((p.k1, p.k2, p.k3, p.k4), th),
                         bow=line_bow((p.k1, p.k2, p.k3, p.k4), p.fx, np.degrees(th)),
                         roll_deg=rng.uniform(*cfg.roll_deg),
                         pitch_deg=rng.uniform(*(cfg.flat_pitch_deg if kind == "flat" else cfg.pano_pitch_deg)),
                         flip=int(rng.random() < cfg.flip_p),
                         **{f"px_k{j + 1}": abs(getattr(p, f"k{j + 1}")) * th ** (2 * j + 3) * p.fx for j in range(4)},
                         **look))
    return pd.DataFrame(rows)


def plot_marginals(df):
    cols = K + ["fx", "rim_deg", "bow", "hfov_deg"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), facecolor=SURF)
    for ax, c in zip(axes.flat, cols):
        lo, hi = df[c].quantile(0.0005), df[c].quantile(0.9995)
        for kind, g in df.groupby("kind"):
            ax.hist(g[c], bins=40, range=(lo, hi), histtype="step", lw=2, color=COL[kind], label=kind)
        if c in STREET or c in ("rim_deg", "bow"):
            x = {"rim_deg": STREET["rim"], "bow": 42.7}.get(c, STREET.get(c))
            ax.axvline(x, color=INK, ls="--", lw=1.2, label="street lens")
        style(ax, c)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Labels per source (counts); dashed = street lens (its k1 is one member of a zoom family)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "1_marginals.png", dpi=120, facecolor=SURF)
    plt.close(fig)


def plot_corr(df):
    cols = K + ["fx", "rim_deg", "r_rim", "hfov_deg", "stretch"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), facecolor=SURF)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])
    for ax, (kind, g) in zip(axes, df.groupby("kind")):
        c = g[cols].corr().to_numpy()
        ax.imshow(c, cmap=cmap, vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
        ax.set_yticks(range(len(cols)), cols)
        for i in range(len(cols)):
            for j in range(len(cols)):
                ax.text(j, i, f"{c[i, j]:+.2f}", ha="center", va="center", fontsize=7, color=INK)
        style(ax, f"{kind}: correlation (blue negative, orange positive)")
    fig.tight_layout()
    fig.savefig(OUT / "2_correlation.png", dpi=120, facecolor=SURF)
    plt.close(fig)


def plot_pairs(df):
    pairs = [("k1", "k2"), ("k1", "k3"), ("k1", "k4"), ("k2", "k3"), ("k2", "k4"), ("k3", "k4"),
             ("fx", "rim_deg"), ("rim_deg", "stretch")]
    for kind, g in df.groupby("kind"):
        fig, axes = plt.subplots(2, 4, figsize=(17, 8), facecolor=SURF)
        for ax, (a, b) in zip(axes.flat, pairs):
            ra = KB_BOX_V3.get(a, (g[a].min(), g[a].max()))
            rb = KB_BOX_V3.get(b, (g[b].min(), g[b].max()))
            h, xe, ye = np.histogram2d(g[a], g[b], bins=30, range=[ra, rb])
            ax.imshow(h.T, origin="lower", aspect="auto", cmap="Blues", extent=[xe[0], xe[-1], ye[0], ye[-1]])
            empty = (h == 0).mean()
            if a == "fx":
                ax.plot(STREET["fx"], STREET["rim"], "x", color=INK, ms=8)
            style(ax, f"{a} vs {b}  (empty cells {100 * empty:.0f}%)")
            ax.set_xlabel(a, fontsize=8, color=INK2)
            ax.set_ylabel(b, fontsize=8, color=INK2)
        fig.suptitle(f"{kind}: 2-D density (darker = more samples); empty cells = combinations never generated",
                     color=INK, fontsize=12, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(OUT / f"3_pairs_{kind}.png", dpi=120, facecolor=SURF)
        plt.close(fig)


def plot_visibility(df):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), facecolor=SURF)
    out = {}
    for ax, j in zip(axes, range(1, 5)):
        c = f"px_k{j}"
        for kind, g in df.groupby("kind"):
            v = np.log10(np.maximum(g[c], 1e-3))
            ax.hist(v, bins=50, range=(-3, 3), histtype="step", lw=2, color=COL[kind], label=kind)
            out[(kind, c)] = (g[c] < 1).mean()
        ax.axvline(0, color=INK, ls=":", lw=1)
        style(ax, f"k{j} term: pixels it moves the rim (log10; dotted = 1 px)")
        ax.set_yticks([])
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "4_visibility.png", dpi=120, facecolor=SURF)
    plt.close(fig)
    return out


def ambiguity(df, n=4000, seed=0):
    """For n lenses: the lens with the closest radius curve (0-70 deg, pixels) and how far apart their
    z-scored labels (k1..k4, fx) are. Same picture with very different labels = the label cannot be read."""
    g = df.sample(n, random_state=seed)
    th = np.radians(np.linspace(1, 70, 60))
    k = g[K].to_numpy()
    r = g.fx.to_numpy()[:, None] * _kb_poly(th[None, :], (k[:, 0:1], k[:, 1:2], k[:, 2:3], k[:, 3:4]))
    z = ((g[K + ["fx"]] - df[K + ["fx"]].mean()) / df[K + ["fx"]].std()).to_numpy()
    best_px, zdist = np.empty(n), np.empty(n)
    for i in range(n):
        d = np.abs(r - r[i]).max(1)
        d[i] = np.inf
        j = int(np.argmin(d))
        best_px[i], zdist[i] = d[j], np.linalg.norm(z[i, :4] - z[j, :4])
    fig, ax = plt.subplots(figsize=(7, 5), facecolor=SURF)
    ax.scatter(best_px, zdist, s=4, alpha=0.4, color="#2a78d6")
    ax.set_xscale("log")
    ax.axvline(1, color=INK, ls=":", lw=1)
    style(ax, "closest curve (max px gap, 0-70 deg) vs k1-k4 distance (z units)")
    ax.set_xlabel("pixel gap to the most similar lens", fontsize=8, color=INK2)
    ax.set_ylabel("k1-k4 distance between them (z)", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "5_ambiguity.png", dpi=120, facecolor=SURF)
    plt.close(fig)
    near = best_px < 1
    return near.mean(), (near & (zdist > 1)).mean()


def image_stats(folder):
    """Brightness, saturation, sharpness and black share inside the circle, per image."""
    rows = []
    for split in ("train", "val", "test"):
        f = folder / split / "labels.csv"
        if not f.exists():
            continue
        for r in pd.read_csv(f).itertuples():
            img = cv2.imread(str(folder / split / "images" / r.filename))
            rows.append(dict(set=r.kind, **one_image(img, r.cx, r.cy, r.r_rim * 0.95)))
    return rows


def one_image(img, cx, cy, rad):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad ** 2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return dict(brightness=float(hsv[..., 2][m].mean()), saturation=float(hsv[..., 1][m].mean()),
                sharpness=float(lap[m].var()), black_inside=float((img[m].max(axis=1) < 8).mean()))


def street_stats():
    rows = []
    for f in sorted((ROOT / "media" / "street_ref").glob("*.jpg")):
        img = cv2.imread(str(f))
        s = 640 / img.shape[1]
        img = cv2.resize(img, (640, 640)) if img.shape[:2] != (640, 640) else img
        rows.append(dict(set="street", **one_image(img, 320, 320, 247 * 0.95)))
    return rows


def plot_images(rows):
    df = pd.DataFrame(rows)
    cols = ["brightness", "saturation", "sharpness", "black_inside"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), facecolor=SURF)
    colors = dict(COL, street=INK)
    for ax, c in zip(axes, cols):
        v = df[c] if c != "sharpness" else np.log10(df[c] + 1)
        lo, hi = v.min(), v.max()
        for s, g in df.groupby("set"):
            gv = g[c] if c != "sharpness" else np.log10(g[c] + 1)
            if s == "street":
                for x in gv:
                    ax.axvline(x, color=INK, lw=1, alpha=0.6)
            else:
                ax.hist(gv, bins=30, range=(lo, hi), histtype="step", lw=2, color=colors[s], label=s, density=True)
        style(ax, c + (" (log10 Laplacian variance)" if c == "sharpness" else "") + "; black lines = street frames")
        ax.set_yticks([])
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "6_images_vs_street.png", dpi=120, facecolor=SURF)
    plt.close(fig)
    return df.groupby("set")[cols].median()


def splits(n):
    media = ROOT / "media"
    out = {}
    for name, kind, dirs in (("flat (local sample; Kaggle has ~24k)", "flat", [media / "flat_dl" / "flat_samples"]),
                             ("panorama", "pano", [media / "pano_dl", media / "pano_acg", media / "pano_jour"])):
        files = [f for d in dirs for f in list_images(d) if not f.stem.endswith("_mask")]
        cnt = {s: sum(split_of(f, kind) == s for f in files) for s, _ in SPLITS[kind]}
        out[name] = cnt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--sample", type=Path, default=ROOT / "out" / "v3_eda_sample")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = simulate_labels(a.n, a.seed)
    df.to_csv(OUT / "simulated_labels.csv", index=False)
    plot_marginals(df)
    plot_corr(df)
    plot_pairs(df)
    vis = plot_visibility(df)
    near, amb = ambiguity(df)
    lines = [f"simulated labels: {len(df)} ({df.kind.value_counts().to_dict()})", ""]
    for kind, g in df.groupby("kind"):
        lines.append(f"[{kind}] rim {g.rim_deg.min():.1f}-{g.rim_deg.max():.1f} (median {g.rim_deg.median():.1f}) deg, "
                     f"fx {g.fx.min():.0f}-{g.fx.max():.0f}, r_rim {g.r_rim.min():.0f}-{g.r_rim.max():.0f}, "
                     f"stretch max {g.stretch.max():.2f}, rim >= 84 deg {100 * (g.rim_deg >= 84).mean():.1f}%")
        lines.append(f"   line bow at half radius: p10 {g.bow.quantile(0.1):.0f}% median {g.bow.median():.0f}% "
                     f"p90 {g.bow.quantile(0.9):.0f}%, at or above the street camera (42.7%) {100 * (g.bow >= 42.7).mean():.0f}%")
        for c in K:
            lo, hi = KB_BOX_V3[c]
            h, _ = np.histogram(g[c], 10, (lo, hi))
            lines.append(f"   {c} share per tenth %: {np.round(100 * h / h.sum(), 1).tolist()}")
        lines.append("   k term moves the rim < 1 px: " + ", ".join(
            f"k{j} {100 * vis[(kind, f'px_k{j}')]:.0f}%" for j in range(1, 5)))
        lines.append("   z-score std (norm_stats): " + ", ".join(f"{c} {g[c].std():.4g}" for c in K + ["fx"]))
    lines.append("")
    lines.append(f"ambiguity: {100 * near:.1f}% of lenses have another lens within 1 px (0-70 deg); "
                 f"{100 * amb:.1f}% have one within 1 px whose k1-k4 differ by more than 1 z")
    if a.sample.exists():
        rows = image_stats(a.sample) + street_stats()
        med = plot_images(rows)
        lines += ["", "image medians (inside the circle):", med.round(3).to_string()]
    lines += ["", "source scenes per split (by file-name hash):"]
    for name, cnt in splits(a.n).items():
        lines.append(f"   {name}: {cnt}")
    pano_train = splits(a.n)["panorama"]["train"]
    lines.append(f"   panorama views per train scene at 35,000 panorama samples: about {35000 * 0.8 / pano_train:.0f}")
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"[OK] {OUT}")


if __name__ == "__main__":
    main()
