"""
Lens-label EDA: v1 synthetic (true labels of the v1 test set) against the v3 sampler, per v1 problem.

v1 rows come from models/tinyvit_21m/predictions.csv (true_* columns). WoodScape rows are split off by
their fixed fy / fx = 0.755. The v1 image circle follows distort.py (radius 0.97 x distance from the
centre to the nearest frame edge, theta clipped at 90 deg). v3 rows are drawn from sample_lens_v3,
flat photos and panorama squares (150-176 deg across) separately. The street lens (config/calib_street.json, 640 frame) is the target.

Writes out/k_eda/{k_eda.png, curves.png, summary.csv} and prints the table.

Usage
-----
    python k_eda_v1_v3.py --n 20000
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lens_v2 import (sample_lens_v3, edge_stretch, _kb_poly, KB_BOX_V3, PANO_SQUARE_HFOV_DEG,   # noqa: E402
                     EDGE_STRETCH_MAX, FX_CLAMP)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "k_eda"
K = ["k1", "k2", "k3", "k4"]
COL = {"v1 synthetic": "#2a78d6", "v3 flat": "#eb6834", "v3 panorama": "#1baf7a", "WoodScape": "#8a8984"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
T = np.linspace(0.0, np.radians(110.0), 2201)


def curve_stats(k, f, r_rim):
    """Rim angle (curve rising part only, None if the rim is never reached), first fold angle, stretch."""
    g = _kb_poly(T, k)
    fall = np.nonzero(np.diff(g) <= 0)[0]
    end = fall[0] + 1 if len(fall) else len(T)
    fold = np.degrees(T[end - 1]) if len(fall) else np.inf
    reach = r_rim / f
    if reach > g[end - 1]:
        return np.nan, fold, np.nan
    th = float(np.interp(reach, g[:end], T[:end]))
    return np.degrees(th), fold, edge_stretch(k, th)


def v1_rows():
    df = pd.read_csv(ROOT / "models" / "tinyvit_21m" / "predictions.csv")
    df = df[[c for c in df if c.startswith("true_")]].rename(columns=lambda c: c[5:])
    ws = ((df.fx / df.fy - 0.755).abs() < 0.003) & df.fx.between(150, 190) & (df.k3 < 0)
    df["set"] = np.where(ws, "WoodScape", "v1 synthetic")
    rows = []
    for r in df.itertuples():
        k = np.array([r.k1, r.k2, r.k3, r.k4])
        r_rim = 0.97 * min(r.cx, r.cy, 640 - r.cx, 640 - r.cy)
        th_x, fold, st_x = curve_stats(k, r.fx, r_rim)        # horizontal and vertical differ when fx != fy
        th_y, _, st_y = curve_stats(k, r.fy, r_rim)
        # v1 flat source focal = min(H, W) / 2: a 16:9 photo ends at 60.6 deg across, 45 deg up / down
        fill = np.nan
        if r.set == "v1 synthetic":
            ex = r.fx * _kb_poly(np.radians(60.6), k)
            ey = r.fy * _kb_poly(np.radians(45.0), k)
            fill = min(1.0, min(ex, r_rim) * min(ey, r_rim) / r_rim ** 2)
        rows.append(dict(set=r.set, fill=fill, k1=r.k1, k2=r.k2, k3=r.k3, k4=r.k4, fx=r.fx, fy=r.fy, cx=r.cx, cy=r.cy,
                         r_rim=r_rim, rim_deg=np.nanmax([th_x, th_y]) if not (np.isnan(th_x) and np.isnan(th_y)) else np.nan,
                         rim_x=th_x, rim_y=th_y, fold_deg=fold, stretch=np.nanmax([st_x, st_y, -1]) if not (np.isnan(st_x) and np.isnan(st_y)) else np.nan))
    return pd.DataFrame(rows)


def v3_rows(n, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for hfov, name in ((None, "v3 flat"), (PANO_SQUARE_HFOV_DEG, "v3 panorama")):
        for _ in range(n):
            L = sample_lens_v3(rng, "flat", hfov_deg=hfov) if hfov else sample_lens_v3(rng, "flat")
            p = L.params
            k = np.array([p.k1, p.k2, p.k3, p.k4])
            th, fold, st = curve_stats(k, p.fx, L.r_rim)
            rows.append(dict(set=name, fill=1.0, k1=p.k1, k2=p.k2, k3=p.k3, k4=p.k4, fx=p.fx, fy=p.fy, cx=p.cx, cy=p.cy,
                             r_rim=L.r_rim, rim_deg=th, rim_x=th, rim_y=th, fold_deg=fold, stretch=st))
    return pd.DataFrame(rows)


def street_lens():
    c = json.loads((ROOT / "config" / "calib_street.json").read_text())["calibration"]
    d = c["domain_640"]
    k = np.array([c["k1"], c["k2"], c["k3"], c["k4"]])
    return k, d["fx"], c["half_angle_at_rim_deg"]


def street_match(df, k_s, f_s, rim_s, zooms=np.linspace(0.6, 1.6, 41)):
    """Smallest max radius gap (px) to the street lens over the street's own circle, allowing the
    undistorted-view zoom that keeps lines straight (tan theta' = c tan theta)."""
    th = np.linspace(0.0, np.radians(rim_s), 120)
    r_s = f_s * _kb_poly(th, k_s)
    thp = np.arctan(zooms[None, :, None] * np.tan(th)[None, None, :])     # (1, Z, Θ)
    t2 = thp * thp
    out = []
    for i in range(0, len(df), 2000):                                     # chunks keep memory small
        kk = df[K].to_numpy()[i:i + 2000, None, None, :]
        f = df.fx.to_numpy()[i:i + 2000, None, None]
        g = thp * (1 + t2 * (kk[..., 0] + t2 * (kk[..., 1] + t2 * (kk[..., 2] + t2 * kk[..., 3]))))
        out.append(np.abs(f * g - r_s[None, None, :]).max(-1).min(1))     # (N, Z) -> N
    return np.concatenate(out)


def summary(df, match):
    out = []
    for s, g in df.groupby("set", sort=False):
        m = match[df.set == s]
        no_rim = g.rim_deg.isna()
        out.append({
            "set": s, "n": len(g),
            "k1 range": f"{g.k1.min():+.3f}..{g.k1.max():+.3f}",
            "k2 range": f"{g.k2.min():+.3f}..{g.k2.max():+.3f}",
            "k3 range": f"{g.k3.min():+.3f}..{g.k3.max():+.3f}",
            "k4 range": f"{g.k4.min():+.4f}..{g.k4.max():+.4f}",
            "fold before 90 deg %": 100 * (g.fold_deg < 90).mean(),
            "fold inside circle %": 100 * ((g.fold_deg < g.rim_deg.fillna(90)) | no_rim & (g.fold_deg < 90)).mean(),
            "rim past 90 deg (black ring) %": 100 * (no_rim | (g.rim_deg > 90) & g.set.str.startswith("v1")).mean(),
            "fx != fy %": 100 * ((g.fx - g.fy).abs() > 1).mean(),
            "fx outside 110..320 %": 100 * ((g.fx < FX_CLAMP[0]) | (g.fx > FX_CLAMP[1])).mean(),
            "edge stretch > 1.5 %": 100 * (g.stretch > EDGE_STRETCH_MAX).mean(),
            "rim deg median": g.rim_deg.median(),
            "content share of circle median %": 100 * g.fill.median(),
            "street gap best px": m.min(),
            "street gap <= 3 px %": 100 * (m <= 3).mean(),
        })
    return pd.DataFrame(out)


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def plots(df, k_s, f_s):
    sets = [s for s in COL if s in set(df.set)]
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), facecolor="#fcfcfb")
    panels = [("k1", "k1"), ("k2", "k2"), ("k3", "k3"), ("k4", "k4"), ("fx", "fx (px, 640 frame)"),
              ("fyfx", "fy / fx"), ("rim_deg", "half-angle at the rim (deg)"), ("stretch", "edge stretch at the rim")]
    df = df.assign(fyfx=df.fy / df.fx)
    for ax, (c, t) in zip(axes.flat, panels):
        vals = df[c].replace([np.inf, -np.inf], np.nan).dropna()
        bins = np.linspace(vals.quantile(0.001), vals.quantile(0.999), 50)
        if bins[0] == bins[-1]:
            bins = np.linspace(bins[0] - 0.5, bins[0] + 0.5, 50)
        for s in sets:
            v = df.loc[df.set == s, c].replace([np.inf, -np.inf], np.nan).dropna()
            ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=COL[s], label=s)
        if c in KB_BOX_V3:
            ax.axvspan(*KB_BOX_V3[c], color="#eb6834", alpha=0.08, lw=0)
        if c == "stretch":
            ax.axvline(EDGE_STRETCH_MAX, color=INK2, ls=":", lw=1)
        if c == "fx":
            for x in FX_CLAMP:
                ax.axvline(x, color=INK2, ls=":", lw=1)
        style(ax, t)
        ax.set_yticks([])
    street = dict(k1=k_s[0], k2=k_s[1], k3=k_s[2], k4=k_s[3], fx=f_s, fyfx=1.0)
    for ax, (c, _) in zip(axes.flat, panels):
        if c in street:
            ax.axvline(street[c], color=INK, ls="--", lw=1.2, label="street lens")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Lens labels: v1 synthetic vs v3 sampler (density; shaded = v3 k box, dotted = v3 limits)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "k_eda.png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    # radius curves in pixels, 150 random lenses per set, up to each lens's own rim
    fig, axes = plt.subplots(1, len(sets), figsize=(4.4 * len(sets), 4.2), facecolor="#fcfcfb", sharey=True)
    th_s = np.linspace(0, np.radians(85.8), 200)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, sets):
        g = df[df.set == s]
        for r in g.iloc[rng.choice(len(g), min(150, len(g)), replace=False)].itertuples():
            k = np.array([r.k1, r.k2, r.k3, r.k4])
            t = np.radians(np.linspace(0, 110, 300))
            rr = r.fx * _kb_poly(t, k)
            ax.plot(np.degrees(t), rr, color=COL[s], lw=0.6, alpha=0.35)
        ax.plot(np.degrees(th_s), f_s * _kb_poly(th_s, k_s), color=INK, lw=2, ls="--", label="street lens")
        ax.axhline(320, color=INK2, ls=":", lw=1)
        ax.set_ylim(0, 450)
        ax.set_xlim(0, 110)
        style(ax, f"{s}: radius (px) vs angle (deg)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="v3 draws per source")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([v1_rows(), v3_rows(a.n, a.seed)], ignore_index=True)
    k_s, f_s, rim_s = street_lens()
    match = street_match(df, k_s, f_s, rim_s)
    tab = summary(df, match)
    tab.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.set_index("set").T.to_string(float_format=lambda x: f"{x:.2f}"))
    plots(df, k_s, f_s)
    print(f"[OK] {OUT}")


if __name__ == "__main__":
    main()
