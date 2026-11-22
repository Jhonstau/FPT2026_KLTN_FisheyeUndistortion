"""
v2 sample strip - small visual check before generating the full v2 synthetic set.

Writes to --out:
  strip_compare.jpg    rows: target street video | v1 synthetic | WoodScape (v1 label) |
                       v2 panorama -> fisheye | v2 WoodScape re-projected
  strip_undistort.jpg  each v2 sample next to its undistortion with its own label
                       (labels are right only if straight lines come out straight)
  curves.png           radius curves: v1 / WoodScape / WoodScape box / v2, against the
                       street-video estimate band
  samples.csv          label + render settings of every v2 tile

Usage
-----
    python sample_strip_v2.py --pano-dir <dir of equirect jpgs> --v1-dir <dir with labels.csv>
        --video "../../../Street Video 1_rot20ccw.mp4" --out ../../out/v2_samples
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sampler import KBParams
from lens_v2 import sample_lens, sample_ws_box, radius_px, SHAPES, undistort_full
from render_v2 import rotation, fisheye_from_equirect, fisheye_from_fisheye

S = 640
TILE = 300
N_COLS = 6
PANO_W = 2048                       # downscale panoramas: ~1.7x the densest fisheye sampling
WS_THETA_MAX = np.radians(95.0)     # WoodScape lens is 190 deg
TARGET_EST = [(120.0, 0.22), (140.0, -0.02)]   # (fx, k1) from the Hough and plumb-line fits


# ── helpers ──────────────────────────────────────────────────────────────────

def label(img, text, scale=0.5):
    out = img.copy()
    for i, line in enumerate(text.split("|")):
        y = 18 + 18 * i
        cv2.putText(out, line.strip(), (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3,
                    cv2.LINE_AA)
        cv2.putText(out, line.strip(), (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                    1, cv2.LINE_AA)
    return out


def tile(img, text=""):
    t = cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA)
    return label(t, text) if text else t


def row(tiles, name):
    tiles = (tiles + [np.zeros((TILE, TILE, 3), np.uint8)] * N_COLS)[:N_COLS]
    head = np.full((TILE, 150, 3), 32, np.uint8)
    for i, w in enumerate(name.split("|")):
        cv2.putText(head, w, (8, 120 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255),
                    1, cv2.LINE_AA)
    return np.hstack([head] + tiles)


def kb_text(p: KBParams, extra=""):
    return f"fx {p.fx:.0f} fy {p.fy:.0f}|k1 {p.k1:+.3f} k2 {p.k2:+.3f}" + (f"|{extra}" if extra else "")


def undistort_view(img, p: KBParams, theta_rim_deg: float):
    """Whole distorted frame undistorted with the label's own KB params, no rim mask, black background."""
    return undistort_full(img, p, theta_rim_deg, out=S)


def load_v1(v1_dir: Path):
    rows = list(csv.DictReader(open(v1_dir / "labels.csv")))
    out = {}
    for r in rows:
        p = KBParams(*[float(r[c]) for c in KBParams.columns()])
        out.setdefault(r["source"], []).append((cv2.imread(str(v1_dir / r["filename"])), p))
    return out


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pano-dir", required=True)
    ap.add_argument("--v1-dir", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # target street video
    cap = cv2.VideoCapture(args.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tgt = []
    for i in np.linspace(500, n - 500, N_COLS).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        tgt.append(tile(cv2.resize(f, (S, S), interpolation=cv2.INTER_AREA), "rim R 247 px"))

    v1 = load_v1(Path(args.v1_dir))
    v1_syn = [tile(im, kb_text(p) + f"|{src}") for src in ("bdd100k", "kitti")
              for im, p in v1.get(src, [])[:3]]
    ws = v1.get("woodscape", [])
    ws_tiles = [tile(im, kb_text(p)) for im, p in ws[:N_COLS]]

    # v2: panorama -> fisheye
    panos = sorted(Path(args.pano_dir).glob("*.jpg"))
    log = []
    v2p, v2p_und = [], []
    for j, pp in enumerate(rng.permutation(len(panos))[:N_COLS]):
        pano = cv2.imread(str(panos[pp]))
        pano = cv2.resize(pano, (PANO_W, PANO_W // 2), interpolation=cv2.INTER_AREA)
        L = sample_lens(rng)
        yaw, pitch, roll = rng.uniform(-np.pi, np.pi), np.radians(rng.uniform(-5, 20)), \
            np.radians(rng.uniform(-25, 25))
        vig = rng.uniform(0.0, 0.5)
        img, _ = fisheye_from_equirect(pano, L.params, L.theta_max, L.r_rim,
                                       rotation(yaw, pitch, roll), S, vig)
        info = f"{np.degrees(L.theta_max):.0f}deg R{L.r_rim:.0f} roll{np.degrees(roll):+.0f}"
        v2p.append(tile(img, kb_text(L.params, info)))
        v2p_und.append((img, undistort_view(img, L.params, np.degrees(L.theta_max)), panos[pp].stem))
        log.append(dict(kind="pano", source=panos[pp].stem, **L.params.to_dict(),
                        theta_max_deg=np.degrees(L.theta_max), r_rim=L.r_rim,
                        yaw_deg=np.degrees(yaw), pitch_deg=np.degrees(pitch),
                        roll_deg=np.degrees(roll), vignette=vig, fit_err_px=L.fit_err_px,
                        **{f"w_{s}": w for s, w in zip(SHAPES, L.weights)}))
        cv2.imwrite(str(out / f"v2_pano_{j}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # v2: WoodScape re-projected to a new lens
    v2w, v2w_und = [], []
    for j, (src, p_src) in enumerate(ws[:N_COLS]):
        L = sample_lens(rng)
        roll = np.radians(rng.uniform(-25, 25))
        R_rel = rotation(0.0, np.radians(rng.uniform(-5, 5)), roll)
        img, ok = fisheye_from_fisheye(src, p_src, WS_THETA_MAX, L.params, L.theta_max,
                                       L.r_rim, R_rel, S, rng.uniform(0.0, 0.5))
        inside = (np.hypot(*np.mgrid[:S, :S] - S / 2 + 0.5) <= L.r_rim)
        fill = ok.sum() / max(inside.sum(), 1)
        info = f"{np.degrees(L.theta_max):.0f}deg R{L.r_rim:.0f} fill {100 * fill:.0f}%"
        v2w.append(tile(img, kb_text(L.params, info)))
        v2w_und.append((img, undistort_view(img, L.params, np.degrees(L.theta_max)), "woodscape"))
        log.append(dict(kind="woodscape", source=f"ws{j}", **L.params.to_dict(),
                        theta_max_deg=np.degrees(L.theta_max), r_rim=L.r_rim, yaw_deg=0,
                        pitch_deg=0, roll_deg=np.degrees(roll), vignette=0, fit_err_px=L.fit_err_px,
                        **{f"w_{s}": w for s, w in zip(SHAPES, L.weights)}))
        cv2.imwrite(str(out / f"v2_ws_{j}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    strip = np.vstack([
        row(tgt, "TARGET|street video"),
        row(v1_syn, "v1 synthetic|BDD / KITTI"),
        row(ws_tiles, "WoodScape|(v1 label)"),
        row(v2p, "v2 A|panorama|-> fisheye"),
        row(v2w, "v2 B|WoodScape|re-projected"),
    ])
    cv2.imwrite(str(out / "strip_compare.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])

    und_rows = []
    for name, items in (("v2 A|label check", v2p_und), ("v2 B|label check", v2w_und)):
        a = [tile(f, "fisheye") for f, _, _ in items[:3]]
        b = [tile(u, "undistorted 110deg") for _, u, _ in items[:3]]
        und_rows.append(row([x for pair in zip(a, b) for x in pair], name))
    cv2.imwrite(str(out / "strip_undistort.jpg"), np.vstack(und_rows),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    with open(out / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)

    plot_curves(out / "curves.png", v1, rng)
    print(f"[OK] wrote {out}")


def plot_curves(path: Path, v1, rng):
    """Radius (px, 640 frame) vs angle, one panel per sampler, target band in every panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = np.linspace(0, np.radians(110), 300)
    deg = np.degrees(th)

    def curve(p, axis="x"):
        f = p.fx if axis == "x" else p.fy
        r = f * radius_px(p, th)
        fold = np.nonzero(np.diff(r) <= 0)[0]
        if len(fold):
            r[fold[0] + 1:] = np.nan          # stop drawing where the curve turns back
        return r

    v1_syn = [p for src in ("bdd100k", "kitti") for _, p in v1.get(src, [])]
    ws = [p for _, p in v1.get("woodscape", [])]
    panels = [
        ("v1 sampler (fx axis)", "#2a78d6", [curve(p) for p in v1_syn]),
        ("WoodScape calibrations", "#eb6834", [curve(p) for p in ws]),
        ("WoodScape min-max box", "#1baf7a", [curve(sample_ws_box(rng)) for _ in range(60)]),
        ("v2 curve sampler", "#c98500", [curve(sample_lens(rng).params) for _ in range(60)]),
    ]
    tgt = np.array([f * th * (1 + k * th**2) for f, k in TARGET_EST])

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, (name, color, curves) in zip(axes, panels):
        ax.fill_between(deg, tgt.min(0), tgt.max(0), color="#bbbbbb", alpha=0.5, lw=0,
                        label="street video estimate")
        ax.axhline(247, color="#666666", lw=1, ls="--")
        for c in curves:
            ax.plot(deg, c, color=color, lw=1, alpha=0.6)
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_xlabel("angle from optical axis (degrees)")
        ax.set_ylim(0, 420)
        ax.set_xlim(0, 110)
        ax.grid(color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(2, 252, "street video rim 247 px", fontsize=8, color="#444444")
    axes[0].set_ylabel("radius on 640 frame (pixels)")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
