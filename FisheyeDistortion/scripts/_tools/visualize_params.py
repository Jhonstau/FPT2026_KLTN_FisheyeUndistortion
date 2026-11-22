"""
KB distortion visualizer.

Produces two outputs in visualizer/:

  1. param_sweep.png
     Grid showing the effect of sweeping each parameter independently.
     Rows = each of the 8 params.  Cols = [min, 25%, 50%, 75%, max] of its range.
     All other params held at their midpoint.
     Use this to spot which ranges produce rings / incomprehensible images.

  2. random_sample.png
     4x4 grid of images with fully random params drawn from current ranges.
     Use this to judge overall dataset quality.

Usage
-----
    python visualize_params.py [--src ../raw/kitti] [--n_random 16]

After reviewing the outputs, tell Claude the new min/max for any param.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # _tools/
from sampler import KBParams, KB_RANGES, sample_kb_params
from distort import apply_kb_distortion

OUT_SIZE = 640

# midpoint of each range (used when sweeping other params)
MIDPOINTS = {k: (v[0] + v[1]) / 2.0 for k, v in KB_RANGES.items()}


def pick_source_image(src_dir: Path) -> np.ndarray:
    exts = {".jpg", ".jpeg", ".png"}
    paths = [p for p in src_dir.rglob("*") if p.suffix.lower() in exts]
    if not paths:
        raise FileNotFoundError(f"No images found in {src_dir}")
    path = random.choice(paths)
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Could not read {path}")
    print(f"Source image: {path.name}  ({img.shape[1]}x{img.shape[0]})")
    return img


def make_params_at_midpoint(**overrides) -> KBParams:
    center = OUT_SIZE / 2.0
    cx = center + MIDPOINTS["cx_jitter"] * OUT_SIZE
    cy = center + MIDPOINTS["cy_jitter"] * OUT_SIZE
    vals = dict(
        k1=MIDPOINTS["k1"], k2=MIDPOINTS["k2"],
        k3=MIDPOINTS["k3"], k4=MIDPOINTS["k4"],
        fx=MIDPOINTS["fx"], fy=MIDPOINTS["fy"],
        cx=cx, cy=cy,
    )
    vals.update(overrides)
    return KBParams(**vals)


def sweep_value(param: str, frac: float) -> float:
    """Return a value at `frac` (0=min, 1=max) of a param's range."""
    if param in ("cx_jitter", "cy_jitter"):
        lo, hi = KB_RANGES[param]
        jitter = lo + frac * (hi - lo)
        return OUT_SIZE / 2.0 + jitter * OUT_SIZE
    lo, hi = KB_RANGES[param]
    return lo + frac * (hi - lo)


FRACS  = [0.0, 0.25, 0.5, 0.75, 1.0]
FRAC_LABELS = ["min", "25%", "50%", "75%", "max"]

PARAM_DISPLAY = {
    "k1": "k1 (distortion)", "k2": "k2", "k3": "k3", "k4": "k4",
    "fx": "fx (focal x)",    "fy": "fy (focal y)",
    "cx_jitter": "cx (center x jitter)", "cy_jitter": "cy (center y jitter)",
}


def build_param_sweep(src_img: np.ndarray, out_dir: Path) -> None:
    params_list = list(KB_RANGES.keys())  # 8 rows
    n_rows = len(params_list)
    n_cols = len(FRACS)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.8))
    fig.suptitle("Parameter sweep  (each row varies one param, others at midpoint)", fontsize=11)

    for row, param in enumerate(params_list):
        for col, frac in enumerate(FRACS):
            ax = axes[row][col]

            # build param set with this param swept to `frac`
            swept_val = sweep_value(param, frac)
            center = OUT_SIZE / 2.0
            cx_mid = center + MIDPOINTS["cx_jitter"] * OUT_SIZE
            cy_mid = center + MIDPOINTS["cy_jitter"] * OUT_SIZE

            overrides = {}
            if param in ("cx_jitter", "cy_jitter"):
                overrides["cx"] = swept_val if param == "cx_jitter" else cx_mid
                overrides["cy"] = swept_val if param == "cy_jitter" else cy_mid
            else:
                overrides[param] = swept_val

            p = make_params_at_midpoint(**overrides)
            distorted, _ = apply_kb_distortion(src_img, p, OUT_SIZE)
            rgb = cv2.cvtColor(distorted, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.axis("off")

            raw_val = swept_val if param not in ("cx_jitter", "cy_jitter") else \
                      (swept_val - center) / OUT_SIZE
            if col == 0:
                ax.set_ylabel(PARAM_DISPLAY[param], fontsize=7, rotation=90, labelpad=4)
            ax.set_title(f"{FRAC_LABELS[col]}\n{raw_val:.3f}", fontsize=6.5)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / "param_sweep.png"
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] param_sweep.png -> {out_path}")


def build_random_sample(src_dir: Path, out_dir: Path, n: int = 16) -> None:
    exts = {".jpg", ".jpeg", ".png"}
    paths = [p for p in src_dir.rglob("*") if p.suffix.lower() in exts]
    chosen = random.sample(paths, min(n, len(paths)))

    rng  = np.random.default_rng(99)
    side = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(side, side, figsize=(side * 2.5, side * 2.8))
    fig.suptitle("Random samples with random KB params", fontsize=11)

    for i, ax in enumerate(axes.flatten()):
        if i >= len(chosen):
            ax.axis("off")
            continue
        src_img = cv2.imread(str(chosen[i]))
        if src_img is None:
            ax.axis("off")
            continue
        p = sample_kb_params(OUT_SIZE, rng)
        distorted, _ = apply_kb_distortion(src_img, p, OUT_SIZE)
        rgb = cv2.cvtColor(distorted, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(
            f"k1={p.k1:.2f} k2={p.k2:.2f}\nfx={p.fx:.0f} fy={p.fy:.0f}",
            fontsize=5.5,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = out_dir / "random_sample.png"
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] random_sample.png -> {out_path}")


def print_current_ranges() -> None:
    print("\nCurrent KB_RANGES:")
    print(f"  {'param':<12} {'min':>8}  {'max':>8}")
    print(f"  {'-'*30}")
    for k, (lo, hi) in KB_RANGES.items():
        print(f"  {k:<12} {lo:>8.4f}  {hi:>8.4f}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(Path(__file__).resolve().parents[2] / "raw" / "kitti"),
                        help="Directory of flat source images")
    parser.add_argument("--n_random", type=int, default=16)
    args = parser.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(__file__).resolve().parents[2] / "visualizer"
    out_dir.mkdir(exist_ok=True)

    print_current_ranges()

    print("Building param sweep grid...")
    src_img = pick_source_image(src_dir)
    build_param_sweep(src_img, out_dir)

    print("Building random sample grid...")
    build_random_sample(src_dir, out_dir, args.n_random)

    print(f"\nOpen these files and review:")
    print(f"  {out_dir / 'param_sweep.png'}")
    print(f"  {out_dir / 'random_sample.png'}")
    print("\nThen tell me which params need tighter min/max bounds.")


if __name__ == "__main__":
    main()
