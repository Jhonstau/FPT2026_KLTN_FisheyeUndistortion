"""
WoodScape -> standardised KB label format.

WoodScape uses a radial_poly model (NOT standard KB):
    r(theta) = k1*theta + k2*theta^2 + k3*theta^3 + k4*theta^4   (all in pixels)
where k1 ~ focal_length (~339 px for a 1280x966 image).

We fit the KB model by least-squares over a dense theta grid:
    r_KB(theta) = f*(theta + a1*theta^3 + a2*theta^5 + a3*theta^7 + a4*theta^9)
fitting [f, a1, a2, a3, a4] simultaneously.

Calibration JSONs are one-per-image, same stem as the image:
    00000_FV.png  <->  00000_FV.json
    00001_RV.png  <->  00001_RV.json  etc.

Usage
-----
    # auto-discover layout under raw/woodscape/
    python process_woodscape.py --src ../raw/woodscape

    # explicit paths (if auto-discover fails)
    python process_woodscape.py \\
        --img-dir ../raw/woodscape/woodscape_fisheyes/rgb_images \\
        --cal-dir ../raw/woodscape/calibration_data.../calibration/calibration
"""

import argparse
import csv
import json
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # _tools/
from sampler import KBParams

OUT_SIZE     = 640
JPEG_QUALITY = 95


# ── calibration parsing ───────────────────────────────────────────────────────

def _fit_radial_poly_to_kb(k1_ws, k2_ws, k3_ws, k4_ws,
                            cx: float, cy: float) -> KBParams:
    """
    Fit KB params to WoodScape radial_poly:
        r_ws(t) = k1_ws*t + k2_ws*t^2 + k3_ws*t^3 + k4_ws*t^4
    Least-squares over theta in [0.01, pi/2 * 0.95].
    """
    thetas = np.linspace(0.01, np.pi / 2 * 0.95, 600)
    t2, t3, t4 = thetas**2, thetas**3, thetas**4
    r_ws = k1_ws * thetas + k2_ws * t2 + k3_ws * t3 + k4_ws * t4

    def residuals(p):
        f, a1, a2, a3, a4 = p
        r_kb = f * thetas * (1 + t2 * (a1 + t2 * (a2 + t2 * (a3 + t2 * a4))))
        return r_kb - r_ws

    # initial guess: f ~ k1_ws (linear coeff ≈ focal length), distortions 0
    x0 = [k1_ws, 0.0, 0.0, 0.0, 0.0]
    res = least_squares(residuals, x0, method="lm")
    f, a1, a2, a3, a4 = res.x

    return KBParams(k1=float(a1), k2=float(a2), k3=float(a3), k4=float(a4),
                    fx=float(f), fy=float(f), cx=float(cx), cy=float(cy))


def load_calibration(cal_path: Path, img_w: int, img_h: int) -> KBParams | None:
    try:
        with open(cal_path) as f:
            cal = json.load(f)
    except Exception:
        return None

    intr = cal.get("intrinsic", cal)
    model = intr.get("model", "")

    # ── WoodScape radial_poly ──
    if model == "radial_poly":
        try:
            k1_ws = float(intr["k1"])
            k2_ws = float(intr["k2"])
            k3_ws = float(intr["k3"])
            k4_ws = float(intr["k4"])
            w     = float(intr.get("width",  img_w))
            h     = float(intr.get("height", img_h))
            cx    = w / 2 + float(intr.get("cx_offset", 0.0))
            cy    = h / 2 + float(intr.get("cy_offset", 0.0))
            return _fit_radial_poly_to_kb(k1_ws, k2_ws, k3_ws, k4_ws, cx, cy)
        except (KeyError, ValueError):
            return None

    # ── standard KB / OpenCV fisheye (k1-k4 are already dimensionless) ──
    try:
        k1 = float(intr["k1"])
        k2 = float(intr["k2"])
        k3 = float(intr["k3"])
        k4 = float(intr["k4"])
        if abs(k1) > 10:
            # large k1 => polynomial-in-pixels, not standard KB
            return None
        cx = float(intr.get("cx", img_w / 2))
        cy = float(intr.get("cy", img_h / 2))
        if "fx" in intr:
            fx, fy = float(intr["fx"]), float(intr.get("fy", intr["fx"]))
        else:
            fl = float(intr.get("focal_length", intr.get("f", img_w / 2)))
            fx = fy = fl
        return KBParams(k1=k1, k2=k2, k3=k3, k4=k4, fx=fx, fy=fy, cx=cx, cy=cy)
    except (KeyError, ValueError):
        pass

    # ── polynomial array fallback ──
    try:
        poly = intr["polynomial"]
        foc  = float(intr.get("focal_length", intr.get("f", img_w / 2)))
        cx   = float(intr.get("cx", img_w / 2))
        cy   = float(intr.get("cy", img_h / 2))
        # treat poly as [a0, a1, ...] => r = sum(ai * theta^i)
        # fit KB including f
        thetas = np.linspace(0.01, np.pi / 2 * 0.95, 500)
        r_t = np.array([sum(c * t**i for i, c in enumerate(poly)) for t in thetas])
        t2  = thetas**2

        def res(p):
            f2, k1, k2, k3, k4 = p
            r_kb = f2 * thetas * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            return r_kb - r_t

        sol = least_squares(res, [foc, 0, 0, 0, 0], method="lm")
        f2, k1, k2, k3, k4 = sol.x
        return KBParams(k1=k1, k2=k2, k3=k3, k4=k4,
                        fx=float(f2), fy=float(f2), cx=cx, cy=cy)
    except (KeyError, ValueError):
        return None


# ── image resize + label rescale ─────────────────────────────────────────────

def resize_and_rescale(img: np.ndarray, params: KBParams,
                       out_size: int) -> tuple[np.ndarray, KBParams]:
    h, w   = img.shape[:2]
    sx, sy = out_size / w, out_size / h
    resized = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA)
    scaled  = KBParams(
        k1=params.k1, k2=params.k2, k3=params.k3, k4=params.k4,
        fx=params.fx * sx, fy=params.fy * sy,
        cx=params.cx * sx, cy=params.cy * sy,
    )
    return resized, scaled


# ── directory auto-discovery ──────────────────────────────────────────────────

def _find_img_cal_pairs(src_dir: Path) -> list[tuple[Path, Path]]:
    """
    Scan src_dir recursively and return (img_dir, cal_dir) pairs where
    img_dir contains PNGs/JPEGs and a matching cal_dir contains JSONs
    with same-stem filenames.
    """
    img_exts = {".png", ".jpg", ".jpeg"}

    # find all dirs with images
    img_dirs: list[Path] = []
    for d in [src_dir] + list(src_dir.rglob("*")):
        if not d.is_dir():
            continue
        if any(p.suffix.lower() in img_exts for p in d.iterdir() if p.is_file()):
            img_dirs.append(d)

    # find all dirs with JSON files
    json_dirs: list[Path] = []
    for d in [src_dir] + list(src_dir.rglob("*")):
        if not d.is_dir():
            continue
        if any(p.suffix.lower() == ".json" for p in d.iterdir() if p.is_file()):
            json_dirs.append(d)

    # match: for each img_dir, find the json_dir that shares the most stems
    pairs: list[tuple[Path, Path]] = []
    used_cal = set()
    for img_dir in img_dirs:
        img_stems = {p.stem for p in img_dir.iterdir()
                     if p.is_file() and p.suffix.lower() in img_exts}
        if not img_stems:
            continue
        best_jdir, best_overlap = None, 0
        for jdir in json_dirs:
            if jdir in used_cal:
                continue
            json_stems = {p.stem for p in jdir.iterdir()
                          if p.is_file() and p.suffix.lower() == ".json"}
            overlap = len(img_stems & json_stems)
            if overlap > best_overlap:
                best_overlap, best_jdir = overlap, jdir
        if best_jdir and best_overlap > 0:
            pairs.append((img_dir, best_jdir))
            used_cal.add(best_jdir)

    return pairs


# ── core processor ────────────────────────────────────────────────────────────

def process_pair(img_dir: Path, cal_dir: Path,
                 out_dir: Path, append: bool = False) -> int:
    img_exts = {".png", ".jpg", ".jpeg"}
    img_paths = sorted(p for p in img_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in img_exts)
    if not img_paths:
        print(f"[!] No images in {img_dir}")
        return 0

    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "labels.csv"
    mode = "a" if append else "w"

    skipped = 0
    written = 0
    with open(csv_path, mode, newline="") as f:
        writer = csv.writer(f)
        if not append:
            writer.writerow(["filename", "k1", "k2", "k3", "k4",
                             "fx", "fy", "cx", "cy", "source"])

        for img_path in tqdm(img_paths, desc=f"woodscape ({img_dir.name})"):
            img = cv2.imread(str(img_path))
            if img is None:
                skipped += 1
                continue
            h, w = img.shape[:2]

            cal_path = cal_dir / (img_path.stem + ".json")
            if not cal_path.exists():
                skipped += 1
                continue

            params = load_calibration(cal_path, w, h)
            if params is None:
                skipped += 1
                continue

            resized, scaled = resize_and_rescale(img, params, OUT_SIZE)
            fname = f"{uuid.uuid4().hex}.jpg"
            cv2.imwrite(str(img_out / fname), resized,
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            writer.writerow([fname] + [f"{v:.8f}" for v in scaled.to_list()]
                            + ["woodscape"])
            written += 1

    return written


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src",     default=None,
                        help="Root of raw/woodscape/ (auto-discovers pairs)")
    parser.add_argument("--img-dir", default=None,
                        help="Explicit image directory (use with --cal-dir)")
    parser.add_argument("--cal-dir", default=None,
                        help="Explicit calibration JSON directory")
    args = parser.parse_args()

    root    = Path(__file__).resolve().parents[2]
    out_dir = root / "dataset" / "pending" / "woodscape"

    if args.img_dir and args.cal_dir:
        pairs = [(Path(args.img_dir), Path(args.cal_dir))]
    elif args.src:
        src_dir = Path(args.src)
        pairs   = _find_img_cal_pairs(src_dir)
        if not pairs:
            print(f"[!] No image/calibration pairs found under {src_dir}")
            sys.exit(1)
        print(f"[auto] Found {len(pairs)} image+calibration pair(s):")
        for img_d, cal_d in pairs:
            print(f"  images: {img_d}")
            print(f"  cal:    {cal_d}")
    else:
        # default to raw/woodscape/
        src_dir = root / "raw" / "woodscape"
        pairs   = _find_img_cal_pairs(src_dir)
        if not pairs:
            print(f"[!] No pairs found under {src_dir}")
            sys.exit(1)

    total = 0
    for i, (img_d, cal_d) in enumerate(pairs):
        written = process_pair(img_d, cal_d, out_dir, append=(i > 0))
        print(f"[OK] {img_d.name}: {written} images written")
        total += written

    print(f"\n[OK] WoodScape total: {total} images -> {out_dir}")


if __name__ == "__main__":
    main()
