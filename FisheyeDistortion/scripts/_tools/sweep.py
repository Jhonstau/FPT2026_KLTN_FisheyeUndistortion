"""
Visual parameter sweeps for picking a calibration by eye.

Renders the same frame undistorted across a range of one parameter (1-D strip/grid) or two
(2-D grid), so you can see what each knob actually does instead of guessing numbers.

    python scripts/tools.py sweep --param k1
    python scripts/tools.py sweep --param fx --n 40
    python scripts/tools.py sweep --param fov --min 80 --max 170
    python scripts/tools.py sweep --grid fx,k1                 # the degeneracy valley
    python scripts/tools.py sweep --param cx --frame 300 --image path/to.jpg

Defaults are the real clip (media/source_clip.mp4) and the manual calibration found by the
sweep in config/calibration.json: fx=fy=250, cx=cy=360, k1=-0.04 in the 720px domain.

`fov` is not a camera parameter -- it is the OUTPUT coverage dial
(f_new = (size/2)/tan(fov/2)). Sweeping it shows how much periphery you keep, which interacts
with k1: a wide fov with a very negative k1 pushes rays past the image circle and the corners
streak.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
from undistort import build_undistort_maps  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]

# param -> (min, max) defaults in the 720px domain. Ranges bracket what sampler.py generates,
# except cx/cy which are relative to the frame centre and resolved at runtime.
RANGES = {
    "k1": (-0.25, 0.25), "k2": (-0.08, 0.08), "k3": (-0.04, 0.03), "k4": (0.0, 0.01),
    "fx": (150.0, 350.0), "fy": (150.0, 350.0),
    "cx": (-40.0, 40.0), "cy": (-40.0, 40.0),     # offsets from the frame centre
    "fov": (80.0, 170.0),
}
RELATIVE = ("cx", "cy")          # swept as an offset from the centre, not an absolute


def base_params(size, fx, k1):
    return {"k1": k1, "k2": 0.0, "k3": 0.0, "k4": 0.0,
            "fx": fx, "fy": fx, "cx": size / 2.0, "cy": size / 2.0}


def render(frame, p, size, fov):
    par = [p[c] for c in LABELS]
    m1, m2, _ = build_undistort_maps(par, size=size, fov_deg=fov)
    return cv2.remap(frame, m1, m2, interpolation=cv2.INTER_LINEAR)


def fmt(name, v):
    return f"{name}={v:+.3f}" if name.startswith("k") else f"{name}={v:.1f}"


def get_frame(args):
    if args.image:
        f = cv2.imread(str(args.image))
        if f is None:
            raise SystemExit(f"cannot read {args.image}")
        return f
    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {args.frame} of {args.video}")
    return f


def sweep_1d(frame, args):
    size = frame.shape[0]
    lo, hi = args.min, args.max
    if lo is None or hi is None:
        d_lo, d_hi = RANGES[args.param]
        lo = d_lo if lo is None else lo
        hi = d_hi if hi is None else hi
    vals = np.linspace(lo, hi, args.n)
    cols = args.cols
    rows = int(np.ceil(args.n / cols))
    C, LAB, PAD = args.cell, 24, 3
    canvas = np.full((rows * (C + LAB + PAD) + PAD, cols * (C + PAD) + PAD, 3), 20, np.uint8)
    step = (vals[1] - vals[0]) if len(vals) > 1 else 1.0
    for i, v in enumerate(vals):
        r, c = divmod(i, cols)
        x, y = PAD + c * (C + PAD), PAD + r * (C + LAB + PAD)
        p = base_params(size, args.fx, args.k1)
        fov = args.fov
        if args.param == "fov":
            fov = float(v)
        elif args.param in RELATIVE:
            p[args.param] = size / 2.0 + float(v)
        else:
            p[args.param] = float(v)
            if args.param == "fx" and args.lock_fy:
                p["fy"] = float(v)
        canvas[y + LAB:y + LAB + C, x:x + C] = cv2.resize(render(frame, p, size, fov), (C, C),
                                                          interpolation=cv2.INTER_AREA)
        near = args.mark is not None and abs(v - args.mark) <= abs(step) / 2
        col = (90, 220, 255) if near else (215, 215, 215)
        tag = fmt(args.param, v) + ("  <- current" if near else "")
        cv2.putText(canvas, tag, (x + 3, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        if near:
            cv2.rectangle(canvas, (x - 1, y + LAB - 1), (x + C, y + LAB + C), (90, 220, 255), 2)
    return canvas, f"{args.param} {lo:g}..{hi:g} x{args.n}"


def sweep_2d(frame, args):
    size = frame.shape[0]
    pa, pb = args.grid.split(",")
    for p in (pa, pb):
        if p not in RANGES:
            raise SystemExit(f"unknown parameter {p}; choose from {sorted(RANGES)}")
    ax = np.linspace(*RANGES[pa], args.nx)
    ay = np.linspace(*RANGES[pb], args.ny)
    C, LAB, PAD, GUT = args.cell, 20, 3, 84
    canvas = np.full((args.ny * (C + PAD) + PAD + LAB, args.nx * (C + PAD) + PAD + GUT, 3), 20, np.uint8)
    for j, vb in enumerate(ay):
        for i, va in enumerate(ax):
            x, y = GUT + PAD + i * (C + PAD), LAB + PAD + j * (C + PAD)
            p = base_params(size, args.fx, args.k1)
            fov = args.fov
            for name, v in ((pa, va), (pb, vb)):
                if name == "fov":
                    fov = float(v)
                elif name in RELATIVE:
                    p[name] = size / 2.0 + float(v)
                else:
                    p[name] = float(v)
                    if name == "fx" and args.lock_fy:
                        p["fy"] = float(v)
            canvas[y:y + C, x:x + C] = cv2.resize(render(frame, p, size, fov), (C, C),
                                                  interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, fmt(pb, vb), (4, LAB + PAD + j * (C + PAD) + C // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (215, 215, 215), 1, cv2.LINE_AA)
    for i, va in enumerate(ax):
        cv2.putText(canvas, fmt(pa, va), (GUT + PAD + i * (C + PAD) + 3, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 215, 215), 1, cv2.LINE_AA)
    return canvas, f"{pa} x {pb}  ({args.nx}x{args.ny})"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--param", choices=sorted(RANGES), default="k1")
    ap.add_argument("--grid", help="two parameters for a 2-D grid, e.g. fx,k1")
    ap.add_argument("--video", type=Path, default=ROOT / "media" / "source_clip.mp4")
    ap.add_argument("--image", type=Path, help="use a still instead of the clip")
    ap.add_argument("--frame", type=int, default=600)
    ap.add_argument("--fx", type=float, default=250.0, help="held fixed unless swept")
    ap.add_argument("--k1", type=float, default=-0.04, help="held fixed unless swept")
    ap.add_argument("--fov", type=float, default=150.0, help="output FOV, held unless swept")
    ap.add_argument("--min", type=float, help="override range low")
    ap.add_argument("--max", type=float, help="override range high")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--nx", type=int, default=8)
    ap.add_argument("--ny", type=int, default=6)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--cell", type=int, default=260)
    ap.add_argument("--mark", type=float, help="highlight the panel nearest this value")
    ap.add_argument("--lock-fy", action="store_true", default=True,
                    help="keep fy == fx when sweeping fx (default on)")
    ap.add_argument("--out", type=Path, help="output png (default figures/sweep_<what>.png)")
    args = ap.parse_args()

    frame = get_frame(args)
    if args.grid:
        canvas, what = sweep_2d(frame, args)
        stem = "sweep_" + args.grid.replace(",", "_x_")
    else:
        if args.mark is None and args.param in ("k1", "fx"):
            args.mark = args.k1 if args.param == "k1" else args.fx
        canvas, what = sweep_1d(frame, args)
        stem = f"sweep_{args.param}"
    out = args.out or (ROOT / "figures" / f"{stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)
    src = args.image.name if args.image else f"{args.video.name} f{args.frame}"
    print(f"wrote {out}  {canvas.shape[1]}x{canvas.shape[0]}  | {what} | {src} | "
          f"held: fx={args.fx} k1={args.k1} fov={args.fov}")


if __name__ == "__main__":
    main()
