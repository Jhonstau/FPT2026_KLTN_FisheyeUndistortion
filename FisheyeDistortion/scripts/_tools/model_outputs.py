"""
One render per method, from that method's OWN prediction, full-field and uncropped.

Nothing here reads config/calibration.json. Every arm sees the same frame and produces its own
8-vector [k1,k2,k3,k4,fx,fy,cx,cy]: the six trained checkpoints by forward pass, the classical
arm by Canny+Hough on the frame itself -- Canny's thresholds included, since classical_calib
derives those per image from the frame's own histogram (no hand-set 50/150). The output camera
is then auto-fitted from that arm's numbers, so each render shows the whole field THAT arm
believes the lens captured. No shared FOV, no hand-tuned zoom, no crop.

Auto-fit: theta_max is the ray angle whose image lands on the detected image-circle rim, so the
rim falls exactly on the output frame edge. Two output surfaces:

  stereo  rho = 2*tan(theta/2)   finite at 90 deg -- the ENTIRE image circle survives. This is
                                 the render where nothing at all is cropped.
  recti   rho = tan(theta)       straight lines stay straight, but tan blows up, so the field is
                                 capped at THETA_CAP; the table prints the degrees that costs.

Black corners are not crop: a square frame cannot be filled by a circular field without cutting
into it, so the periphery is padded rather than trimmed.

Usage
    python scripts/tools.py outputs                                  # clip frame 600, every arm
    python scripts/tools.py outputs --frames 150 600 1000
    python scripts/tools.py outputs --images frame.jpg
    python scripts/tools.py outputs --test-rows 0 5 11 --dataset-root "D:/Code Stuffs/KLTN/dataset"
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
for _p in (SCRIPTS, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import classical_calib as cc  # noqa: E402

ROOT = SCRIPTS.parent
MODELS = ROOT / "models"
LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]

# rectilinear cannot represent 90 deg (tan -> inf); past ~85 deg the edge magnification
# (sec^3) is already ~1500x, so this is the practical ceiling, not an arbitrary crop.
THETA_CAP = np.radians(85.0)
FALLBACK_RIM = 0.97          # of the half-frame, when no image circle is detected

# label -> models/<dir>. The checkpoint is whatever *.pt sits in it.
ARMS = [("TinyViT-21M", "tinyvit_21m"), ("TinyViT-11M", "tinyvit_11m"),
        ("TinyViT-5M", "tinyvit_5m"), ("ResNet-18", "resnet18"),
        ("TinyCNN-224", "tinycnn_224"), ("TinyCNN-160", "tinycnn_160")]

# The classical arm has two honest formulations; both are label-free, neither is hand-tuned.
#   free  fx and k1 both fall out of the straightness objective (no assumption about the rim)
#   rim   the rim is taken as the lens image circle, so R pins fx and only k1 is searched
CLASSICAL = [("Canny+Hough (free fx)", "free"), ("Canny+Hough (rim fx)", "rim")]


# ------------------------------------------------------------------ frames
def squarify(frame):
    """Pad a non-square frame to a centred square. Padding, never cropping."""
    h, w = frame.shape[:2]
    if h == w:
        return frame
    s = max(h, w)
    out = np.zeros((s, s, 3), frame.dtype)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = frame
    return out


def video_frames(video, idxs):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video}")
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            print(f"  ! frame {i} unreadable, skipped")
            continue
        out.append((f"f{i}", squarify(fr), None))
    cap.release()
    return out


def image_frames(paths):
    out = []
    for p in paths:
        fr = cv2.imread(str(p))
        if fr is None:
            sys.exit(f"cannot read image: {p}")
        out.append((Path(p).stem, squarify(fr), None))
    return out


def test_frames(dataset_root, rows, split="test"):
    """Dataset rows carry ground-truth labels, so they get a GT column for free."""
    import pandas as pd

    root = Path(dataset_root) / split
    lab = pd.read_csv(root / "labels.csv")
    out = []
    for r in rows:
        fr = cv2.imread(str(root / "images" / lab.filename[r]))
        if fr is None:
            sys.exit(f"cannot read {lab.filename[r]}")
        gt = [float(lab[c][r]) for c in LABEL_COLS]          # already in the 640 domain
        out.append((f"{split}{r}", squarify(fr), gt))
    return out


# ------------------------------------------------------------------ predictions
def load_predictors():
    """One Predictor per trained arm, each at the input size its checkpoint was trained with."""
    import torch
    from predictor import Predictor

    got = []
    for label, d in ARMS:
        ckpts = sorted((MODELS / d).glob("*.pt"))
        if not ckpts:
            print(f"  ! no checkpoint in models/{d}, arm skipped")
            continue
        cfg = torch.load(ckpts[0], map_location="cpu", weights_only=False).get("config") or {}
        got.append((label, Predictor(ckpt=ckpts[0], img_size=int(cfg.get("img_size", 224))),
                    ckpts[0].name))
    return got


def classical_params(frame, mode, native, theta_max_deg=90.0):
    """Canny+Hough estimate for one frame, rescaled from the 640 domain to `native` px.

    The objective is picked by which formulation is running, because they fail differently:

      free  fx and k1 are searched together, and the plumb cost (smallest/largest singular value
            per chain) is scale-invariant -- so the optimiser can drive it to exactly 0 by
            collapsing every chain toward a point at an extreme k1. Measured on the real clip:
            plumb+free lands on the k1 bound (-0.34) at cost 0.00000. The Hough objective
            normalises by the points that land on the canvas, so that trick scores nothing.
      rim   R pins fx, leaving k1 as the only free variable. No collapse is available in 1-DOF,
            and plumb is the sharper of the two objectives there.
    """
    p, info = cc.estimate(frame, circle_method="hough",
                          objective="plumb" if mode == "rim" else "hough",
                          optical_circle=(mode == "rim"), isotropic=True,
                          theta_max_deg=theta_max_deg)
    if p is None:
        return None, info
    s = native / cc.DOMAIN
    p = np.asarray(p, float).copy()
    p[4:] *= s                                   # fx,fy,cx,cy are pixel units; k1..k4 are not
    return p, info


def detect_rim(frame, native):
    """Image-circle radius in native px, measured from the frame (no hand-entered radius)."""
    circ = cc.image_circle(cc.to_domain(frame), "hough")
    if circ is None:
        return native / 2.0 * FALLBACK_RIM, False
    return float(circ[0]) * native / cc.DOMAIN, True


# ------------------------------------------------------------------ full-field rendering
def theta_d(p, t):
    """KB forward: theta -> distorted angle (not yet scaled by the focal)."""
    return t * (1.0 + p[0] * t ** 2 + p[1] * t ** 4 + p[2] * t ** 6 + p[3] * t ** 8)


def theta_edge(p, rim_px):
    """Ray angle that lands on the rim, clipped to where KB is still monotonic.

    Past the fold the polynomial maps two angles onto one radius, so anything beyond it would be
    sampled from the wrong place -- a limit of that arm's own prediction, not of the render.
    """
    ts = np.linspace(1e-4, np.pi / 2, 20000)
    td = theta_d(p, ts)
    fold = np.flatnonzero(np.diff(td) <= 0)
    t_fold = float(ts[fold[0]]) if len(fold) else np.pi / 2
    # fx != fy makes the field elliptical; the rim test uses the mean focal, i.e. the circle of
    # equal area, so a strongly anisotropic prediction is fitted to its average edge, not its worst
    hit = np.flatnonzero(0.5 * (p[4] + p[5]) * td >= rim_px)
    t_hit = float(ts[hit[0]]) if len(hit) else np.pi / 2
    # "folded" only when a fold exists AND it arrives first -- otherwise the rim (or the 90 deg
    # hemisphere limit) is what ends the field, which is the normal case.
    return min(t_hit, t_fold), bool(len(fold)) and t_fold < t_hit


def field_map(p, size, t_edge, proj):
    """Output pixel -> source pixel for the auto-fitted surface. Returns (mx, my, out_fov_deg)."""
    u = np.arange(size, dtype=np.float64) - size / 2.0 + 0.5
    X, Y = np.meshgrid(u, u)
    r = np.hypot(X, Y)
    if proj == "stereo":
        t_use = t_edge
        F = (size / 2.0) / (2.0 * np.tan(t_use / 2.0))
        th = 2.0 * np.arctan(r / F / 2.0)
    else:
        t_use = min(t_edge, THETA_CAP)
        F = (size / 2.0) / np.tan(t_use)
        th = np.arctan(r / F)
    ph = np.arctan2(Y, X)
    td = theta_d(p, th)
    mx = (p[6] + p[4] * td * np.cos(ph)).astype(np.float32)
    my = (p[7] + p[5] * td * np.sin(ph)).astype(np.float32)
    bad = th > np.pi / 2
    mx[bad], my[bad] = -1, -1
    return mx, my, 2.0 * np.degrees(t_use)


def render(frame, p, t_edge, proj):
    mx, my, fov = field_map(p, frame.shape[0], t_edge, proj)
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), fov


# ------------------------------------------------------------------ sheet
def sheet(rows, cols, tile=330, pad=5, hdr=46):
    """rows: list of (row_label, [tile_img, ...]).  cols: list of (col_label, kind)."""
    w = len(cols) * (tile + pad) + pad
    h = hdr + len(rows) * (tile + pad) + pad
    cv_ = np.full((h, w, 3), 22, np.uint8)

    def txt(s, x, y, sc=0.42, col=(235, 235, 235)):
        cv2.putText(cv_, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)

    for ci, (name, kind) in enumerate(cols):
        x = pad + ci * (tile + pad)
        txt(name, x + 4, 18, sc=0.46)
        col = (120, 255, 160) if kind.startswith("CANNY") else \
              (150, 190, 255) if kind.startswith("MODEL") else (255, 200, 120)
        txt(kind, x + 4, 33, sc=0.35, col=col)
    for ri, (rlabel, imgs) in enumerate(rows):
        y = hdr + ri * (tile + pad) + pad
        for ci, img in enumerate(imgs):
            x = pad + ci * (tile + pad)
            cv_[y:y + tile, x:x + tile] = cv2.resize(img, (tile, tile),
                                                     interpolation=cv2.INTER_AREA)
        txt(rlabel, pad + 6, y + tile - 9, sc=0.5, col=(200, 200, 200))
    return cv_


def stamp(img, lines):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 16 + 17 * len(lines)), (20, 20, 20), -1)
    for i, s in enumerate(lines):
        cv2.putText(out, s, (8, 19 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (255, 235, 120), 1, cv2.LINE_AA)
    return out


def slug(label):
    return (label.lower().replace(" ", "_").replace("+", "")
            .replace("(", "").replace(")", ""))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--video", type=Path, default=ROOT / "media" / "source_clip.mp4")
    src.add_argument("--images", type=Path, nargs="+")
    src.add_argument("--test-rows", type=int, nargs="+")
    ap.add_argument("--frames", type=int, nargs="+", default=[600], help="video frame indices")
    ap.add_argument("--dataset-root", type=Path, default=None, help="needed by --test-rows")
    ap.add_argument("--proj", choices=["stereo", "recti", "both"], default="both")
    ap.add_argument("--classical", choices=["free", "rim", "both"], default=None,
                    help="which Canny+Hough formulation(s) to run. Default: both on real "
                         "footage, free only on dataset rows, where the rim is a mask artefact")
    ap.add_argument("--name", default=None,
                    help="tag for the sheet filename, figures/model_outputs_<name>_<proj>.png")
    ap.add_argument("--theta-max-deg", type=float, default=90.0,
                    help="half the lens FOV, used ONLY by the rim-fx classical arm")
    ap.add_argument("--fixed-canny", action="store_true",
                    help="use the fixed 50/150 thresholds instead of the per-image ones")
    ap.add_argument("--tile", type=int, default=330, help="contact-sheet tile size")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "out" / "model_outputs")
    args = ap.parse_args()

    if args.fixed_canny:
        cc.CANNY_AUTO = False

    if args.test_rows:
        if not args.dataset_root:
            sys.exit("--test-rows needs --dataset-root")
        frames = test_frames(args.dataset_root, args.test_rows)
        kind, name = "dataset", args.name or "test"
    elif args.images:
        frames = image_frames(args.images)
        kind, name = "real", args.name or "images"
    else:
        frames = video_frames(args.video, args.frames)
        kind, name = "real", args.name or "clip"
    if not frames:
        sys.exit("no frames to render")

    # On the synthetic split the image circle is a MASK the generator painted from cx,cy alone --
    # it carries no focal information (classical_calib's module docstring), so the rim-fx
    # formulation is meaningless there and is off unless asked for explicitly.
    want = args.classical or ("both" if kind == "real" else "free")
    classical = [c for c in CLASSICAL if want == "both" or c[1] == want]
    if kind == "dataset" and want != "free":
        print("  ! rim-fx on synthetic rows: the circle is a mask artefact, fx from it is not real")

    print(f"[load] checkpoints ({'auto' if cc.CANNY_AUTO else 'fixed'} Canny thresholds)")
    preds = load_predictors()
    projs = ["stereo", "recti"] if args.proj == "both" else [args.proj]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest, cols = {}, None
    rows = {p: [] for p in projs}
    for tag, frame, gt in frames:
        S = frame.shape[0]
        rim, found = detect_rim(frame, S)
        print(f"\n=== {tag}  {S}x{S}  image circle r={rim:.0f}px "
              f"({'detected' if found else 'FALLBACK, not detected'})")

        arms = []
        if gt is not None:
            g = np.asarray(gt, float).copy()
            g[4:] *= S / cc.DOMAIN
            arms.append(("Ground truth", "LABEL", g, None))
        for label, pr, ck in preds:
            t0 = time.time()
            d = pr.predict(frame, scale_to=S)
            arms.append((label, "MODEL", np.array([d[c] for c in LABEL_COLS]),
                         {"ms": (time.time() - t0) * 1000, "ckpt": ck}))
        for label, mode in classical:
            t0 = time.time()
            p, info = classical_params(frame, mode, S, args.theta_max_deg)
            if p is None:
                print(f"  ! {label}: {info.get('reason')}")
                continue
            arms.append((label, "CANNY+HOUGH", p, {"ms": (time.time() - t0) * 1000}))

        print(f"{'arm':<24}{'fx':>7}{'fy':>7}{'k1':>9}{'theta_max':>11}{'out FOV':>9}  note")
        entry = {"size": S, "rim_px": rim, "rim_detected": found,
                 "canny": "auto (per image)" if cc.CANNY_AUTO else "fixed 50/150", "arms": {}}
        tiles = {p: [stamp(frame, [f"fisheye input {S}px (uncropped source)",
                                   f"detected image circle r={rim:.0f}px"])] for p in projs}
        headers = [("Fisheye input", "SOURCE")]
        for label, kind, p, meta in arms:
            te, folded = theta_edge(p, rim)
            rec = {"params": dict(zip(LABEL_COLS, [float(v) for v in p])),
                   "theta_max_deg": float(np.degrees(te)), "kind": kind, "folded": bool(folded)}
            if meta:
                rec["predict_ms"] = round(meta["ms"], 1)
            for proj in projs:
                img, fov = render(frame, p, te, proj)
                d = args.out_dir / tag / proj
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{slug(label)}.png"), img)      # full size, untouched
                tiles[proj].append(stamp(img, [
                    f"{label}  fx={p[4]:.0f} k1={p[0]:+.3f}",
                    f"full {fov:.0f} deg out" + ("" if proj == "stereo" else
                                                 f"  (cap {2 * np.degrees(THETA_CAP):.0f})")]))
                rec[f"{proj}_out_fov_deg"] = round(float(fov), 1)
            lost = max(0.0, np.degrees(te) - np.degrees(THETA_CAP))
            note = "KB folds before the rim" if folded else \
                   (f"recti drops {lost:.0f} deg/side" if lost > 0.5 else "")
            print(f"{label:<24}{p[4]:>7.0f}{p[5]:>7.0f}{p[0]:>+9.3f}"
                  f"{np.degrees(te):>10.1f}d{rec[projs[0] + '_out_fov_deg']:>8.0f}d  {note}")
            entry["arms"][label] = rec
            headers.append((label, kind))
        cv2.imwrite(str(args.out_dir / tag / "input.png"), frame)
        manifest[tag] = entry
        cols = headers
        for proj in projs:
            rows[proj].append((tag, tiles[proj]))

    ROOT.joinpath("figures").mkdir(exist_ok=True)
    for proj in projs:
        out = ROOT / "figures" / f"model_outputs_{name}_{proj}.png"
        cv2.imwrite(str(out), sheet(rows[proj], cols, tile=args.tile))
        print(f"\nwrote {out}")
    mf = args.out_dir / "params.json"
    mf.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {mf}")
    print(f"wrote {args.out_dir}/<frame>/<proj>/<arm>.png  -- full resolution, uncropped")


if __name__ == "__main__":
    main()
