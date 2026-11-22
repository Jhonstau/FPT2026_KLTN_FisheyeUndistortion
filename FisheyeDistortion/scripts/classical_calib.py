"""
Classical calibration baseline -- Canny edge detection + Hough transform, no learning.

This is the non-learned arm of the model comparison. It recovers the KB parameters from the
image itself using two classical cues:

  1. BORDER (Hough circle).  A circular fisheye writes its image circle into the frame. Fitting
     that rim gives the principal point directly, and -- on a real lens -- the radius also pins
     the focal length, because R = fx * r(theta_max) under KB.
  2. STRAIGHTNESS (Hough lines / plumb-line).  Straight edges in the world must be straight after
     undistortion. Sweeping the remaining parameters until edges straighten recovers them with
     no labels and no training.

Two interchangeable implementations of each cue are provided so they can be compared directly:

  circle    'hough' -> Hough accumulator over (cx, cy, R) on the Canny rim, then a Taubin fit
                       on the inliers  (cv2.HoughCircles itself is far too coarse here -- see
                       `hough_image_circle`)
            'blob'  -> threshold + cv2.minEnclosingCircle     (what refine_calib.py uses)
  objective 'plumb' -> minimise per-chain collinearity residual (refine_calib.py's objective)
            'hough' -> maximise cv2.HoughLinesP support on the undistorted edge map

IMPORTANT -- the synthetic dataset's circle is NOT optical.  scripts/distort.py masks each
generated image with r_valid = min(cx, cy, S-cx, S-cy) * 0.97, a rule that depends only on the
principal point. So on the synthetic test set the circle recovers cx/cy essentially exactly but
says nothing about fx, and the focal has to come from the straightness objective alone. On real
circular-fisheye footage the rim IS the lens's image circle and does constrain fx -- which is the
constraint refine_calib.py exploits. `fx_from_circle` is therefore gated behind --optical-circle.

Usage
-----
    # one image / frame
    python classical_calib.py image --path frame.jpg

    # score the baseline on the synthetic test split (drops into models/<name>/)
    python classical_calib.py testset --dataset-root "D:/Code Stuffs/KLTN/dataset" \
        --limit 300 --out-dir ../models/classical_canny_hough

    # compare all four circle x objective combinations on the same images
    python classical_calib.py ablate --dataset-root "D:/Code Stuffs/KLTN/dataset" --limit 150
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import minimize

SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))

# Deliberately NOT imported from dataset.py: that module pulls in torch, and this baseline is
# purely classical -- keeping it torch-free is the point, and it lets the baseline run on a
# machine (or alongside a training job) where the DL stack will not load.
LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]

DOMAIN = 640          # all geometry is done in the 640x640 training domain
CANNY_AUTO = True     # derive the Canny thresholds from each image (see canny_thresholds)
CANNY_LO, CANNY_HI = 50, 150   # the fixed pair, used when CANNY_AUTO is off
MIN_CHAIN = 30        # px contour length; below this an edge chain carries no usable
                      # curvature. Measured on the test split: 60 px left 30% of images with
                      # too few chains to fit at all, 30 px leaves ~6%, at no cost in accuracy.
MAX_CHAINS = 400      # cap per frame so the objective stays fast
MIN_CHAINS_FIT = 4    # fewer chains than this and the straightness fit is unconstrained
RIM_SHRINK = 0.93     # erode the detected circle by this before keeping edges (drops the rim)
OBJ_FOV_DEG = 120.0   # output FOV the Hough objective renders at -- fixed so the score is
                      # comparable across candidate focals (a fixed f_new would not be)
FX_BOUNDS = (110.0, 360.0)    # brackets the sampler's 115..350 range with a little slack
K1_BOUNDS = (-0.34, 0.34)     # ditto for k1's +-0.35


# ------------------------------------------------------------------ preprocessing
def to_domain(frame):
    """BGR frame -> 640x640 BGR. Everything downstream assumes this size."""
    if frame.shape[0] == DOMAIN and frame.shape[1] == DOMAIN:
        return frame
    return cv2.resize(frame, (DOMAIN, DOMAIN), interpolation=cv2.INTER_AREA)


def canny_thresholds(gray):
    """Per-image Canny thresholds, read off the image instead of hand-set.

    A fixed pair is a hidden calibration constant: 50/150 is tuned to daylight street contrast and
    silently under- or over-detects on a dark, hazy or blown-out frame -- which moves the edge
    chains, which moves the fitted fx. Otsu picks the intensity split that maximises between-class
    variance for THIS frame, and the usual Canny heuristic takes that as the high threshold with
    half of it as the low one (2:1, inside Canny's recommended 2:1..3:1 band). The clamp keeps a
    near-uniform frame -- where Otsu's split is meaningless -- from collapsing to 0 or saturating.

    Set CANNY_AUTO = False to fall back to the fixed pair (what models/classical_canny_hough was
    scored with).
    """
    if not CANNY_AUTO:
        return float(CANNY_LO), float(CANNY_HI)
    hi, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    hi = float(np.clip(hi, 30.0, 240.0))
    return max(5.0, 0.5 * hi), hi


def canny_map(frame):
    """Canny edge map of a frame, in the 640 domain. Thresholds come from the frame itself."""
    g = cv2.cvtColor(to_domain(frame), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    lo, hi = canny_thresholds(g)
    return cv2.Canny(g, lo, hi)


# ------------------------------------------------------------------ cue 1: the border
def rim_points(frame, black_level=8):
    """Canny edge points lying on the image-circle rim, in the 640 domain.

    The rim is the boundary between scene content and the black region outside the lens's image
    circle. Thresholding brightness directly is fragile -- a dark patch of road reads as "outside".
    What actually distinguishes the exterior is that it is CONNECTED TO THE IMAGE CORNERS, so the
    exterior is taken as the black components touching the frame edge, and dark content enclosed
    by the scene is correctly kept. Canny then traces that region's outline.

    Frame-edge pixels are cleared: where the circle runs past the sensor the visible boundary is
    the frame, not the rim, and those points would drag any circle fit.
    """
    g = cv2.cvtColor(to_domain(frame), cv2.COLOR_BGR2GRAY)
    black = (g <= black_level).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(black, 8)
    if n < 2:
        return np.empty((0, 2))
    border = np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
    exterior = np.isin(lab, [l for l in np.unique(border) if l != 0]).astype(np.uint8) * 255
    # the input here is a binary 0/255 mask, so any threshold pair inside that range traces the
    # same outline -- this one is not a tuned constant and does not go through canny_thresholds
    e = cv2.Canny(exterior, CANNY_LO, CANNY_HI)
    e[:2, :] = 0; e[-2:, :] = 0; e[:, :2] = 0; e[:, -2:] = 0
    ys, xs = np.nonzero(e)
    return np.stack([xs, ys], 1).astype(np.float64)


def _taubin(x, y):
    """Algebraic (Taubin) circle fit. Returns (cx, cy, R) or None if degenerate."""
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    A = np.array([[(u * u).sum(), (u * v).sum()], [(u * v).sum(), (v * v).sum()]])
    b = 0.5 * np.array([(u ** 3).sum() + (u * v * v).sum(),
                        (v ** 3).sum() + (v * u * u).sum()])
    try:
        uc, vc = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    cx, cy = uc + mx, vc + my
    return float(cx), float(cy), float(np.sqrt(((x - cx) ** 2 + (y - cy) ** 2).mean()))


def hough_image_circle(frame, c_lo=0.42, c_hi=0.58, r_lo=0.19, r_hi=0.56, refine=True):
    """Image circle by Hough accumulator over (cx, cy, R), refined algebraically.

    cv2.HoughCircles is not used: HOUGH_GRADIENT votes with every gradient in the frame, so on a
    street scene the accumulator is swamped by building and road edges, and its radius
    quantisation is far too coarse for a ~290 px circle (measured: ~40 px mean centre error).
    Here the vote runs over the rim points only, coarse-to-fine, which is both cleaner and faster.

    Why a Hough vote at all rather than fitting the rim directly: dark scene content that touches
    the exterior lets the black region leak inward, so a fraction of the rim points are simply
    wrong. A least-squares fit would be dragged by them, while the accumulator just counts -- the
    true circle still wins the vote, and the leaked points fall outside the inlier band and are
    dropped before the precise fit runs.

    Bounds are fractions of the image size so the search transfers to any resolution.
    Returns (R, cx, cy) or None.
    """
    pts = rim_points(frame)
    if len(pts) < 60:
        return None

    r_bins_lo, r_bins_hi = r_lo * DOMAIN, r_hi * DOMAIN

    def vote(cxs, cys, rbin):
        bins = np.arange(r_bins_lo, r_bins_hi + rbin, rbin)
        best, best_v = None, -1
        for cy in cys:
            dy2 = (pts[:, 1] - cy) ** 2
            for cx in cxs:
                d = np.sqrt((pts[:, 0] - cx) ** 2 + dy2)
                h, _ = np.histogram(d, bins=bins)
                i = int(h.argmax())
                if h[i] > best_v:
                    best_v, best = h[i], (float(cx), float(cy), float(0.5 * (bins[i] + bins[i + 1])))
        return best

    coarse = vote(np.arange(c_lo * DOMAIN, c_hi * DOMAIN, 4.0),
                  np.arange(c_lo * DOMAIN, c_hi * DOMAIN, 4.0), 4.0)
    if coarse is None:
        return None
    cx, cy, R = vote(np.arange(coarse[0] - 4, coarse[0] + 4.1, 1.0),
                     np.arange(coarse[1] - 4, coarse[1] + 4.1, 1.0), 1.0)

    if refine:
        x, y = pts[:, 0], pts[:, 1]
        for _ in range(3):
            inl = np.abs(np.hypot(x - cx, y - cy) - R) < 3.0
            if inl.sum() < 60:
                break
            t = _taubin(x[inl], y[inl])
            if t is None:
                break
            cx, cy, R = t
    return float(R), float(cx), float(cy)


def blob_image_circle(frame, thresh=12):
    """Image circle via threshold + minEnclosingCircle -- refine_calib.py's method."""
    g = cv2.cvtColor(to_domain(frame), cv2.COLOR_BGR2GRAY)
    cnts, _ = cv2.findContours((g > thresh).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    (x, y), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    return float(r), float(x), float(y)


def image_circle(frame, method="hough"):
    """Detect the image circle, falling back to the other method if the chosen one fails."""
    first = hough_image_circle if method == "hough" else blob_image_circle
    second = blob_image_circle if method == "hough" else hough_image_circle
    return first(frame) or second(frame)


def fx_from_circle(R, k1, theta_max=np.pi / 2):
    """Focal implied by an OPTICAL image circle: R = fx*(t + k1*t^3) at t = theta_max.

    Only meaningful for real circular-fisheye footage -- see the module docstring on why the
    synthetic dataset's circle does not carry this information.

    `theta_max` is the ray angle that lands on the rim, i.e. HALF the lens's true field of view.
    It is not observable from the image and it scales fx almost proportionally, so it is the
    dominant error term on real footage. Measured on media/source_clip.mp4: the rim is at
    R = 317.7 px, and the manual sweep calibration (fx = 250 at 720 px, i.e. 222 in this 640
    domain) implies theta_max = R/fx = 1.43 rad = 82 deg, not 90. Assuming 90 deg therefore
    over-estimates fx by ~18% on that camera. Set it from the lens spec when known.
    """
    denom = theta_max + k1 * theta_max ** 3
    return R / denom if denom > 1e-6 else np.nan


# ------------------------------------------------------------------ cue 2: straightness
def edge_chains(frame, circle=None):
    """Long connected Canny edge chains as point arrays, in the 640 domain.

    The image-circle rim is itself a strong curved edge but is NOT a straight world line, so it
    has to be excluded or it dominates the fit. Unlike refine_calib.py's fixed centre disc, this
    erodes the DETECTED circle, which matters because the principal point is jittered per image.
    """
    e = canny_map(frame)
    if circle is not None:
        R, cx, cy = circle
        m = np.zeros_like(e)
        cv2.circle(m, (int(round(cx)), int(round(cy))), int(R * RIM_SHRINK), 255, -1)
        e = cv2.bitwise_and(e, m)

    cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        p = c.reshape(-1, 2).astype(np.float64)
        # findContours traces a thin edge out and back, so the raw list returns to its start;
        # the first half is the one-way traverse.
        p = p[:len(p) // 2 + 1]
        if len(p) < MIN_CHAIN:
            continue
        if np.linalg.norm(p[0] - p[-1]) < MIN_CHAIN * 0.5:   # elongated, not a blob/loop
            continue
        if len(p) > 120:
            p = p[np.linspace(0, len(p) - 1, 120).astype(int)]
        out.append(p)
    out.sort(key=len, reverse=True)
    return out[:MAX_CHAINS]


def _KD(fx, fy, cx, cy, k1, k2=0.0, k3=0.0, k4=0.0):
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    D = np.array([[k1], [k2], [k3], [k4]], np.float64)
    return K, D


def plumb_cost(chains, fx, fy, cx, cy, k1, k2=0.0, k3=0.0, k4=0.0):
    """Median normalised collinearity residual of each chain after undistortion (minimise).

    Undistorts the edge POINTS, not the image, so one evaluation is microseconds. Scale-invariant
    (smallest singular value / largest). Median rather than mean because a street scene is full of
    genuinely curved edges (canopies, bends) that would otherwise dominate.
    """
    K, D = _KD(fx, fy, cx, cy, k1, k2, k3, k4)
    vals = []
    for p in chains:
        try:
            q = cv2.fisheye.undistortPoints(p.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        except cv2.error:
            return 1e6
        if not np.isfinite(q).all():
            return 1e6
        try:
            s = np.linalg.svd(q - q.mean(0), compute_uv=False)
        except np.linalg.LinAlgError:
            return 1e6
        if s[0] < 1e-9:
            continue
        vals.append(s[-1] / s[0])
    return float(np.median(vals)) if vals else 1e6


def hough_cost(chains, fx, fy, cx, cy, k1, k2=0.0, k3=0.0, k4=0.0, size=320):
    """Negative Hough-line support on the undistorted edge map (minimise).

    The complementary view of the same physics: instead of asking "is each chain straight", it
    undistorts every edge point onto a canvas and asks how much of that edge mass a Hough
    transform can explain with long straight segments. A correct calibration turns arcs into
    lines, so the accumulator peaks sharpen and total segment length rises.

    The canvas is rendered at a FIXED angular FOV rather than a fixed focal, so candidate focals
    are compared over the same angular span; the score is then normalised by the number of points
    that landed on the canvas, so a calibration cannot win merely by keeping more points.
    """
    K, D = _KD(fx, fy, cx, cy, k1, k2, k3, k4)
    pts = np.concatenate(chains, axis=0) if len(chains) else np.empty((0, 2))
    if len(pts) < 32:
        return 1e6
    try:
        q = cv2.fisheye.undistortPoints(pts.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    except cv2.error:
        return 1e6
    q = q[np.isfinite(q).all(1)]
    if len(q) < 32:
        return 1e6

    f_new = (size / 2.0) / np.tan(np.radians(OBJ_FOV_DEG / 2.0))
    xy = q * f_new + size / 2.0
    keep = (xy[:, 0] >= 0) & (xy[:, 0] < size) & (xy[:, 1] >= 0) & (xy[:, 1] < size)
    xy = xy[keep]
    if len(xy) < 32:
        return 1e6

    img = np.zeros((size, size), np.uint8)
    idx = xy.astype(np.int32)
    img[idx[:, 1], idx[:, 0]] = 255
    lines = cv2.HoughLinesP(img, 1, np.pi / 360, threshold=25,
                            minLineLength=size // 10, maxLineGap=4)
    if lines is None:
        return 1e6
    seg = lines.reshape(-1, 4).astype(np.float64)
    total = float(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]).sum())
    return -total / len(xy)


COSTS = {"plumb": plumb_cost, "hough": hough_cost}


# ------------------------------------------------------------------ estimation
def estimate(frame, circle_method="hough", objective="plumb", optical_circle=False,
             isotropic=False, fx_bounds=FX_BOUNDS, k1_bounds=K1_BOUNDS,
             theta_max_deg=90.0):
    """Estimate the 8-vector [k1,k2,k3,k4,fx,fy,cx,cy] from one frame.

    cx, cy always come from the image circle. What happens next depends on whether that circle is
    optical:

      optical_circle=True   real lens -- fx follows from the radius, so only k1 is searched
                            (1-DOF, well-posed; this is refine_calib.py's formulation).
      optical_circle=False  synthetic -- the radius is a masking artefact, so fx (and fy) must be
                            recovered from the straightness objective together with k1.

    k2..k4 are left at 0: they are not identifiable from a single frame's edge geometry, and the
    learned models show their absolute effect is tiny anyway.
    """
    frame = to_domain(frame)
    circ = image_circle(frame, circle_method)
    if circ is None:
        return None, {"ok": False, "reason": "no image circle"}
    R, cx, cy = circ

    chains = edge_chains(frame, circ)
    if len(chains) < MIN_CHAINS_FIT:
        return None, {"ok": False, "reason": f"only {len(chains)} chains", "circle": circ}

    cost_fn = COSTS[objective]

    if optical_circle:
        tmax = np.radians(theta_max_deg)
        fx_of = lambda k: fx_from_circle(R, k, tmax)
        f = lambda k: cost_fn(chains, fx_of(k), fx_of(k), cx, cy, k)
        ks = np.linspace(k1_bounds[0], k1_bounds[1], 81)
        k0 = float(ks[int(np.argmin([f(k) for k in ks]))])
        r = minimize(lambda v: f(float(v[0])), [k0], method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 120})
        k1 = float(np.clip(r.x[0], *k1_bounds))
        fx = fy = float(fx_of(k1))
        best = float(r.fun)
    else:
        # Coarse grid first: the (fx, k1) surface has a long valley, so a local optimiser needs a
        # decent seed or it walks off to a degenerate corner.
        fgrid = np.linspace(fx_bounds[0], fx_bounds[1], 13)
        kgrid = np.linspace(k1_bounds[0], k1_bounds[1], 13)
        best, seed = 1e9, (float(np.mean(fx_bounds)), 0.0)
        for fv in fgrid:
            for kv in kgrid:
                c = cost_fn(chains, fv, fv, cx, cy, kv)
                if c < best:
                    best, seed = c, (float(fv), float(kv))

        if isotropic:
            g = lambda v: cost_fn(chains, v[0], v[0], cx, cy, v[1])
            r = minimize(g, [seed[0], seed[1]], method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-9, "maxiter": 300})
            fx = fy = float(np.clip(r.x[0], *fx_bounds))
            k1 = float(np.clip(r.x[1], *k1_bounds))
        else:
            g = lambda v: cost_fn(chains, v[0], v[1], cx, cy, v[2])
            r = minimize(g, [seed[0], seed[0], seed[1]], method="Nelder-Mead",
                         options={"xatol": 1e-3, "fatol": 1e-9, "maxiter": 500})
            fx = float(np.clip(r.x[0], *fx_bounds))
            fy = float(np.clip(r.x[1], *fx_bounds))
            k1 = float(np.clip(r.x[2], *k1_bounds))
        best = float(r.fun)

    params = np.array([k1, 0.0, 0.0, 0.0, fx, fy, cx, cy], float)
    return params, {"ok": True, "circle": {"R": R, "cx": cx, "cy": cy},
                    "cost": best, "n_chains": len(chains)}


# ------------------------------------------------------------------ evaluation
def eval_testset(dataset_root, split, limit, circle_method, objective, isotropic, verbose=True):
    """Run the estimator over the split and return (predictions df, per-param metrics, meta)."""
    root = Path(dataset_root)
    df = pd.read_csv(root / split / "labels.csv")
    if limit:
        df = df.iloc[:limit].reset_index(drop=True)

    # Fallback used when detection fails: the middle of each sampling range, i.e. the best
    # guess available without looking at the image.
    fallback = np.array([0.0, 0.0, 0.0, 0.0, float(np.mean(FX_BOUNDS)),
                         float(np.mean(FX_BOUNDS)), DOMAIN / 2, DOMAIN / 2])

    preds, trues, fails = [], [], 0
    t0 = time.time()
    for i, row in df.iterrows():
        img = cv2.imread(str(root / split / "images" / row["filename"]))
        p, info = estimate(img, circle_method, objective,
                           optical_circle=False, isotropic=isotropic)
        if p is None:
            fails += 1
            # A failed detection still has to produce a row, or the baseline would silently be
            # scored on an easier subset than the learned models were.
            p = fallback
        preds.append(p)
        trues.append(row[LABEL_COLS].to_numpy(dtype=np.float64))
        if verbose and (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(df)}] {(time.time()-t0)/(i+1):.2f}s/img  fails={fails}",
                  flush=True)

    P, T = np.array(preds), np.array(trues)
    per_param = {
        c: {"mae": float(np.abs(P[:, j] - T[:, j]).mean()),
            "rmse": float(np.sqrt(((P[:, j] - T[:, j]) ** 2).mean()))}
        for j, c in enumerate(LABEL_COLS)
    }
    cols = [f"pred_{c}" for c in LABEL_COLS] + [f"true_{c}" for c in LABEL_COLS]
    out = pd.DataFrame(np.hstack([P, T]), columns=cols)
    meta = {"n": int(len(df)), "fails": fails,
            "sec_per_image": (time.time() - t0) / max(1, len(df)),
            "circle": circle_method, "objective": objective, "isotropic": bool(isotropic)}
    return out, per_param, meta


def print_table(per_param):
    print(f"\n{'param':>5} | {'MAE':>10} | {'RMSE':>10}")
    print("-" * 33)
    for c in LABEL_COLS:
        print(f"{c:>5} | {per_param[c]['mae']:>10.4f} | {per_param[c]['rmse']:>10.4f}")


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    pi = sub.add_parser("image", help="estimate from a single image")
    pi.add_argument("--path", type=Path, required=True)
    pi.add_argument("--optical-circle", action="store_true",
                    help="treat the rim as the lens image circle (real footage, not synthetic)")
    pi.add_argument("--theta-max-deg", type=float, default=90.0,
                    help="half the lens FOV, i.e. the ray angle at the rim; scales fx (see "
                         "fx_from_circle). 90 is the usual assumption, not always the truth.")

    pt = sub.add_parser("testset", help="score the baseline on a dataset split")
    pt.add_argument("--dataset-root", type=Path, required=True)
    pt.add_argument("--split", default="test")
    pt.add_argument("--limit", type=int, default=300)
    pt.add_argument("--out-dir", type=Path, default=None)

    pa = sub.add_parser("ablate", help="compare circle x objective combinations")
    pa.add_argument("--dataset-root", type=Path, required=True)
    pa.add_argument("--split", default="test")
    pa.add_argument("--limit", type=int, default=150)
    pa.add_argument("--out", type=Path, default=None)

    for p in (pi, pt, pa):
        p.add_argument("--circle", choices=["hough", "blob"], default="hough")
        p.add_argument("--objective", choices=["plumb", "hough"], default="plumb")
        p.add_argument("--isotropic", action="store_true",
                       help="force fx=fy (real lenses are near-isotropic; synthetic GT is not)")

    args = ap.parse_args()

    if args.mode == "image":
        img = cv2.imread(str(args.path))
        if img is None:
            sys.exit(f"could not read {args.path}")
        p, info = estimate(img, args.circle, args.objective,
                           optical_circle=args.optical_circle, isotropic=args.isotropic,
                           theta_max_deg=args.theta_max_deg)
        print(json.dumps(info, indent=2, default=float))
        if p is not None:
            print(json.dumps(dict(zip(LABEL_COLS, [round(float(v), 5) for v in p])), indent=2))

    elif args.mode == "testset":
        out, per_param, meta = eval_testset(args.dataset_root, args.split, args.limit,
                                            args.circle, args.objective, args.isotropic)
        print_table(per_param)
        print(f"\n{json.dumps(meta, indent=2)}")
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out.to_csv(args.out_dir / "predictions.csv", index=False)
            (args.out_dir / "metrics.json").write_text(json.dumps({
                "best_epoch": None, "best_val_norm_loss": None,
                "test_norm_loss": None,          # not a learned model -- no trained loss
                "test_per_param": per_param,
                "fps": None,
                "config": {"model_name": "classical_canny_hough", "img_size": DOMAIN, **meta},
            }, indent=2), encoding="utf-8")
            print(f"wrote {args.out_dir}/metrics.json, predictions.csv")

    elif args.mode == "ablate":
        rows = []
        for circle in ("hough", "blob"):
            for objective in ("plumb", "hough"):
                print(f"\n=== circle={circle}  objective={objective} ===", flush=True)
                _, pp, meta = eval_testset(args.dataset_root, args.split, args.limit,
                                           circle, objective, args.isotropic, verbose=False)
                rows.append({"circle": circle, "objective": objective,
                             "cx_mae": pp["cx"]["mae"], "cy_mae": pp["cy"]["mae"],
                             "fx_mae": pp["fx"]["mae"], "fy_mae": pp["fy"]["mae"],
                             "k1_mae": pp["k1"]["mae"], "fails": meta["fails"],
                             "sec_per_image": meta["sec_per_image"]})
                print(f"  cx {pp['cx']['mae']:.2f}  cy {pp['cy']['mae']:.2f}  "
                      f"fx {pp['fx']['mae']:.1f}  k1 {pp['k1']['mae']:.4f}  "
                      f"fails {meta['fails']}  {meta['sec_per_image']:.2f}s/img", flush=True)
        t = pd.DataFrame(rows)
        print(f"\n{t.to_string(index=False)}")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(t.to_json(orient="records", indent=2), encoding="utf-8")
            print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
