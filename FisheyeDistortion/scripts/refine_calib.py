"""
Test-time calibration refinement — plumb-line method, seeded by the model.

The regressor generalises poorly to real footage (synthetic training data is warped flat photos,
which can't reproduce a true ~180 deg lens), so its k1 is unreliable on a real camera. But the
*image itself* tells us when the calibration is right: straight edges in the world must be
straight after undistortion. That is exactly what the manual sweep optimised by eye.

This automates it. The model supplies the starting point; a plumb-line objective refines fx and k1
until edges straighten. Per-camera, no retraining, no labels.

Speed note: we undistort the edge POINTS (cv2.fisheye.undistortPoints), not the image, so each
objective evaluation is microseconds instead of a full remap.

Usage:
    python scripts/refine_calib.py --video TestDeleteLater/test_vid.mp4 \
        --ckpt results/ablation/21m/best.pt --norm-stats out/dataset_meta/norm_stats.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import minimize

SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))

from model import MODEL_NAME, build_model                      # noqa: E402
from dataset import LabelNormalizer, IMAGENET_MEAN, IMAGENET_STD, LABEL_COLS  # noqa: E402

ROOT = SCRIPTS.parent
DOMAIN = 640
IMG_SIZE = 224
MIN_CHAIN = 60      # px; shorter edge chains carry no reliable curvature signal
MAX_CHAINS = 400    # cap per frame so the objective stays fast


# ---------------------------------------------------------------- model init
def predict_params(video, ckpt, norm_stats, n_samples, device):
    state = torch.load(ckpt, map_location="cpu")
    arch = state.get("model_name", MODEL_NAME)
    saved = state.get("config") or {}
    kw = {k: saved[k] for k in ("width", "img_size", "grid") if k in saved}
    model, _ = build_model(arch, pretrained=False, **kw)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    nz = LabelNormalizer(norm_stats)

    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    preds = []
    with torch.no_grad():
        for i in np.linspace(0, n - 1, n_samples).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if not ok:
                continue
            x = cv2.resize(f, (DOMAIN, DOMAIN), interpolation=cv2.INTER_AREA)
            x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
            x = cv2.resize(x, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
            t = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
            preds.append(nz.denormalize(model(t).float().cpu().numpy()[0]))
    cap.release()
    return np.median(np.array(preds), axis=0)


# ------------------------------------------------------------- edge chains
def edge_chains(frame, mask_border=True):
    """Long connected edge chains as point arrays, in the 640 domain."""
    g = cv2.resize(frame, (DOMAIN, DOMAIN), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    e = cv2.Canny(g, 50, 150)

    if mask_border:
        # Circular fisheye: the image-circle rim is itself a strong curved edge, and it is NOT a
        # straight world line — including it would bias the fit badly. Erode a disc to drop it.
        m = np.zeros_like(e)
        cv2.circle(m, (DOMAIN // 2, DOMAIN // 2), int(DOMAIN * 0.46), 255, -1)
        e = cv2.bitwise_and(e, m)

    cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        p = c.reshape(-1, 2).astype(np.float64)
        # findContours traces a thin edge OUT AND BACK, so the raw point list returns to its
        # start. The first half is the one-way traverse — that's the chain we actually want.
        p = p[:len(p) // 2 + 1]
        if len(p) < MIN_CHAIN:
            continue
        # endpoints far apart => elongated edge, not a blob or closed loop
        if np.linalg.norm(p[0] - p[-1]) < MIN_CHAIN * 0.5:
            continue
        if len(p) > 120:                      # subsample; curvature needs no dense sampling
            p = p[np.linspace(0, len(p) - 1, 120).astype(int)]
        out.append(p)
    out.sort(key=len, reverse=True)
    return out[:MAX_CHAINS]


def measure_image_circle(video, n_frames=30):
    """Radius + centre of the fisheye image circle, in the 640 domain.

    A circular fisheye leaves black corners; the bright region's enclosing circle is the lens's
    image circle. Max-project over frames so transient dark scene content can't shrink it.
    """
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    acc = None
    for i in np.linspace(0, n - 1, n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(f, (DOMAIN, DOMAIN), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        acc = g if acc is None else np.maximum(acc, g)
    cap.release()
    cnts, _ = cv2.findContours((acc > 12).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    (x, y), r = cv2.minEnclosingCircle(max(cnts, key=cv2.contourArea))
    return float(r), float(x), float(y)


def fx_from_circle(R, k1, theta_max=np.pi / 2):
    """fx implied by the image-circle radius under KB: R = fx*(t + k1*t^3) at t = theta_max.

    This is the constraint the learned model violates by 62% on real footage, and it removes a
    whole degree of freedom: pick k1 and fx follows. Without it the straightness objective is
    ill-posed — fx and k1 trade off along a valley and the optimiser runs to a degenerate,
    grossly over-corrected solution.
    """
    denom = theta_max + k1 * theta_max ** 3
    return R / denom if denom > 1e-6 else np.nan


def straightness_cost(chains, fx, fy, cx, cy, k1, k2=0.0, k3=0.0, k4=0.0):
    """Median normalized perpendicular residual after undistorting each chain to a line.

    Scale-invariant (residual / extent). Median, not mean: a road scene is full of edges that are
    genuinely curved in the world (canopies, clouds, bends) and a mean lets them dominate.
    """
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    D = np.array([[k1], [k2], [k3], [k4]], np.float64)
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


def refine(video, init, n_frames=12, verbose=True):
    """Refine a model-predicted 8-vector against the footage itself.

    Returns (refined 8-vector, info dict). Falls back to `init` if the image circle can't be
    measured (non-circular fisheye) or too few edge chains are found — refinement is an
    improvement when it applies, never a hard requirement.
    """
    try:
        R, cx, cy = measure_image_circle(video)
    except Exception as e:
        if verbose:
            print(f"[refine] no image circle ({e}); keeping model params")
        return np.asarray(init, float), {"applied": False, "reason": "no image circle"}

    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    chains = []
    for i in np.linspace(0, n - 1, n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            chains += edge_chains(f)
    cap.release()
    if len(chains) < 20:
        if verbose:
            print(f"[refine] only {len(chains)} edge chains; keeping model params")
        return np.asarray(init, float), {"applied": False, "reason": "too few chains"}

    cost = lambda k: straightness_cost(chains, fx_from_circle(R, k), fx_from_circle(R, k), cx, cy, k)
    ks = np.linspace(-0.24, 0.24, 241)
    k0 = float(ks[int(np.argmin([cost(k) for k in ks]))])
    r = minimize(lambda v: cost(float(v[0])), [k0], method="Nelder-Mead",
                 options={"xatol": 1e-5, "fatol": 1e-10, "maxiter": 300})
    k1 = float(r.x[0])
    fx = float(fx_from_circle(R, k1))

    d0 = dict(zip(LABEL_COLS, np.asarray(init, float)))
    out = np.array([k1, 0.0, 0.0, 0.0, fx, fx, cx, cy], float)
    info = {"applied": True, "image_circle": {"R": R, "cx": cx, "cy": cy},
            "cost_model": float(straightness_cost(chains, d0["fx"], d0["fy"], d0["cx"], d0["cy"],
                                                  d0["k1"], d0["k2"], d0["k3"], d0["k4"])),
            "cost_refined": float(r.fun), "n_chains": len(chains)}
    if verbose:
        print(f"[refine] circle R={R:.1f} centre=({cx:.1f},{cy:.1f}) | {len(chains)} chains")
        print(f"[refine] k1 {d0['k1']:+.4f} -> {k1:+.4f} | fx {d0['fx']:.1f} -> {fx:.1f} "
              f"| cost {info['cost_model']:.4f} -> {info['cost_refined']:.4f}")
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "results/ablation/21m/best.pt")
    ap.add_argument("--norm-stats", type=Path, default=ROOT / "out/dataset_meta/norm_stats.json")
    ap.add_argument("--frames", type=int, default=12, help="frames used for the objective")
    ap.add_argument("--samples", type=int, default=24, help="frames for the model's initial guess")
    ap.add_argument("--isotropic", action="store_true", default=True,
                    help="force fx=fy (real lenses are near-isotropic)")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "refined_calib.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    init = predict_params(args.video, args.ckpt, args.norm_stats, args.samples, device)
    d0 = dict(zip(LABEL_COLS, init))
    f0 = (d0["fx"] + d0["fy"]) / 2 if args.isotropic else d0["fx"]
    print(f"[init ] model: fx={d0['fx']:.1f} fy={d0['fy']:.1f} k1={d0['k1']:+.4f} "
          f"cx={d0['cx']:.1f} cy={d0['cy']:.1f}")

    # ---- collect edge chains once ----
    cap = cv2.VideoCapture(str(args.video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    chains = []
    for i in np.linspace(0, n - 1, args.frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            chains += edge_chains(f)
    cap.release()
    print(f"[edges] {len(chains)} chains from {args.frames} frames")
    if len(chains) < 20:
        sys.exit("too few edge chains — lower MIN_CHAIN or pick a scene with more structure")

    # ---- geometric constraint: the image circle pins fx once k1 is chosen ----
    R, cx, cy = measure_image_circle(args.video)
    print(f"[circle] R={R:.1f}px centre=({cx:.1f},{cy:.1f})  "
          f"| model implies r(90deg)={f0*(np.pi/2 + d0['k1']*(np.pi/2)**3):.1f}px")

    cost = lambda k: straightness_cost(chains, fx_from_circle(R, k), fx_from_circle(R, k),
                                       cx, cy, k)

    # 1-D sweep over k1; fx follows from the circle. Bounded below by the pole of the constraint
    # (k1 -> -1/theta_max^2 sends fx -> inf).
    ks = np.linspace(-0.24, 0.24, 241)
    costs = [cost(k) for k in ks]
    bk = float(ks[int(np.argmin(costs))])
    r = minimize(lambda v: cost(float(v[0])), [bk], method="Nelder-Mead",
                 options={"xatol": 1e-5, "fatol": 1e-10, "maxiter": 300})
    k1_r = float(r.x[0])
    fx_r = float(fx_from_circle(R, k1_r))
    print(f"[sweep ] k1={bk:+.4f} -> fx={fx_from_circle(R,bk):.1f}  cost={min(costs):.5f}")
    print(f"[refine] k1={k1_r:+.4f} -> fx={fx_r:.1f}  cost={r.fun:.5f}")

    out = {
        "video": str(args.video),
        "model_init": {c: float(v) for c, v in zip(LABEL_COLS, init)},
        "image_circle": {"R": R, "cx": cx, "cy": cy},
        "refined": {"k1": k1_r, "k2": 0.0, "k3": 0.0, "k4": 0.0,
                    "fx": fx_r, "fy": fx_r, "cx": float(cx), "cy": float(cy)},
        "cost_model_init": float(straightness_cost(chains, f0, f0, cx, cy, d0["k1"])),
        "cost_refined": float(r.fun),
        "n_chains": len(chains),
        "domain_px": DOMAIN,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
