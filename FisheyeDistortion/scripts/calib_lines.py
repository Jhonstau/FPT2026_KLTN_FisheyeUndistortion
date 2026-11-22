"""
Calibrate any fisheye camera (Kannala-Brandt) from lines that are straight in the world.

Same cost as line_marker.html: every point becomes a ray on the unit sphere; a straight world line
maps to a great circle, so the rays of one line should lie on a plane through the origin. Each line's
best plane is fitted, its great circle is projected back through the lens, and the error is the
pixel distance from the marked points to it (valid past 90 deg). The lens curve must keep rising up
to the image-circle rim (no folded solutions).

Two inputs:
  --marks lines_x.json   lines clicked in line_marker.html (preferred: a person picked real lines)
  --auto  video.mp4      no marks: long edge chains from many frames, robust fit (median), then
                         refit on the chains that come out straight. A preliminary estimate only -
                         trees and curved objects can bias it; confirm with marked lines.

Output: a JSON in the line_marker format (calibration + domain_640 block), usable by
undistort_video.py --calib and loadable in line_marker.html, plus a check image.

Usage
-----
    python calib_lines.py --marks ../out/lines_street.json --model 2 --out ../config/calib_street.json
    python calib_lines.py --auto "../../Street Video 1_rot20ccw.mp4" --model 2 --out ../config/calib_street_auto.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

K_SCALE = (0.1, 0.05, 0.02, 0.005)     # optimiser step per k, so all parameters move comparably


# ── KB model ─────────────────────────────────────────────────────────────────

def kb_r(t, k):
    t2 = t * t
    return t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def kb_d(t, k):
    t2 = t * t
    return 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])))


def invert(r, k, iters=30):
    t = np.array(r, float)
    for _ in range(iters):
        d = kb_d(t, k)
        d = np.where(np.abs(d) < 1e-6, 1e-6, d)
        t = np.clip(t - (kb_r(t, k) - r) / d, 0.0, 3.1)
    return t


def rays(pts, c):
    nx, ny = (pts[:, 0] - c["cx"]) / c["fx"], (pts[:, 1] - c["cy"]) / c["fy"]
    t = invert(np.hypot(nx, ny), c["k"])
    ph = np.arctan2(ny, nx)
    return np.stack([np.sin(t) * np.cos(ph), np.sin(t) * np.sin(ph), np.cos(t)], 1)


def line_eigs(pts, c):
    v = rays(pts, c)
    return np.linalg.eigvalsh(v.T @ v)            # ascending


def line_ratio(pts, c):
    l3, l2, _ = line_eigs(pts, c)
    return np.sqrt(max(l3, 0.0) / max(l2, 1e-12))


def line_error_deg(pts, c):
    l3 = line_eigs(pts, c)[0]
    return np.degrees(np.sqrt(max(l3, 0.0) / len(pts)))


def monotonic_to(k, t_max):
    t = np.linspace(0.0, t_max, 300)
    return bool(np.all(kb_d(t, k) > 0))


# ── fitting ──────────────────────────────────────────────────────────────────

def unpack(v, o):
    i = 0 if o["rim"] else 1
    k = np.zeros(4)
    k[:o["nk"]] = np.asarray(v[i:i + o["nk"]]) * np.asarray(K_SCALE[:o["nk"]])
    fx = o["R"] / kb_r(o["rim"], k) if o["rim"] else v[0] * o["f0"]
    i += o["nk"]
    fy = v[i] * o["f0"] if o["free_fy"] else fx
    i += o["free_fy"]
    cx, cy = (o["cx"] + v[i] * 20, o["cy"] + v[i + 1] * 20) if o["free_c"] else (o["cx"], o["cy"])
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "k": k}


def batch_ratios(P, c):
    """P: (n_lines, n_points, 2) -> per-line ratio, all lines at once."""
    ok = ~np.isnan(P[..., 0])
    v = rays(np.nan_to_num(P).reshape(-1, 2), c).reshape(P.shape[0], P.shape[1], 3) * ok[..., None]
    ev = np.linalg.eigvalsh(np.einsum("lni,lnj->lij", v, v))
    return np.sqrt(np.clip(ev[:, 0], 0, None) / np.clip(ev[:, 1], 1e-12, None))


def project(v, c):
    """Unit rays (..., 3) -> image pixels (..., 2)."""
    t = np.arccos(np.clip(v[..., 2], -1, 1))
    ph = np.arctan2(v[..., 1], v[..., 0])
    r = kb_r(t, c["k"])
    return np.stack([c["cx"] + c["fx"] * r * np.cos(ph), c["cy"] + c["fy"] * r * np.sin(ph)], -1)


def batch_pixel_err(P, c):
    """Per-line RMS distance (pixels) from the marked points to the line's best great circle,
    projected back into the image. Unlike the angle ratio (biased to small fx) or the angle error
    (biased to large fx), this is measured where the clicks were made, so it is unbiased.
    P is a padded batch (see to_batch): NaN rows are padding."""
    ok = ~np.isnan(P[..., 0])
    v = rays(np.nan_to_num(P).reshape(-1, 2), c).reshape(P.shape[0], P.shape[1], 3) * ok[..., None]
    _, vec = np.linalg.eigh(np.einsum("lni,lnj->lij", v, v))
    n = vec[:, :, 0][:, None, :]                                  # plane normal per line
    q = v - np.sum(v * n, -1, keepdims=True) * n
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    d2 = np.where(ok, np.sum((project(q, c) - np.nan_to_num(P)) ** 2, -1), 0.0)
    return np.sqrt(d2.sum(1) / ok.sum(1))


def to_batch(lines, n_max=24):
    """Stack lines of different lengths into one (n_lines, n, 2) array, NaN-padded. Only real
    points are used - interpolating between clicks would cut inside the curve and bias the fit
    towards straighter lenses. Long chains are thinned to n_max of their own points."""
    lines = [np.asarray(p, float) for p in lines]
    lines = [p[np.linspace(0, len(p) - 1, n_max).astype(int)] if len(p) > n_max else p for p in lines]
    n = max(len(p) for p in lines)
    out = np.full((len(lines), n, 2), np.nan)
    for i, p in enumerate(lines):
        out[i, :len(p)] = p
    return out


def line_normals(P, c):
    ok = ~np.isnan(P[..., 0])
    v = rays(np.nan_to_num(P).reshape(-1, 2), c).reshape(P.shape[0], P.shape[1], 3) * ok[..., None]
    return np.linalg.eigh(np.einsum("lni,lnj->lij", v, v))[1][:, :, 0]


def group_err(P, groups, c, R, frames):
    """Lines in one group are parallel in the world, so their great-circle planes share one
    direction (the vanishing direction); different groups are perpendicular in the world. Both
    are angles; times the rim radius they are on the same pixel-like scale as the line error.
    This is what fixes the zoom that straight lines alone leave open. Per frame: the camera
    turns between frames, so the vanishing directions do too."""
    n = line_normals(P, c)
    terms = []
    for fr in np.unique(frames):
        vps = []
        for g in sorted(set(groups[frames == fr]) - {0}):
            ng = n[(groups == g) & (frames == fr)]
            if len(ng) < 2:
                continue
            vp = np.linalg.eigh(ng.T @ ng)[1][:, 0]
            vps.append(vp)
            terms += list(R * np.arcsin(np.clip(np.abs(ng @ vp), 0, 1)))
        for a in range(len(vps)):
            for b in range(a + 1, len(vps)):
                terms.append(R * np.arcsin(min(1.0, abs(float(vps[a] @ vps[b])))))
    return np.array(terms)


def cost(v, o, P, agg, groups=None, frames=None):
    c = unpack(v, o)
    if not (1 < c["fx"] < 1e5) or c["fy"] <= 1:
        return 1e6
    t_rim = float(invert(o["R"] / c["fx"], c["k"]))
    if abs(kb_r(t_rim, c["k"]) - o["R"] / c["fx"]) > 1e-3 or t_rim > 2.0             or not monotonic_to(c["k"], min(t_rim + 0.05, 2.0)):
        return 1e6
    e = batch_pixel_err(P, c)
    if agg == "median":
        return float(np.median(e))
    total = np.mean(e * e)
    if groups is not None and np.any(groups > 0):
        ge = group_err(P, groups, c, o["R"], frames)
        if len(ge):
            total += np.mean(ge * ge)
    return float(np.sqrt(total))


def fit(lines, circle, nk=2, free_c=False, free_fy=False, agg="mean", x0=None, groups=None, rim_deg=None,
        frames=None):
    """groups: per-line int (0 = none, 1/2/3 = parallel set). rim_deg: known half-angle at the rim
    (from the lens spec), which fixes fx directly."""
    o = {"nk": nk, "free_c": free_c, "free_fy": int(free_fy), "R": circle["R"],
         "cx": circle["cx"], "cy": circle["cy"], "f0": circle["R"] / 1.6,
         "rim": np.radians(rim_deg) if rim_deg else None}
    g = None if groups is None else np.asarray(groups, int)
    fr = np.zeros(len(lines)) if frames is None else np.asarray(frames, float)
    tail = [0.0] * nk + ([1.0] if free_fy else []) + ([0.0, 0.0] if free_c else [])
    starts = [x0] if x0 is not None else []
    if x0 is None:
        if o["rim"]:
            starts.append(tail)
        for rim_start in ([] if o["rim"] else (75, 85, 95, 105, 115)):   # equidistant, rim at this angle
            f = circle["R"] / np.radians(rim_start) / o["f0"]
            starts.append([f] + tail[:nk] + ([f] if free_fy else []) + ([0.0, 0.0] if free_c else []))
    P = to_batch(lines)
    best = None
    for s in starts:
        r = minimize(cost, s, args=(o, P, agg, g, fr), method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x, o), best.x, float(best.fun)


# ── image circle and automatic edge chains ───────────────────────────────────

def detect_circle(frames, black=12):
    boxes = []
    for f in frames:
        ys, xs = np.nonzero(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) > black)
        boxes.append((xs.min(), xs.max(), ys.min(), ys.max()))
    x0, x1, y0, y1 = np.median(np.array(boxes, float), 0)
    return {"cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "R": max(x1 - x0, y1 - y0) / 2}


def edge_chains(frame, circle, min_len, max_chains=80):
    g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    hi, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    e = cv2.Canny(g, 0.5 * hi, hi)
    yy, xx = np.mgrid[:e.shape[0], :e.shape[1]]
    e[np.hypot(xx - circle["cx"], yy - circle["cy"]) > circle["R"] * 0.95] = 0
    cs, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in sorted(cs, key=len, reverse=True)[:max_chains * 3]:
        p = c.reshape(-1, 2).astype(float)
        # a contour of a thin edge runs out and back: keep one pass, and drop closed blobs
        p = p[: len(p) // 2 + 1] if np.linalg.norm(p[0] - p[-1]) < 3 else p
        if len(p) < min_len or np.linalg.norm(p[0] - p[-1]) < 0.6 * min_len:
            continue
        out.append(p[np.linspace(0, len(p) - 1, 24).astype(int)])
        if len(out) >= max_chains:
            break
    return out


def sample_frames(video, n):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(total * 0.02, total * 0.98, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    return frames


# ── check image ──────────────────────────────────────────────────────────────

def perspective(frame, c, fov=120.0, yaw=0.0, size=520):
    f = (size / 2) / np.tan(np.radians(fov / 2))
    xs = np.arange(size) - size / 2 + 0.5
    xv, yv = np.meshgrid(xs, xs)
    d = np.stack([xv / f, yv / f, np.ones_like(xv)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    cy_, sy_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    d = d @ np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]]).T
    t = np.arccos(np.clip(d[..., 2], -1, 1))
    ph = np.arctan2(d[..., 1], d[..., 0])
    r = kb_r(t, c["k"])
    mx = (c["cx"] + c["fx"] * r * np.cos(ph)).astype(np.float32)
    my = (c["cy"] + c["fy"] * r * np.sin(ph)).astype(np.float32)
    return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def check_image(frames, c, path):
    rows = []
    for f in frames:
        small = cv2.resize(f, (520, 520), interpolation=cv2.INTER_AREA)
        rows.append(np.hstack([small] + [perspective(f, c, 100, yaw) for yaw in (-55, 0, 55)]))
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--marks", type=Path)
    src.add_argument("--auto", type=Path)
    ap.add_argument("--video", type=Path, help="with --marks: video for the check image")
    ap.add_argument("--model", type=int, default=2, choices=[1, 2, 3, 4], help="number of k terms")
    ap.add_argument("--free-center", action="store_true")
    ap.add_argument("--free-fy", action="store_true")
    ap.add_argument("--frames", type=int, default=40, help="--auto: frames sampled")
    ap.add_argument("--rim-deg", type=float, default=None,
                    help="known half-angle at the image-circle rim (lens spec, e.g. 95 for 190 deg)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.marks:
        m = json.load(open(args.marks))
        W, H, circle = m["width"], m["height"], m["circle"]
        lines = [np.asarray(l["points"], float) for l in m["lines"]]
        frames_of = [l["frame"] for l in m["lines"]]
        groups = np.array([l.get("group", 0) for l in m["lines"]], int)
        c, x, f = fit(lines, circle, args.model, args.free_center, args.free_fy, groups=groups, rim_deg=args.rim_deg,
                      frames=frames_of)
        how = f"{len(lines)} marked lines"
        check_frames = sample_frames(args.video, 3) if args.video else []
    else:
        frames = sample_frames(args.auto, args.frames)
        H, W = frames[0].shape[:2]
        circle = detect_circle(frames)
        lines = [ch for fr in frames for ch in edge_chains(fr, circle, min_len=0.12 * circle["R"])]
        print(f"[auto] {len(frames)} frames, circle {circle}, {len(lines)} edge chains")
        # robust start (median over all chains), then keep the straightest third and refit
        c, x, f = fit(lines, circle, args.model, args.free_center, args.free_fy, agg="median", rim_deg=args.rim_deg)
        for it in range(3):
            e = batch_pixel_err(to_batch(lines), c)
            keep = [p for p, ei in zip(lines, e) if ei <= np.percentile(e, 33)]
            c, x, f = fit(keep, circle, args.model, args.free_center, args.free_fy, agg="mean", x0=x, rim_deg=args.rim_deg)
            print(f"[auto] pass {it + 1}: {len(keep)} chains, mean ratio {f:.4f}, fx {c['fx']:.1f}, k {np.round(c['k'], 4)}")
        lines, frames_of = keep, None
        how = f"auto: {len(keep)} straightest edge chains of {args.frames} frames (preliminary)"
        check_frames = frames[:: max(1, len(frames) // 3)][:3]

    err = list(batch_pixel_err(to_batch(lines), c))
    held = None
    if frames_of and len(set(frames_of)) >= 3:       # leave one frame out
        held = []
        for fr in sorted(set(frames_of)):
            tr = [p for p, q in zip(lines, frames_of) if q != fr]
            gtr = np.array([gi for gi, q in zip(groups, frames_of) if q != fr], int)
            cc, _, _ = fit(tr, circle, args.model, args.free_center, args.free_fy, x0=x, groups=gtr, rim_deg=args.rim_deg,
                           frames=[q for q in frames_of if q != fr])
            held += list(batch_pixel_err(to_batch([p for p, q in zip(lines, frames_of) if q == fr]), cc))
        held = float(np.mean(held))

    t_rim = float(np.degrees(invert(circle["R"] / c["fx"], c["k"])))
    s = 640.0 / max(W, H)
    out = {"source": str(args.marks or args.auto), "width": W, "height": H, "circle": circle,
           "calibration": {"model": "Kannala-Brandt (cv2.fisheye)", "solved": how,
                           "zoom_fixed_by": ("rim angle %.1f deg" % args.rim_deg) if args.rim_deg else
                                            ("parallel line groups" if args.marks and np.any(groups > 0) else
                                             "nothing: fx and k are one member of a family that straightens lines equally"),
                           "fx": c["fx"], "fy": c["fy"], "cx": c["cx"], "cy": c["cy"],
                           "k1": c["k"][0], "k2": c["k"][1], "k3": c["k"][2], "k4": c["k"][3],
                           "half_angle_at_rim_deg": t_rim,
                           "line_error_px": {"rms": float(np.sqrt(np.mean(np.square(err)))), "max": float(np.max(err))},
                           "held_out_px": held,
                           "domain_640": {"fx": c["fx"] * s, "fy": c["fy"] * s, "cx": c["cx"] * s,
                                          "cy": c["cy"] * s, "note": "square frame resized to 640 x 640"}}}
    if args.marks:
        out["lines"] = m["lines"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    if check_frames:
        check_image(check_frames, c, args.out.with_suffix(".check.jpg"))
    print(json.dumps(out["calibration"], indent=1))


if __name__ == "__main__":
    main()
