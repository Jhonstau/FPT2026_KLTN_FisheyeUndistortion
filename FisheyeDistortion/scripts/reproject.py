"""
Re-project the real fisheye to a chosen output surface (rectilinear / stereographic / cylindrical / panini).

Uses the SAME hand-calibrated fisheye params (cv2.fisheye: fx, k1) found by the sweep, but maps
to a non-pinhole output so the wide periphery doesn't blow up like rectilinear does.

For each output pixel we get a ray (theta from optical axis, azimuth phi), then send that ray
back through the fisheye forward model  r_src = fx * theta * (1 + k1*theta^2)  to sample the source.
Projections differ only in how output pixel -> theta:
    rectilinear  : theta = atan(rho)          (all straight lines straight, edges explode)
    stereographic: theta = 2*atan(rho/2)      (conformal: natural shapes, mild edge stretch)
    cylindrical  : verticals straight, horizontal wraps around a cylinder
    panini       : verticals straight AND no edge smear -- the compromise (see below)
where rho = pixel radius / F (F = output focal = fov knob).

Why panini: rectilinear's edge stretch is not a calibration error, it is r = F*tan(theta).
Local anisotropy is sec(theta) and area magnification sec^3(theta), so at 80 deg off-axis a
shape is smeared 5.8x and blown up 191x -- with perfect calibration. Stereographic is conformal
(anisotropy exactly 1.0 everywhere) but bends straight lines. Panini projects from a point
*behind* the sphere centre onto a cylinder, which keeps verticals straight and the horizon
straight while staying close to conformal off-axis. `d` is that viewpoint offset, and the
horizontal mapping is  x = (d+1)*sin(phi)/(d+cos(phi)):
    d = 0    -> exactly rectilinear, x = tan(phi)  (verified bit-identical to that branch)
    d = 1    -> Panini proper, x = 2*tan(phi/2), i.e. stereographic-like horizontally
    d -> inf -> x = sin(phi), an orthographic squeeze. NOT the cylindrical branch, which is
                x = phi and stays a separate --proj cylindrical.
Useful range is about d = 0.5 .. 2; past that the sides visibly compress.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
VIDEO = Path(os.environ.get("FISHEYE_VIDEO", ROOT / "media" / "source_clip.mp4"))
OUT_DIR = ROOT / "out" / "video_undistort"


def build_map(w, h, fx, k1, proj, F, cx=None, cy=None, panini_d=1.0):
    """Output pixel -> source fisheye pixel, for the chosen output surface.

    `cx, cy` is the SOURCE fisheye centre (the lens's principal point). It defaults to the image
    centre, which is what the manual sweep assumed, but a measured centre should be passed when
    one is available -- an off-centre lens otherwise shears the whole reprojection. The output
    surface stays centred on the output image either way.
    """
    if cx is None:
        cx = w / 2.0
    if cy is None:
        cy = h / 2.0
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xn = (u - w / 2.0) / F
    yn = (v - h / 2.0) / F

    if proj == "rectilinear":
        rho = np.hypot(xn, yn)
        theta = np.arctan(rho)
        phi = np.arctan2(yn, xn)
    elif proj == "stereographic":
        rho = np.hypot(xn, yn)
        theta = 2.0 * np.arctan(rho / 2.0)
        phi = np.arctan2(yn, xn)
    elif proj == "cylindrical":
        # horizontal = azimuth angle, vertical = height on the cylinder
        a = xn                                   # longitude (rad)
        X = np.sin(a); Z = np.cos(a); Y = yn     # ray direction
        norm = np.sqrt(X * X + Y * Y + Z * Z)
        theta = np.arccos(np.clip(Z / norm, -1, 1))
        phi = np.arctan2(Y, X)
    elif proj == "panini":
        # Forward is  xn = S*sin(a),  yn = S*tan(elev),  S = (d+1)/(d+cos a).
        # Invert for the azimuth a: (d+1)sin a - xn*cos a = xn*d, which is
        # M*sin(a - alpha) = xn*d  with  M = hypot(d+1, xn),  alpha = atan2(xn, d+1).
        d = float(panini_d)
        M = np.hypot(d + 1.0, xn)
        a = np.arctan2(xn, d + 1.0) + np.arcsin(np.clip(xn * d / M, -1.0, 1.0))
        S = (d + 1.0) / (d + np.cos(a))
        # ray = (sin a, tan(elev), cos a); the horizontal part is already unit length,
        # so the vertical coordinate rides on it directly -- this is what keeps verticals straight
        X = np.sin(a); Z = np.cos(a); Y = yn / S
        norm = np.sqrt(X * X + Y * Y + Z * Z)
        theta = np.arccos(np.clip(Z / norm, -1, 1))
        phi = np.arctan2(Y, X)
    else:
        raise ValueError(proj)

    theta_d = theta * (1.0 + k1 * theta ** 2)    # fisheye forward model (cv2.fisheye, k1 only)
    r_src = fx * theta_d
    map_x = (cx + r_src * np.cos(phi)).astype(np.float32)
    map_y = (cy + r_src * np.sin(phi)).astype(np.float32)
    # invalidate rays that bend past the hemisphere
    bad = theta > (np.pi / 2)
    map_x[bad] = -1; map_y[bad] = -1
    return map_x, map_y


def get_frame(idx):
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, f = cap.read(); cap.release()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx", type=float, default=250.0)
    ap.add_argument("--k1", type=float, default=-0.04)
    ap.add_argument("--proj", type=str, default=None,
                    choices=["rectilinear", "stereographic", "cylindrical", "panini"],
                    help="render the full video in this projection; omit to make a comparison still")
    ap.add_argument("--F", type=float, default=170.0, help="output focal (lower = wider FOV)")
    ap.add_argument("--panini-d", type=float, default=1.0,
                    help="panini viewpoint offset: 0 = rectilinear, 1 = Panini proper, large = cylindrical")
    ap.add_argument("--frame", type=int, default=600)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    cap.release()

    if args.proj is None:
        f = get_frame(args.frame)
        tiles = []
        for proj in ["rectilinear", "stereographic", "panini", "cylindrical"]:
            mx, my = build_map(w, h, args.fx, args.k1, proj, args.F, panini_d=args.panini_d)
            out = cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            out = cv2.resize(out, (540, 540))
            cv2.putText(out, proj, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            tiles.append(out)
        cv2.imwrite(str(OUT_DIR / f"compare_F{int(args.F)}.png"), np.hstack(tiles))
        print(f"[still] -> {OUT_DIR / f'compare_F{int(args.F)}.png'}")
    else:
        mx, my = build_map(w, h, args.fx, args.k1, args.proj, args.F, panini_d=args.panini_d)
        out_path = OUT_DIR / f"{args.proj}_fx{int(args.fx)}_F{int(args.F)}.mp4"
        cap = cv2.VideoCapture(str(VIDEO))
        wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            wr.write(cv2.remap(fr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
        wr.release(); cap.release()
        json.dump(vars(args), open(OUT_DIR / "picked.json", "w"), indent=2)
        print(f"[video] {n} frames -> {out_path}")


if __name__ == "__main__":
    main()
