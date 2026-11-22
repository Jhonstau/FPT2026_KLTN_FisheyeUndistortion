"""Render the Canny+Hough calibration figure: border detection -> undistortion.

Four panels, left to right:
  1. the raw fisheye frame
  2. the Canny rim edges with the fitted Hough circle and principal point drawn on
  3. undistorted using the Canny+Hough calibration
  4. undistorted using the manual-sweep calibration, as the reference

Panels 3 and 4 have Hough line segments drawn over them, so "did the lines come out straight" is
visible rather than asserted -- the same transform used to calibrate is used to check the result.

    python scripts/figure_classical.py                       # default frame
    python scripts/figure_classical.py --frame 600 --theta-max-deg 82
"""

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import classical_calib as cc  # noqa: E402
from reproject import build_map  # noqa: E402
from undistort import build_undistort_maps, undistort_frame  # noqa: E402

ROOT = SCRIPTS.parent


def hough_overlay(img, color=(0, 255, 0), thresh=90, min_len=140, max_gap=6, draw=True):
    """Draw HoughLinesP segments on a copy of `img`; returns (image, n_segments, total_length).

    Deliberately strict: the point of the overlay is to show that long world edges came out
    straight, and a permissive threshold buries that under hundreds of short fragments from
    foliage and texture. The counts still come from the same strict set, so they stay comparable
    between panels.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), cc.CANNY_LO, cc.CANNY_HI)
    lines = cv2.HoughLinesP(e, 1, np.pi / 360, threshold=thresh,
                            minLineLength=min_len, maxLineGap=max_gap)
    out = img.copy()
    if lines is None:
        return out, 0, 0.0
    seg = lines.reshape(-1, 4)
    if draw:
        for x1, y1, x2, y2 in seg:
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 1, cv2.LINE_AA)
    total = float(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]).sum())
    return out, len(seg), total


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=ROOT / "media" / "source_clip.mp4")
    ap.add_argument("--frame", type=int, default=600)
    ap.add_argument("--theta-max-deg", type=float, default=82.0,
                    help="ray angle at the rim; 82 deg is what this camera's manual calibration "
                         "implies (see CLASSICAL_CALIB.md)")
    ap.add_argument("--objective", choices=["plumb", "hough"], default="hough")
    ap.add_argument("--proj", choices=["stereographic", "rectilinear", "cylindrical"],
                    default="stereographic",
                    help="output surface. rectilinear makes every straight line straight but the "
                         "edges stretch to infinity; stereographic keeps the full wide field with "
                         "no stretch, at the cost of lines curving slightly (see 05_UNDISTORT.md)")
    ap.add_argument("--F", type=float, default=240.0,
                    help="output focal = the FOV knob for --proj. HIGHER is tighter. 240 fills "
                         "the frame the way figures/compare_three_options.png option 3 does; "
                         "~200 pulls back far enough to show the whole image circle on black")
    ap.add_argument("--fov-deg", type=float, default=150.0,
                    help="rectilinear only: full field of view of the output "
                         "(f_new = (size/2)/tan(fov/2)); ~180 is degenerate since a flat image "
                         "cannot hold it (tan -> inf)")
    ap.add_argument("--zoom", type=float, default=None,
                    help="rectilinear only: reproduce sweep_undistort.py exactly, where the OUTPUT "
                         "focal is fx*zoom for each calibration's own fx. zoom=1.0 is the "
                         "'normal-cam crop' that produced final_normalcam.mp4 -- straight lines, "
                         "no stretch, periphery cropped. Overrides --fov-deg")
    ap.add_argument("--lines", action="store_true",
                    help="overlay the Hough segments found after undistortion (off by default: "
                         "they make the correction itself harder to judge)")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "classical_undistort.png")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"could not read frame {args.frame} of {args.video}")
    H, W = frame.shape[:2]
    print(f"frame {args.frame}: {W}x{H}")

    # ---- cue 1: the border, in the 640 domain classical_calib works in ----
    d = cc.to_domain(frame)
    circ = cc.hough_image_circle(d)
    if circ is None:
        sys.exit("no image circle found")
    R, cx, cy = circ
    scale = W / float(cc.DOMAIN)                       # 640 domain -> native pixels
    print(f"Hough circle (640): R={R:.1f} c=({cx:.1f},{cy:.1f})  "
          f"-> native c=({cx*scale:.1f},{cy*scale:.1f})")

    # Overlay on a dimmed copy of the frame rather than a blank canvas: the point of this panel is
    # that the fitted circle lands ON the physical rim, which is only checkable against the image.
    rim = cc.rim_points(d)
    edge_vis = (cv2.cvtColor(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY),
                             cv2.COLOR_GRAY2BGR) * 0.45).astype(np.uint8)
    if len(rim):
        idx = rim.astype(int)
        edge_vis[idx[:, 1], idx[:, 0]] = (255, 255, 0)          # Canny rim points (cyan in RGB)
    cv2.circle(edge_vis, (int(round(cx)), int(round(cy))), int(round(R)), (0, 255, 0), 2)
    cv2.drawMarker(edge_vis, (int(round(cx)), int(round(cy))), (0, 128, 255),
                   cv2.MARKER_CROSS, 30, 3)

    # ---- cue 2: straightness -> the remaining parameters ----
    params, info = cc.estimate(frame, "hough", args.objective, optical_circle=True,
                               theta_max_deg=args.theta_max_deg)
    if params is None:
        sys.exit(f"estimate failed: {info}")
    k1_c, fx_c = float(params[0]), float(params[4])
    # classical_calib works in the 640 domain; focal and centre scale to native, k1 does not
    cal_classical = [k1_c, 0, 0, 0, fx_c * scale, fx_c * scale, cx * scale, cy * scale]
    cal_manual = [-0.04, 0, 0, 0, 250.0, 250.0, W / 2.0, H / 2.0]
    print(f"Canny+Hough (native): fx={cal_classical[4]:.1f} k1={k1_c:+.4f} "
          f"c=({cal_classical[6]:.1f},{cal_classical[7]:.1f})")
    print(f"manual sweep        : fx={cal_manual[4]:.1f} k1={cal_manual[0]:+.4f} "
          f"c=({cal_manual[6]:.1f},{cal_manual[7]:.1f})")

    # Both panels get the SAME output surface, so any difference between them is the calibration
    # and not the framing. Rectilinear goes through cv2.fisheye; the non-pinhole surfaces go
    # through reproject.build_map, which is also what produced figures/video/compare_three_options.
    panels = []
    if args.proj == "rectilinear":
        if args.zoom is not None:
            print(f"output: rectilinear, zoom={args.zoom} (f_new = fx*zoom, per calibration)")
        else:
            f_out = (W / 2.0) / np.tan(np.radians(args.fov_deg / 2.0))
            print(f"output: rectilinear, fov={args.fov_deg:.0f} deg -> f_new={f_out:.1f}")
    else:
        print(f"output: {args.proj}, F={args.F:.0f}")

    for name, cal in (("Canny+Hough", cal_classical), ("manual sweep", cal_manual)):
        if args.proj == "rectilinear":
            # zoom mode ties the output focal to each calibration's OWN fx, exactly as
            # sweep_undistort.undistort() does (Knew = fx*zoom). That is what makes the shipped
            # final_normalcam.mp4 look clean: output focal == input focal crops the periphery away
            # instead of trying to flatten it.
            fo = cal[4] * args.zoom if args.zoom is not None else f_out
            m1, m2, _ = build_undistort_maps(cal, size=W, f_new=fo)
            und = undistort_frame(frame, m1, m2)
        else:
            mx, my = build_map(W, H, cal[4], cal[0], args.proj, args.F,
                               cx=cal[6], cy=cal[7])
            und = cv2.remap(frame, mx, my, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
        vis, n, total = hough_overlay(und, draw=args.lines)
        panels.append((name, cal, vis, n, total))
        print(f"{name:>12}: {n} Hough segments, total length {total:.0f} px")

    # ---- figure ----
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    axes[0].imshow(rgb(frame))
    axes[0].set_title(f"1. fisheye input (frame {args.frame})", fontsize=11)

    axes[1].imshow(rgb(edge_vis))
    axes[1].set_title(f"2. Canny rim (cyan) + fitted Hough circle (green)\n"
                      f"R={R:.1f}  centre=({cx:.1f}, {cy:.1f})  [640 px domain]", fontsize=11)

    for ax, (name, cal, vis, n, total) in zip(axes[2:], panels):
        ax.imshow(rgb(vis))
        if args.proj != "rectilinear":
            framing = f"{args.proj}, F={args.F:.0f}"
        elif args.zoom is not None:
            framing = f"rectilinear, zoom={args.zoom:g}"
        else:
            framing = f"rectilinear {args.fov_deg:.0f}°"
        extra = f"   {n} Hough lines / {total/1000:.1f}k px" if args.lines else ""
        ax.set_title(f"{'3' if name == 'Canny+Hough' else '4'}. undistorted — {name}\n"
                     f"fx={cal[4]:.0f}  k1={cal[0]:+.3f}   [{framing}]{extra}",
                     fontsize=11)
    for ax in axes:
        ax.axis("off")

    if args.lines:
        sub = "green = Hough segments detected AFTER undistortion"
    elif args.proj == "rectilinear" and args.zoom is not None:
        sub = "rectilinear 'normal-cam' crop: straight lines + no stretch, periphery cropped away"
    elif args.proj == "rectilinear":
        sub = "rectilinear wide: straight lines + full field, but the edges stretch"
    else:
        sub = f"{args.proj}: full wide field + no stretch, but lines curve slightly"
    fig.suptitle(f"Fisheye undistortion from Canny + Hough calibration        ({sub})",
                 fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
