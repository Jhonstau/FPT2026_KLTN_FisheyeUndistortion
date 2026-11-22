"""
Street video, fixed camera: many-frame lens estimate from PolarCurveNet, then line refinement.

1. Sample N frames, resize to 640, unwrap around the image-circle centre, predict the 12 curve radii
   per frame. Median radius per angle over all frames -> one curve -> KB lens. A single frame's
   error is partly random; the camera never changes, so the median removes most of it.
2. Refine on automatic edge chains (calib_lines --auto logic: robust median fit, then refit on the
   straightest third), starting from the network's lens with the rim angle free. On this lens the
   lines pin the rim angle well: forced 3 deg off, the marked-line error grows from ~2.2 to ~9 px.
3. Score every estimate on the hand-marked lines (config/calib_street.json "lines"): RMS pixel distance
   from the clicks to the line's great circle, as calib_lines reports it. The marks are never used to
   fit steps 1-2, so this is a held-out score. The hand calibration fitted on those marks is the
   reference (its own fit error and leave-one-frame-out error are in the JSON).

Usage
-----
    python scripts/_tools/street_multiframe.py --ckpt models/kout/fisheye-polar-w1-v3a/best.pt \
        --video "../Street Video 1_rot20ccw_h264.mp4" --frames 300
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import calib_lines as cl  # noqa: E402
import model_polar as mp  # noqa: E402

ROOT = HERE.parents[1]


def lens_from_coef(c, s, circle):
    """640-domain curve coefficients -> calib_lines lens dict in the video's pixel domain."""
    p = mp.coef_to_params(torch.as_tensor(c, dtype=torch.float32).view(1, 5))[0].numpy()
    return {"fx": p[4] / s, "fy": p[5] / s, "cx": circle["cx"], "cy": circle["cy"], "k": p[:4].astype(float)}


def rim_deg(lens, R):
    return float(np.degrees(cl.invert(R / lens["fx"], lens["k"])))


def score(lens, P):
    e = cl.batch_pixel_err(P, lens)
    return float(np.sqrt(np.mean(e ** 2))), float(np.max(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--video", type=Path, default=ROOT.parent / "Street Video 1_rot20ccw_h264.mp4")
    ap.add_argument("--calib", type=Path, default=ROOT / "config" / "calib_street.json")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--refine-frames", type=int, default=40)
    ap.add_argument("--nk", type=int, default=2, help="k terms freed in the refinement")
    ap.add_argument("--out", type=Path, default=ROOT / "config" / "calib_street_polar.json")
    a = ap.parse_args()

    ref = json.load(open(a.calib))
    circle, W = ref["circle"], ref["width"]
    s = 640.0 / W
    marks = cl.to_batch([np.asarray(l["points"], float) for l in ref["lines"]])
    hand = ref["calibration"]
    hand_lens = {"fx": hand["fx"], "fy": hand["fy"], "cx": hand["cx"], "cy": hand["cy"],
                 "k": np.array([hand["k1"], hand["k2"], hand["k3"], hand["k4"]])}

    model = mp.load(a.ckpt)
    centre = (circle["cx"] * s, circle["cy"] * s)
    frames = cl.sample_frames(a.video, a.frames)
    polar = np.stack([mp.to_polar(cv2.resize(f, (640, 640), interpolation=cv2.INTER_AREA), centre) for f in frames])
    with torch.no_grad():
        radii = torch.cat([model.radii(mp.normalise(polar[i:i + 64])) for i in range(0, len(polar), 64)])
    ls = mp.ls_layer if model.ls_fp16 else (lambda r: r.float() @ mp.PINV.T)
    coefs = ls(radii)
    per_frame = [lens_from_coef(c, s, circle) for c in coefs]
    pf_scores = np.array([score(L, marks)[0] for L in per_frame])
    pf_rims = np.array([rim_deg(L, circle["R"]) for L in per_frame])
    med = lens_from_coef(ls(radii.median(0).values.view(1, -1))[0], s, circle)

    chains_frames = frames[:: max(1, len(frames) // a.refine_frames)][:a.refine_frames]
    chains = [ch for fr in chains_frames for ch in cl.edge_chains(fr, circle, min_len=0.12 * circle["R"])]
    # Rim left free: on this lens the lines pin it well (forcing it 3 deg off costs ~7 px on the marks).
    # Starts: the network's curve refitted to the nk-term model (its k1..k4 alone are not identifiable, so
    # keeping only its first nk terms gives a different curve), plus equidistant lenses at several rims.
    # Each start runs the full robust procedure; the lens with the lowest median error over ALL chains wins.
    f0 = circle["R"] / 1.6
    th = np.linspace(1e-3, np.radians(rim_deg(med, circle["R"])), 200)
    A = np.stack([th ** (2 * j + 1) for j in range(a.nk + 1)], 1)
    c = np.linalg.lstsq(A, med["fx"] * cl.kb_r(th, med["k"]), rcond=None)[0]       # r = f (th + k1 th^3 + ...)
    starts = [[c[0] / f0] + list(c[1:] / c[0] / np.asarray(cl.K_SCALE[:a.nk]))]
    starts += [[circle["R"] / np.radians(r) / f0] + [0.0] * a.nk for r in (rim_deg(med, circle["R"]), 75, 85, 95, 105)]
    P_all = cl.to_batch(chains)
    best = None
    for x0 in starts:
        L, x, _ = cl.fit(chains, circle, a.nk, agg="median", x0=x0)
        for _ in range(3):
            e = cl.batch_pixel_err(P_all, L)
            keep = [p for p, ei in zip(chains, e) if ei <= np.percentile(e, 33)]
            L, x, _ = cl.fit(keep, circle, a.nk, agg="mean", x0=x)
        chain_err = float(np.median(cl.batch_pixel_err(P_all, L)))
        if best is None or chain_err < best[0]:
            best = (chain_err, L, keep)
    _, ref_lens, keep = best

    rows = [("Hand calibration (fitted on these marks)", hand_lens),
            ("Polar model, median over frames", med),
            ("Polar model + line refinement", ref_lens)]
    print(f"{len(frames)} frames, {marks.shape[0]} marked lines, {len(keep)} edge chains kept for refinement")
    print(f"single frame: marked-line RMS median {np.median(pf_scores):.2f} px "
          f"(10th-90th pct {np.percentile(pf_scores, 10):.2f}-{np.percentile(pf_scores, 90):.2f}); "
          f"rim angle {np.median(pf_rims):.1f} deg (spread {np.percentile(pf_rims, 10):.1f}-{np.percentile(pf_rims, 90):.1f})")
    print(f"hand calibration held-out (leave one frame out): {hand.get('held_out_px')}")
    out = {"video": str(a.video), "frames": len(frames), "single_frame_rms_px": {
        "median": float(np.median(pf_scores)), "p10": float(np.percentile(pf_scores, 10)),
        "p90": float(np.percentile(pf_scores, 90))}, "single_frame_rim_deg": {
        "median": float(np.median(pf_rims)), "p10": float(np.percentile(pf_rims, 10)),
        "p90": float(np.percentile(pf_rims, 90))}, "estimates": {}}
    for name, L in rows:
        rms, mx = score(L, marks)
        out["estimates"][name] = {"marked_line_rms_px": rms, "marked_line_max_px": mx,
                                  "rim_deg": rim_deg(L, circle["R"]), "fx": float(L["fx"]),
                                  "k": [float(v) for v in L["k"]]}
        print(f"  {name:45s} RMS {rms:5.2f} px  max {mx:5.2f} px  rim {rim_deg(L, circle['R']):5.1f} deg  fx {L['fx']:.1f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    cl.check_image(frames[:: max(1, len(frames) // 3)][:3], ref_lens, a.out.with_suffix(".check.jpg"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
