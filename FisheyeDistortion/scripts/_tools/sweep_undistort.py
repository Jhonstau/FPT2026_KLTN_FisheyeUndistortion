"""
Manual fisheye calibration by parameter sweep (human-in-the-loop).

No model, no training: render the SAME real frame undistorted with cv2.fisheye over a grid of
(focal fx, distortion k1) values, tiled into a labeled contact sheet. You eyeball which tile
straightens the scene best, then run with --pick "fx,k1" to render the whole video.

cv2.fisheye undistortImage(distorted, K, D, Knew): K=[[fx,0,cx],[0,fy,cy],[0,0,1]], D=[k1,k2,k3,k4].
We sweep fx (=fy) and k1 (dominant term), keep cx,cy at the image centre, and set the output
focal = fx so the centre keeps its scale and the frame fills (not a tiny blob).
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIDEO = Path(os.environ.get("FISHEYE_VIDEO", ROOT / "media" / "source_clip.mp4"))
OUT_DIR = ROOT / "out" / "video_undistort"

# Sweep ranges (640px-equiv intrinsics scale up to native automatically below)
FOCALS = [160, 190, 220, 250, 280, 310]      # rows
K1S = [-0.08, -0.04, 0.0, 0.04]              # cols (cv2.fisheye k1)
TILE = 360                                    # contact-sheet tile size
SHEET_ZOOM = 0.5                              # <1 => full corrected FOV visible (periphery + black borders)


def undistort(frame, fx, k1, zoom=1.0):
    h, w = frame.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1.0]], np.float64)
    D = np.array([[k1], [0.0], [0.0], [0.0]], np.float64)
    Knew = np.array([[fx * zoom, 0, cx], [0, fx * zoom, cy], [0, 0, 1.0]], np.float64)
    return cv2.fisheye.undistortImage(frame, K, D, Knew=Knew, new_size=(w, h))


def get_frame(idx):
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("could not read frame")
    return f


def make_sheet(frame_idx):
    frame = get_frame(frame_idx)
    rows = []
    for fx in FOCALS:
        row = []
        for k1 in K1S:
            out = undistort(frame, fx, k1, zoom=SHEET_ZOOM)  # full FOV: inner + outer visible
            out = cv2.resize(out, (TILE, TILE))
            cv2.putText(out, f"fx={fx} k1={k1:+.2f}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
            row.append(out)
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"sweep_frame{frame_idx}.png"
    cv2.imwrite(str(p), sheet)
    # also a clean reference of the raw frame
    cv2.imwrite(str(OUT_DIR / f"raw_frame{frame_idx}.png"), cv2.resize(frame, (TILE * 2, TILE * 2)))
    print(f"[sheet] {len(FOCALS)}x{len(K1S)} grid -> {p}")
    print(f"  rows fx   = {FOCALS}")
    print(f"  cols k1   = {K1S}")
    print("  pick the straightest tile, then: python sweep_undistort.py --pick fx,k1")


def render_video(fx, k1, zoom=1.0):
    cap = cv2.VideoCapture(str(VIDEO))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "full" if zoom < 1.0 else "crop"
    out_path = OUT_DIR / f"undistorted_fx{fx}_k1{k1:+.2f}_{tag}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        writer.write(undistort(f, fx, k1, zoom=zoom))
    writer.release()
    cap.release()
    json.dump({"fx": fx, "k1": k1, "zoom": zoom}, open(OUT_DIR / "picked.json", "w"), indent=2)
    print(f"[video] {n} frames (zoom={zoom}) -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=600, help="frame index for the contact sheet")
    ap.add_argument("--pick", type=str, default=None, help="'fx,k1' to render the full video")
    ap.add_argument("--zoom", type=float, default=1.0, help="<1 keeps full FOV (black borders, stretched edges); 1.0 = normal-cam crop")
    args = ap.parse_args()
    if args.pick:
        fx_s, k1_s = args.pick.split(",")
        render_video(float(fx_s), float(k1_s), zoom=args.zoom)
    else:
        make_sheet(args.frame)


if __name__ == "__main__":
    main()
