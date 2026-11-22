"""
Undistortion sweep: every model's output next to the reference, on synthetic and real fisheye images.

Two figures:
  out/undistort_sweep_v1_levels.jpg  five v1 synthetic test images at five distortion levels (half-angle of
                                     the true lens at the image-circle rim: images nearest the 5th, 27.5th,
                                     50th, 72.5th and 95th percentile, brightest of the 15 nearest)
  out/undistort_sweep_real.jpg       three WoodScape images (v1 test, KB fits as labels) and three random
                                     street-video frames (reference: the hand calibration from marked lines)

v1 and WoodScape rows use the saved test predictions (the ones every reported number comes from); street
frames are predicted here.

Each tile is rectilinear correction (WoodScape, ICCV 2019, Sec. 2.2 / Fig. 4a) with
cv2.fisheye.initUndistortRectifyMap: the only correction in which every straight line stays straight.
Each tile is scaled on its own so its content's longer side fills TILE_PX (user, 2026-11-01: small
outputs were hard to see), so tile sizes are not comparable between tiles; nothing is cropped up to
CAP_DEG from the axis. A flat image cannot reach 90 deg (that ray lands at infinity), which is the field-of-view loss
WoodScape describes; content past CAP_DEG is the only part left out. Under each tile: grid px against
the reference and PSNR (640 px, 90 deg pinhole view, as in scripts/_tools/image_metrics.py).

Usage
-----
    python scripts/_tools/undistort_sweep.py
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib.font_manager
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(HERE)]
import calib_lines as cl  # noqa: E402
import image_metrics as im  # noqa: E402
from curv_loss import grid_px  # noqa: E402
from dataset import build_transforms  # noqa: E402
from model_dino import build_dino  # noqa: E402
import model_polar as mp  # noqa: E402
from predictor import Predictor  # noqa: E402
from undistort import params_to_KD  # noqa: E402

C = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
V1 = Path("D:/Code Stuffs/KLTN/dataset/test")
VIDEO = ROOT.parent / "Street Video 1_rot20ccw_h264.mp4"
K = ROOT / "models" / "kout"
TILE_PX = 2000                            # longer side of a row's canvas: the widest tile in the row fills it
CAP_DEG = 80.0                            # widest ray shown; at 80 deg the edge is stretched ~33x already
GAP, PAD_TOP, PAD_LEFT, CAPTION = 48, 300, 700, 150
BG, INK, INK2 = (255, 255, 255), (27, 27, 26), (95, 94, 90)
# column title, checkpoint, label stats it was trained with, saved v1-test predictions, kind
MODELS = [
    ("DINOv2 run_1\n(v1 dataset)", K / "fisheye-dinov2-s14-grid-loss/best.pt", ROOT / "config/norm_stats.json",
     K / "fisheye-dinov2-s14-grid-loss/predictions.csv", "dino"),
    ("TinyViT-21M run_1\n(v1 dataset, grid loss)", K / "fisheye-tinyvit-21m-grid-loss/best.pt", ROOT / "config/norm_stats.json",
     K / "fisheye-tinyvit-21m-grid-loss/predictions.csv", "predictor"),
    ("TinyCNN-224 run_1\n(v1 dataset)", ROOT / "models/tinycnn_224/best.pt", ROOT / "config/norm_stats.json",
     ROOT / "models/tinycnn_224/predictions.csv", "predictor"),
    ("DINOv2 run_2\n(v3 A dataset)", K / "fisheye-dinov2-s14-v3-a/best.pt", K / "fisheye-v3-dataset/A/norm_stats.json",
     K / "fisheye-v3-eval/pred_v3-A_on_v1.csv", "dino"),
    ("DINOv2 run_3\n(v3 B dataset)", K / "fisheye-dinov2-s14-v3-b/best.pt", K / "fisheye-v3-dataset/B/norm_stats.json",
     K / "fisheye-v3-eval/pred_v3-B_on_v1.csv", "dino"),
    # polar models: no saved v1 predictions (predicted here); a column appears once its checkpoint is downloaded
    ("Polar run_1\n(v3 A dataset)", K / "fisheye-polar-w1-v3a/best.pt", None, None, "polar"),
    ("Polar run_2\n(v3 C dataset)", K / "fisheye-polar-w1-v3c/best.pt", None, None, "polar"),
]
MODELS = [m for m in MODELS if m[1].exists()]


def font(size, bold=False):
    path = matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(
        family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def make_predict(ckpt, stats, kind):
    """img (640 x 640 BGR) -> 8 parameters in the 640 domain."""
    if kind == "polar":
        # the polar model needs the lens centre: taken from the image circle, never from the label
        m = mp.load(ckpt)

        def f(img):
            c = cl.detect_circle([img])
            with torch.no_grad():
                coef = m(mp.normalise(mp.to_polar(img, (c["cx"], c["cy"]))[None]))
            return mp.coef_to_params(coef, (c["cx"], c["cy"]))[0].numpy().astype(np.float64)
        return f
    if kind == "predictor":
        p = Predictor(ckpt, stats, device="cpu")
        return lambda img: np.array([p.predict(img)[c] for c in C])
    m, cfg = build_dino(12, 224, pretrained=False)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    m.eval()
    s = json.loads(Path(stats).read_text())
    mean = np.array([s[c]["mean"] for c in C])
    std = np.array([s[c]["std"] for c in C])
    std[std < 1e-8] = 1.0
    tf = build_transforms(224, cfg["mean"], cfg["std"], train=False)

    def f(img):
        with torch.no_grad():
            return m(tf(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))[None])[0].numpy() * std + mean
    return f


def extent(img, p, f0=120.0):
    """Bounding box (x0, x1, y0, y1, tan units from the optical axis) of what OpenCV actually draws through
    lens p, rays <= CAP_DEG. Measured on a trial render, so it matches the final tile (OpenCV drops rays past
    a fold); the box need not be centred on the axis (a predicted centre can be off the image's own)."""
    half = int(np.ceil(f0 * np.tan(np.radians(CAP_DEG))))
    probe = rectilinear(img, p, (2 * half, 2 * half), f0)
    mask = cv2.morphologyEx((probe.max(2) > 12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask)      # main body only: dark noise and thin
    if n < 2:                                                        # streaks would inflate the box
        return -0.3, 0.3, -0.3, 0.3
    ys, xs = np.nonzero(comp == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    return ((xs.min() - half) / f0, (xs.max() + 1 - half) / f0, (ys.min() - half) / f0, (ys.max() + 1 - half) / f0)


def rectilinear(img, p, size, f, centre=None):
    """Rectilinear correction onto a pinhole camera with focal f on a canvas of `size` (w, h); the optical
    axis lands at `centre` (default: the canvas centre)."""
    Kc, D = params_to_KD(p)
    w, h = size
    pcx, pcy = centre if centre is not None else (w / 2.0, h / 2.0)
    Knew = np.array([[f, 0, pcx], [0, f, pcy], [0, 0, 1.0]])
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(Kc, D, np.eye(3), Knew, (w, h), cv2.CV_32FC1)
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def rim_deg(p):
    r = 0.97 * min(p[6], p[7], 640 - p[6], 640 - p[7])
    return float(np.degrees(cl.invert(r / min(p[4], p[5]), p[:4])))


def draw(rows, title, note, path):
    """rows: list of (row label, image, reference params, reference title, {model: params}).
    Each row gets its own canvas (sized to its widest tile); all tiles in a row share it."""
    tmp = Path(path).with_suffix(".tmp.jpg")
    built = []
    for label, img, ref, ref_title, preds in rows:
        params = [ref] + [preds[name] for name, *_ in MODELS]
        ex = [extent(img, q) for q in params]
        w = TILE_PX                                                  # one cell per row: width TILE_PX,
        h = int(TILE_PX * min(1.25, max((e[3] - e[2]) / (e[1] - e[0]) for e in ex))) // 2 * 2   # tallest tile

        def fitted(q, e):
            """Scale the tile until its content's box touches the cell on either side, box centred in the cell."""
            x0, x1, y0, y1 = e
            f = min((w - 8) / (x1 - x0), (h - 8) / (y1 - y0))
            return rectilinear(img, q, (w, h), f, (w / 2.0 - f * (x0 + x1) / 2, h / 2.0 - f * (y0 + y1) / 2))

        cv2.imwrite(str(tmp), img)
        res = im.job((0, str(tmp), ref, preds, 640, 90.0))
        und = [fitted(q, e) for q, e in zip(params, ex)]
        side = min(h, w)
        tiles = [("Input fisheye", cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA), ""),
                 (ref_title, und[0], "reference")]
        for (name, *_), rec, u in zip(MODELS, res, und[1:]):
            q = preds[name]
            px = grid_px(torch.tensor(q[None]), torch.tensor(ref[None])).item()
            psnr = f"PSNR {rec['psnr']:.1f} dB" if np.isfinite(rec["psnr"]) else "PSNR failed"
            tiles.append((name, u, f"grid {px:.1f} px  ·  {psnr}"))
        built.append((label, w, h, tiles))
    tmp.unlink(missing_ok=True)

    f_title, f_head, f_lab, f_cap, f_note = font(130, True), font(76, True), font(76, True), font(70), font(56)
    col_w =[max((min(w, h) if c == 0 else w) for _, w, h, _ in built) for c in range(2 + len(MODELS))]
    total_w = PAD_LEFT + sum(col_w) + GAP * (len(col_w) - 1) + GAP
    row_h = [h + CAPTION for _, w, h, _ in built]
    note_lines = note.split("\n")
    total_h = PAD_TOP + 200 + sum(row_h) + GAP * len(built) + 80 * len(note_lines) + 80
    canvas = Image.new("RGB", (total_w, total_h), BG)
    d = ImageDraw.Draw(canvas)
    d.text((60, 60), title, fill=INK, font=f_title)
    x0 = [PAD_LEFT + sum(col_w[:c]) + GAP * c for c in range(len(col_w))]
    heads = ["Input fisheye", "Reference\nundistortion"] + [m[0] for m in MODELS]
    for c, hd in enumerate(heads):
        d.multiline_text((x0[c] + col_w[c] / 2, PAD_TOP + 90), hd, fill=INK, font=f_head, anchor="mm", align="center")
    y = PAD_TOP + 200
    for (label, w, h, tiles), rh in zip(built, row_h):
        d.multiline_text((60, y + h / 2), label, fill=INK, font=f_lab, anchor="lm")
        for c, (t_title, t, cap) in enumerate(tiles):
            im_t = Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB))
            xt = int(x0[c] + (col_w[c] - im_t.width) / 2)
            yt = int(y + (h - im_t.height) / 2)
            canvas.paste(im_t, (xt, yt))
            if c == 1:
                cap = t_title.replace("\n", " ")
            if cap:
                d.text((x0[c] + col_w[c] / 2, y + h + 75), cap, fill=INK if c != 1 else INK2, font=f_cap, anchor="mm")
        y += rh + GAP
    for i, line in enumerate(note_lines):
        d.text((60, y + 20 + 80 * i), line, fill=INK2, font=f_note)
    canvas.save(path, quality=88)
    print("wrote", path, canvas.size)


def main():
    lab = pd.read_csv(V1 / "labels.csv")
    T = lab[C].to_numpy(np.float64)
    saved = {}
    for name, _, _, pr, _ in MODELS:
        if pr is None:
            continue
        d = pd.read_csv(pr)
        assert np.allclose(d[[f"true_{c}" for c in C]].values, T, atol=1e-3), pr
        saved[name] = d[[f"pred_{c}" for c in C]].to_numpy(np.float64)
    predictors = {name: make_predict(ck, st, kind) for name, ck, st, _, kind in MODELS}
    ws = lab["source"].str.lower().str.contains("woodscape").to_numpy()
    load = lambda i: cv2.imread(str(V1 / "images" / lab.filename[i]))
    # v1 / WoodScape: saved test predictions where they exist (every reported number comes from those)
    v1_preds = lambda i: {n: saved[n][i] if n in saved else predictors[n](load(i)) for n, *_ in MODELS}
    common = (f"Each tile: rectilinear correction (WoodScape, ICCV 2019, Fig. 4a) with OpenCV's fisheye model; straight lines come out straight when the lens is right. "
              f"Each tile is scaled on its own until its content touches the cell border (tile sizes are not comparable; use the grid px and PSNR under each). Nothing is cropped up to {CAP_DEG:.0f}° from the axis\n"
              f"(a flat image cannot reach 90°). Grid px against the reference; PSNR on a 640 px, 90° pinhole view against the reference undistortion. "
              "DINOv2 run_2 and run_3 were trained on v3 lenses.")

    # v1 synthetic, five levels
    rim = np.array([rim_deg(T[i]) for i in range(len(T))])
    cand = np.where(~ws)[0]
    luma = lambda i: float(cv2.cvtColor(load(i), cv2.COLOR_BGR2GRAY).mean())
    picks = [max(cand[np.argsort(np.abs(rim[cand] - np.percentile(rim[cand], q)))[:15]], key=luma)
             for q in (5, 27.5, 50, 72.5, 95)]
    rows = [(f"Level {k + 1}\nrim {rim[i]:.0f}°", load(i), T[i], "Ground truth undistortion", v1_preds(i))
            for k, i in enumerate(picks)]
    draw(rows, "Undistortion by each model at five distortion levels (v1 synthetic test images)",
         "Level = half-angle of the true lens at the image-circle rim (images nearest the 5th, 27.5th, 50th, 72.5th, 95th percentile; "
         "brightest of the 15 nearest).\n" + common, ROOT / "out" / "undistort_sweep_v1_levels.jpg")

    # real cameras: WoodScape (saved predictions) + street video (predicted here)
    rng = np.random.default_rng(7)
    ws_rows = [(f"WoodScape\n{lab.filename[i][:10]}", load(i), T[i], "WoodScape KB fit (label)", v1_preds(i))
               for i in rng.choice(np.where(ws)[0], 3, replace=False)]
    calib = json.loads((ROOT / "config" / "calib_street.json").read_text())["calibration"]
    d6 = calib["domain_640"]
    ref = np.array([calib["k1"], calib["k2"], calib["k3"], calib["k4"], d6["fx"], d6["fy"], d6["cx"], d6["cy"]])
    cap = cv2.VideoCapture(str(VIDEO))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for fi in sorted(rng.choice(n_frames, 3, replace=False)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, f = cap.read()
        if ok:
            frames.append((int(fi), cv2.resize(f, (640, 640), interpolation=cv2.INTER_AREA)))
    st_rows =[(f"Street video\nframe {fi}", img, ref, "Hand calibration",
                {n: predictors[n](img) for n, *_ in MODELS}) for fi, img in frames]
    draw(ws_rows + st_rows, "Undistortion by each model on real fisheye cameras (WoodScape and the street video)",
         "WoodScape: v1 test images, reference = their KB fit (label). Street video: three random frames, reference = the hand calibration "
         "from 46 marked lines (2.2 px line error; its zoom is not pinned by lines, so it is a reference, not exact truth).\n" + common,
         ROOT / "out" / "undistort_sweep_real.jpg")


if __name__ == "__main__":
    main()
