"""
Every v3 model's undistortion on five WoodScape frames and five street-video frames.

  out/samples_woodscape_v3_<view>.jpg  five WoodScape frames (v1 test, un-squashed to 640 x 483 and padded black, image
                                centre, exactly as scored in eval_v3_local.py). Reference: the frame's KB fit.
                                Under each tile: grid px and PSNR from the eval cache.
  out/samples_street_v3_<view>.jpg     the five street frames with the most hand-marked lines. Reference: the hand
                                calibration. Under each tile: RMS pixel distance of that frame's own marked
                                lines from straight (calib_lines.batch_pixel_err) under the model's lens, and
                                grid px against the hand calibration.

v1-trained models are left out: v1 train holds WoodScape frames from the same cameras. Views (WoodScape,
ICCV 2019, Sec. 2.2): cyl = cylindrical (Fig. 4c, full 180 deg across, vertical lines straight) and rect60 =
rectilinear cut at 60 deg (Fig. 4a). A ~172 deg lens shown rectilinear out to 80 deg stretches the rim and
shrinks the centre once the tile is fitted to its cell; both views avoid that.

Usage
-----
    python scripts/_tools/sample_sheet_real.py --data D:/kltn_tmp/eval_data
"""

import argparse
import functools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import calib_lines as cl  # noqa: E402
import eval_v3_local as ev  # noqa: E402
from undistort_sweep import BG, INK, INK2, font, rectilinear  # noqa: E402

ROOT = HERE.parents[1]
VIDEO = ROOT / "Street Video 1_rot20ccw_h264.mp4"
TILE, GAP, PAD_LEFT, CAPTION = 900, 30, 420, 90
WS_RAW = [Path("D:/Code Stuffs/KLTN/raw/woodscape/woodscape_fisheyes/rgb_images"),
          Path("D:/Code Stuffs/KLTN/raw/woodscape/woodscape_fisheye_2/rgb_images(test_set)")]
MODELS = [n for n in ev.MODELS if (ev.KOUT / ev.MODELS[n][1] / "best.pt").exists()]


def short(name):
    return name.replace(" (v3 ", "\n(v3 ")


def main_body(t):
    """Crop to the largest non-black component (drops dark noise and thin streaks)."""
    mask = cv2.morphologyEx((t.max(2) > 12).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return t
    x, y, w, h = st[1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), :4]
    return t[y:y + h, x:x + w]


def view_rect(img, p, cap_deg=60.0, f0=None):
    """Rectilinear (WoodScape Fig. 4a): every straight line straight; rays past cap_deg along each axis cut.
    f0 defaults to the lens's own focal length, so the centre keeps the source's resolution."""
    f0 = float(np.clip(p[4] if f0 is None else f0, 150, 700))
    half = int(np.ceil(f0 * np.tan(np.radians(cap_deg))))
    return main_body(rectilinear(img, p, (2 * half, 2 * half), f0))


def fold_angle(p, th_cap_deg=100.0):
    """Largest ray angle (rad) up to th_cap_deg before the lens curve folds back (not one-to-one past it)."""
    k = np.asarray(p[:4], np.float64)
    g = np.linspace(0, np.radians(th_cap_deg), 4000)
    fold = np.nonzero(np.diff(g * (1 + k[0] * g ** 2 + k[1] * g ** 4 + k[2] * g ** 6 + k[3] * g ** 8)) <= 0)[0]
    return g[fold[0]] if len(fold) else g[-1]


def sample_rays(img, p, th, ps, th_max):
    """Image colour along rays (angle from axis th, azimuth ps, image coordinates); rays past th_max black."""
    k = np.asarray(p[:4], np.float64)
    rd = th * (1 + k[0] * th ** 2 + k[1] * th ** 4 + k[2] * th ** 6 + k[3] * th ** 8)
    mx = (p[6] + p[4] * rd * np.cos(ps)).astype(np.float32)
    my = (p[7] + p[5] * rd * np.sin(ps)).astype(np.float32)
    mx[th > th_max] = my[th > th_max] = -1
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def view_cyl(img, p, f0=None, el_max=65.0):
    """Cylindrical (WoodScape Fig. 4c): x = azimuth, y = tan(elevation). Vertical lines straight, the full
    180 deg across kept, horizontal lines bend. Elevation capped at el_max; rays past the lens curve's first
    fold (not one-to-one) stay black. f0 defaults to the lens's own focal length (source resolution)."""
    f0 = float(np.clip(p[4] if f0 is None else f0, 150, 700))
    W, H = int(f0 * np.pi), int(2 * f0 * np.tan(np.radians(el_max)))
    u, v = np.meshgrid((np.arange(W) + 0.5 - W / 2) / f0, (np.arange(H) + 0.5 - H / 2) / f0)
    x, y, z = np.sin(u), v, np.cos(u)
    th, ps = np.arctan2(np.hypot(x, y), z), np.arctan2(y, x)
    return main_body(sample_rays(img, p, th, ps, fold_angle(p, 90.0)))


def view_stereo(img, p, f0=None):
    """Stereographic: a ray at angle th lands at 2 f0 tan(th / 2), finite at 90 deg, so the whole field of
    view fits (nothing cut). Conformal: shapes stay right locally, straight lines bend gently off-centre."""
    f0 = float(np.clip(p[4] if f0 is None else f0, 150, 700))
    th_max = fold_angle(p)
    half = int(np.ceil(2 * f0 * np.tan(th_max / 2))) + 2
    u, v = np.meshgrid(np.arange(-half, half) + 0.5, np.arange(-half, half) + 0.5)
    th = 2 * np.arctan(np.hypot(u, v) / (2 * f0))
    return main_body(sample_rays(img, p, th, np.arctan2(v, u), th_max))


def view_rect_rim(img, p, cap_deg=70.0):
    """Rectilinear cut at cap_deg, plus the ring the cut drops (cap_deg to the edge of the picture) unwrapped
    into two bands at equal degrees per pixel on both axes: above, the top half of the ring (left -> up ->
    right, outer edge on top); below, the bottom half (left -> down -> right, outer edge at the bottom).
    Nothing is lost; the bands are not undistorted."""
    core = view_rect(img, p, cap_deg)
    W = core.shape[1]
    th_max = fold_angle(p)
    n_th = max(2, int(round((np.degrees(th_max) - cap_deg) * W / 180)))
    th = np.radians(np.linspace(cap_deg, np.degrees(th_max), n_th))
    az = np.radians(np.linspace(-180, 0, W))                         # left -> up -> right
    tt, aa = np.meshgrid(th[::-1], az, indexing="ij")                # outer edge on top
    top = sample_rays(img, p, tt, aa, th_max)
    tt, aa = np.meshgrid(th, -az, indexing="ij")                     # left -> down -> right, outer edge below
    bot = sample_rays(img, p, tt, aa, th_max)
    keep = lambda b: b[b.max(2).max(1) > 12] if (b.max(2).max(1) > 12).any() else b[:1]   # drop rows past the frame
    sep = np.full((8, W, 3), 255, np.uint8)
    return np.vstack([keep(top), sep, core, sep, keep(bot)])


VIEWS = {
    "cyl": (view_cyl, "Each tile: cylindrical correction (WoodScape, ICCV 2019, Fig. 4c): vertical lines straight, horizontal lines bend, "
                      "full 180° across, elevation up to 65°. Each tile scaled to fill its cell (sizes not comparable)."),
    "rect85": (functools.partial(view_rect, cap_deg=85.0),
               "Each tile: rectilinear correction (WoodScape, ICCV 2019, Fig. 4a): every straight line straight, rays up to 85° "
               "from the axis (99% of the street fisheye; the rim is stretched ~130x relative to the centre)."),
    "cyl85": (functools.partial(view_cyl, el_max=85.0),
              "Each tile: cylindrical correction (WoodScape, ICCV 2019, Fig. 4c): vertical lines straight, horizontal lines bend, "
              "full 180° across, elevation up to 85° (100% of the street fisheye)."),
    "stereo": (view_stereo,
               "Each tile: stereographic projection (a ray at angle t lands at 2f tan(t/2)): the whole field of view, nothing cut; "
               "shapes stay right locally, straight lines bend gently away from the centre."),
    "rect70rim": (view_rect_rim,
                  "Each tile: rectilinear correction cut at 70° (middle), plus the cut ring from 70° to the picture edge unwrapped "
                  "(equal degrees per pixel): above = top half of the ring\n(left, up, right; outer edge on top), below = bottom half "
                  "(left, down, right; outer edge at the bottom). Nothing lost; the bands are not undistorted."),
    "rect70": (functools.partial(view_rect, cap_deg=70.0),
               "Each tile: rectilinear correction (WoodScape, ICCV 2019, Fig. 4a): every straight line straight, rays up to 70° "
               "from the axis (the rest is cut). Each tile scaled until one side touches its cell (sizes not comparable)."),
    "rect60": (view_rect, "Each tile: rectilinear correction (WoodScape, ICCV 2019, Fig. 4a): every straight line straight, rays up to 60° "
                          "from the axis (the rest is cut). Each tile scaled to fill its cell (sizes not comparable)."),
}


def sheet(rows, ref_title, title, note, path, view):
    """rows: (row label, image, reference params, [(params, caption)] per model, reference caption)."""
    built = []
    for label, img, ref, preds, ref_cap, native in rows:
        if native is not None:                    # render from the full-resolution source frame
            img, to_native = native
            ref, preds = to_native(ref), [(to_native(p), c) for p, c in preds]
        crops = [view(img, q) for q in [ref] + [p for p, _ in preds]]
        w = TILE
        h = int(TILE * min(1.25, max(c.shape[0] / c.shape[1] for c in crops))) // 2 * 2

        def fitted(c):
            s = min((w - 8) / c.shape[1], (h - 8) / c.shape[0])
            return cv2.resize(c, (max(1, round(c.shape[1] * s)), max(1, round(c.shape[0] * s))),
                              interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)

        tiles = [(fitted(main_body(img)), "")]
        tiles += [(fitted(c), cap) for c, cap in zip(crops, [ref_cap] + [c for _, c in preds])]
        built.append((label, h, tiles))

    heads = ["Input fisheye", ref_title] + [short(n) for n in MODELS]
    f_title, f_head, f_lab, f_cap, f_note = font(84, True), font(42, True), font(44, True), font(40), font(34)
    total_w = PAD_LEFT + len(heads) * (TILE + GAP) + GAP
    note_lines = note.split("\n")
    total_h = 300 + sum(h + CAPTION + GAP for _, h, _ in built) + 50 * len(note_lines) + 60
    canvas = Image.new("RGB", (total_w, total_h), BG)
    d = ImageDraw.Draw(canvas)
    d.text((40, 40), title, fill=INK, font=f_title)
    xs = [PAD_LEFT + c * (TILE + GAP) for c in range(len(heads))]
    for x, hd in zip(xs, heads):
        d.multiline_text((x + TILE / 2, 220), hd, fill=INK, font=f_head, anchor="mm", align="center")
    y = 300
    for label, h, tiles in built:
        d.multiline_text((40, y + h / 2), label, fill=INK, font=f_lab, anchor="lm")
        for c, (t, cap) in enumerate(tiles):
            im_t = Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB))
            canvas.paste(im_t, (int(xs[c] + (TILE - im_t.width) / 2), int(y + (h - im_t.height) / 2)))
            if cap:
                d.text((xs[c] + TILE / 2, y + h + 45), cap, fill=INK2 if c == 1 else INK, font=f_cap, anchor="mm")
        y += h + CAPTION + GAP
    for i, line in enumerate(note_lines):
        d.text((40, y + 10 + 50 * i), line, fill=INK2, font=f_note)
    canvas.save(path, quality=88)
    print("wrote", path, canvas.size)


def woodscape(data, native=False):
    S = ev.build_sets(data)["WoodScape (image centre)"]
    done = pd.read_pickle(ev.OUT / "cache_WoodScape_ic.pkl")
    missing = [n for n in MODELS if n not in done]
    assert not missing, f"run eval_v3_local.py --sets WoodScape first: {missing}"
    T = S["lab"][ev.C].to_numpy(np.float64)
    rows = []
    for i in sorted(np.random.default_rng(7).choice(len(T), 5, replace=False)):
        _, img = ev.read_frame(S, i)
        preds = []
        for n in MODELS:
            r = done[n]
            ps = f"PSNR {r['psnr'][i]:.1f} dB" if np.isfinite(r["psnr"][i]) else "PSNR failed"
            preds.append((r["pred"][i], f"grid {r['grid_px'][i]:.1f} px · {ps}"))
        nat = native_woodscape(cv2.imread(S["img"][i])) if native else None
        if nat is not None:                       # padded 640 frame -> native 1280 x 966: x2, minus the pad
            nat = (nat, lambda q, dy=float(S["dy"][i]): scale_params(q, 2.0, 2.0, 0.0, dy))
        rows.append((f"WoodScape\n{S['lab'].filename[i][:12]}", img, T[i], preds, "label", nat))
    return rows


def scale_params(p, sx, sy, dx=0.0, dy=0.0):
    """KB params in one frame -> a frame with x' = (x - dx) sx, y' = (y - dy) sy."""
    q = np.array(p, np.float64)
    q[4], q[5], q[6], q[7] = q[4] * sx, q[5] * sy, (q[6] - dx) * sx, (q[7] - dy) * sy
    return q


def native_woodscape(img_sq, cache=Path("D:/kltn_tmp/eval_data/woodscape/native_index.npz")):
    """The native 1280 x 966 frame whose 640 x 640 squash matches img_sq (v1 renamed files to random ids)."""
    def thumb(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    if not cache.exists():
        paths = [p for d in WS_RAW if d.exists() for p in sorted(d.iterdir()) if p.suffix.lower() in (".png", ".jpg")]
        load = lambda p: thumb(cv2.resize(cv2.imread(str(p)), (640, 640), interpolation=cv2.INTER_AREA))
        with ThreadPoolExecutor(8) as ex:
            th = np.stack(list(ex.map(load, paths)))
        np.savez(cache, paths=np.array([str(p) for p in paths]), thumbs=th)
    z = np.load(cache)
    d = ((z["thumbs"] - thumb(img_sq)[None]) ** 2).mean((1, 2))
    j = int(np.argmin(d))
    print(f"  native match {Path(str(z['paths'][j])).name}: distance {d[j]:.1f}")
    return cv2.imread(str(z["paths"][j])) if d[j] < 20 else None     # no clear match: keep the 640 frame


def street(data, native=False):
    stats = {t: ev.norm_stats(data / t / "norm_stats.json") for t in ("A", "B", "C", "D")}
    nets = {n: (ev.MODELS[n][0], ev.load_model(*ev.MODELS[n][:2]), stats.get(ev.MODELS[n][2])) for n in MODELS}
    ref_js = json.loads((ROOT / "config" / "calib_street.json").read_text())
    hand, circle, W = ref_js["calibration"], ref_js["circle"], ref_js["width"]
    s = 640.0 / W
    centre = (circle["cx"] * s, circle["cy"] * s)
    ref = np.array([hand["k1"], hand["k2"], hand["k3"], hand["k4"], hand["fx"] * s, hand["fy"] * s, *centre])
    lens = lambda p: {"fx": p[4] / s, "fy": p[5] / s, "cx": p[6] / s, "cy": p[7] / s, "k": np.asarray(p[:4], float)}
    by_frame = {}
    for l in ref_js["lines"]:
        by_frame.setdefault(l["frame"], []).append(np.asarray(l["points"], float))
    picks = sorted(sorted(by_frame, key=lambda k: -len(by_frame[k]))[:5])     # key = time in ms
    cap = cv2.VideoCapture(str(VIDEO))
    rows = []
    for ms in picks:
        cap.set(cv2.CAP_PROP_POS_MSEC, ms)
        ok, f = cap.read()
        assert ok, ms
        img = cv2.resize(f, (640, 640), interpolation=cv2.INTER_AREA)
        P = cl.to_batch(by_frame[ms])
        rms = lambda p: float(np.sqrt(np.mean(cl.batch_pixel_err(P, lens(p)) ** 2)))
        x = ev.TF(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))[None]
        preds = []
        with torch.no_grad():
            for n, (kind, m, st) in nets.items():
                if kind == "polar":
                    xp = ev.model_polar.normalise(ev.model_polar.to_polar(img, centre)[None])
                    p = ev.model_polar.coef_to_params(ev.model_polar.predict_coef(m, xp).double(), centre)[0].numpy()
                else:
                    p = (m(x).double().numpy() * st[1] + st[0])[0]
                g = ev.grid_px(torch.tensor(p[None]), torch.tensor(ref[None])).item()
                preds.append((p, f"lines {rms(p):.1f} px · grid {g:.1f} px"))
        rows.append((f"Street video\n{ms / 1000:.0f} s\n{len(by_frame[ms])} lines", img, ref, preds,
                     f"lines {rms(ref):.1f} px", (f, lambda q: scale_params(q, 1 / s, 1 / s)) if native else None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/kltn_tmp/eval_data")
    ap.add_argument("--views", default="cyl,rect60", help=f"comma list of {list(VIEWS)}")
    ap.add_argument("--models", default="", help="comma list of substrings; keep only matching models")
    ap.add_argument("--tag", default="v3", help="file name tag")
    ap.add_argument("--tile", type=int, default=900, help="cell width in pixels")
    ap.add_argument("--native", action="store_true",
                    help="render from full-resolution frames (predictions still made on the 640 input)")
    a = ap.parse_args()
    global TILE
    TILE = a.tile
    if a.models:
        MODELS[:] = [n for n in MODELS if any(k.strip() in n for k in a.models.split(","))]
    ev.import_heavy()
    ws_rows, st_rows = woodscape(Path(a.data), a.native), street(Path(a.data), a.native)
    src = ("Tiles rendered from the full-resolution frames (WoodScape 1280 x 966, street 1384 x 1384); "
           "models predict on the 640 input.\n" if a.native else "")
    for v in a.views.split(","):
        view, tile_note = VIEWS[v]
        sheet(ws_rows, "WoodScape KB fit\n(reference)",
              f"Undistortion on five WoodScape frames: {', '.join(n.split(' (')[0] for n in MODELS)}",
              "WoodScape frames are outside the v3 lens family (eval only). Grid px against the KB fit; PSNR on a 640 px, 90° pinhole view.\n"
              "Frames un-squashed to 640 x 483 and padded black, image centre. v1-trained models left out (v1 train holds these cameras).\n"
              + src + tile_note, ROOT / "out" / f"samples_woodscape_{a.tag}_{v}.jpg", view)
        sheet(st_rows, "Hand calibration\n(reference)",
              f"Undistortion on five street-video frames: {', '.join(n.split(' (')[0] for n in MODELS)}",
              "Frames: the five with the most hand-marked lines. 'lines' = RMS pixel distance of that frame's marked points from a straight line "
              "under the lens (1384 px frame; lower is better).\nGrid px against the hand calibration (fitted on all 46 marked lines, so its own "
              "'lines' value is a fit, not a held-out score). Single frame per model, no multi-frame median.\n" + src + tile_note,
              ROOT / "out" / f"samples_street_{a.tag}_{v}.jpg", view)


if __name__ == "__main__":
    main()
