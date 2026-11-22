"""
v3 sample strip - eyeballed k box, fx from content, centre square crop, source chooser.

Writes to --out:
  strip_v3.jpg         rows: target | flat, square crop | same images, full rectangle |
                       panorama | as configured by --source / --mix-flat
  strip_v3_check.jpg   v3 samples undistorted with their own label
  samples_v3.csv       label + render settings of every v3 tile

Usage
-----
    python sample_strip_v3.py --flat-dir ../../media/flat_dl/flat_samples --pano-dir ../../media/pano_dl
        --video "../../../Street Video 1_rot20ccw.mp4" --out ../../out/v3_samples --source mix --mix-flat 0.7
"""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_strip_v2 import tile, row, kb_text, undistort_view, N_COLS, S
from synth_v3 import SynthConfig, pick_source, load_pano, make_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat-dir", required=True)
    ap.add_argument("--pano-dir", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=["flat", "pano", "mix"], default="mix")
    ap.add_argument("--mix-flat", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SynthConfig(source=args.source, mix_flat=args.mix_flat)

    flats = sorted(p for p in Path(args.flat_dir).rglob("*.jpg"))
    panos = sorted(Path(args.pano_dir).glob("*.jpg"))
    by_set = {}
    for p in flats:
        by_set.setdefault(p.parent.name, []).append(p)

    cap = cv2.VideoCapture(args.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tgt = []
    for i in np.linspace(500, n - 500, N_COLS).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        tgt.append(tile(cv2.resize(f, (S, S), interpolation=cv2.INTER_AREA), "street video"))

    log, checks = [], []

    def add(kind, path, c, keep_check=False):
        src = load_pano(path) if kind == "pano" else cv2.imread(str(path))
        state = rng.bit_generator.state
        img, L, info = make_sample(kind, src, c, rng)
        text = kb_text(L.params, f"rim {info['theta_rim_deg']:.0f}deg R{L.r_rim:.0f}")
        log.append(dict(source=path.parent.name, file=path.name, crop=c.flat_crop,
                        **L.params.to_dict(), **info))
        if keep_check:
            checks.append((img, undistort_view(img, L.params, np.degrees(L.theta_max))))
        return tile(img, text), state

    # flat: same image + same draw, square crop vs full rectangle
    sets = list(by_set)
    picks = [by_set[sets[j % len(sets)]][rng.integers(len(by_set[sets[j % len(sets)]]))]
             for j in range(N_COLS)]
    sq, rect = [], []
    for j, p in enumerate(picks):
        t, state = add("flat", p, cfg, keep_check=j < 3)
        sq.append(t)
        after = rng.bit_generator.state
        rng.bit_generator.state = state
        t2, _ = add("flat", p, replace(cfg, flat_crop="none"))
        rect.append(t2)
        rng.bit_generator.state = after

    pano_row = [add("pano", panos[k], cfg, keep_check=j < 3)[0]
                for j, k in enumerate(rng.permutation(len(panos))[:N_COLS])]

    mixed = []
    for _ in range(N_COLS):
        kind = pick_source(cfg, rng)
        pool = flats if kind == "flat" else panos
        mixed.append(add(kind, pool[rng.integers(len(pool))], cfg)[0])

    mix_name = {"mix": f"{100 * cfg.mix_flat:.0f}% flat", "flat": "all flat", "pano": "all panorama"}
    strip = np.vstack([
        row(tgt, "TARGET|street video"),
        row(sq, "v3 flat|centre square|crop"),
        row(rect, "v3 flat|full rectangle|(same draw)"),
        row(pano_row, "v3 panorama"),
        row(mixed, f"chooser:|{cfg.source}|{mix_name[cfg.source]}"),
    ])
    cv2.imwrite(str(out / "strip_v3.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 90])

    a = [tile(f, "fisheye") for f, _ in checks]
    b = [tile(u, "undistorted 110deg") for _, u in checks]
    pairs = [x for pr in zip(a, b) for x in pr]
    cv2.imwrite(str(out / "strip_v3_check.jpg"),
                np.vstack([row(pairs[:6], "flat|label check"), row(pairs[6:], "panorama|label check")]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    with open(out / "samples_v3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    print(f"[OK] wrote {out}")


if __name__ == "__main__":
    main()
