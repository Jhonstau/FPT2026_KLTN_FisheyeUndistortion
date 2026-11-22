"""
Mapillary 360 captures -> panoramas with the capture vehicle replaced by a nadir patch.

Most Mapillary 360 images are shot from a car roof or a helmet: the car body (or rider) fills the bottom of
the panorama, from 25-45 deg below the horizon down. A fisheye square cut from such a panorama would show
the car, which the target street camera never sees.

The vehicle is found with Mask2Former trained on Mapillary Vistas, whose classes include "Ego Vehicle" and
"Car Mount". (The car does not stay still across a sequence's frames: its glossy paint reflects the moving
street, so a temporal-stillness mask missed it; only flat black stitching bands were caught.)

Per panorama: the highest row below the horizon where the (dilated) ego vehicle / car mount mask covers
>= ROW_COVER of the width (also synth_v3.band_start_deg for flat stitching bands), minus MARGIN_DEG, is where
synth_v3.nadir_patch starts. ROW_COVER is low on purpose: the patch smears its first row downward, so a
mirror or camera mount poking above the car body (15% cover missed them) left coloured streaks. Panoramas whose patch would start less than MIN_PATCH_DEG below the horizon
(a bus, a big rig: little scene left) are dropped.

Writes <out>/mly_<id>.jpg (patched), <out>/ego_mask.csv (id, patch_start_deg, ego_share, kept) and
<out>/_sheets/ for review by eye.

Usage
-----
    python mask_ego_vehicle.py --raw ../../media/pano_mly_raw --out ../../media/pano_mly
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from synth_v3 import band_start_deg, nadir_patch

MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
EGO_CLASSES = ("ego vehicle", "car mount")
SEG_W = 2048                 # panorama width fed to the network (the vehicle is large; detail is not needed)
ROW_COVER = 0.01
DILATE_PX = 9              # at SEG_W
MARGIN_DEG = 3.0
MIN_PATCH_DEG = 15.0
SMOOTH = 16.0             # nadir_patch: start row blurred with sigma = width / 16


def ego_start_deg(ego: np.ndarray) -> tuple[float | None, float]:
    """(degrees below the horizon where the vehicle starts, share of the lower half it covers)."""
    h = ego.shape[0]
    lower = ego[h // 2:]
    rows = np.nonzero(lower.mean(axis=1) >= ROW_COVER)[0]
    start = float(rows[0] / h * 180.0) if len(rows) else None
    return start, float(lower.mean())


def sheet(out: Path, items, cols=4, w=480):
    (out / "_sheets").mkdir(exist_ok=True)
    tiles = []
    for name, img, deg in items:
        t = cv2.resize(img, (w, w // 2), interpolation=cv2.INTER_AREA)
        y = int((90 + deg) / 180 * (w // 2))
        cv2.line(t, (0, y), (w, y), (0, 0, 255), 1)
        cv2.putText(t, f"{name[:22]} {deg:.0f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(t)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    for s in range(0, len(tiles), cols * 8):
        block = tiles[s:s + cols * 8]
        rows = [np.hstack(block[r:r + cols]) for r in range(0, len(block), cols)]
        cv2.imwrite(str(out / "_sheets" / f"sheet_{s // (cols * 8):02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


@torch.no_grad()
def main():
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(MODEL)
    net = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(dev).eval()
    if dev == "cuda":
        net = net.half()
    ego_ids = [i for i, n in net.config.id2label.items() if n.lower() in EGO_CLASSES]
    assert ego_ids, net.config.id2label
    done = {}
    if (a.out / "ego_mask.csv").exists():          # incremental: a second fetch pass only adds new files
        with open(a.out / "ego_mask.csv", newline="", encoding="utf-8") as fh:
            done = {r["id"]: r for r in csv.DictReader(fh)}
    files = [f for f in sorted(a.raw.glob("mly_*.jpg")) if f.stem.removeprefix("mly_") not in done][: a.limit or None]
    rows, review = list(done.values()), []
    for k, f in enumerate(files):
        pano = cv2.imread(str(f))
        small = cv2.resize(pano, (SEG_W, SEG_W // 2), interpolation=cv2.INTER_AREA)
        inp = proc(images=cv2.cvtColor(small, cv2.COLOR_BGR2RGB), return_tensors="pt").to(dev)
        if dev == "cuda":
            inp["pixel_values"] = inp["pixel_values"].half()
        seg = proc.post_process_semantic_segmentation(net(**inp), target_sizes=[small.shape[:2]])[0].cpu().numpy()
        ego = cv2.dilate(np.isin(seg, ego_ids).astype(np.uint8), np.ones((DILATE_PX, DILATE_PX), np.uint8))
        start, share = ego_start_deg(ego.astype(bool))
        band = band_start_deg(pano)
        cands = [d for d in (start, band) if d is not None]
        patch = min(cands) - MARGIN_DEG if cands else None
        kept = patch is None or patch >= MIN_PATCH_DEG
        name = f.stem
        if kept:
            out_img = nadir_patch(pano, patch, smooth=SMOOTH) if patch is not None else nadir_patch(pano, smooth=SMOOTH)
            cv2.imwrite(str(a.out / f.name), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"id": name.removeprefix("mly_"), "patch_start_deg": "" if patch is None else round(patch, 1),
                     "ego_share": round(share, 3), "kept": int(kept)})
        if len(review) < 64:
            review.append((name, pano, patch if patch is not None else 55.0))
        print(f"  {k + 1}/{len(files)}", end="\r", flush=True)
    if not rows:
        print("nothing new"); return
    with open(a.out / "ego_mask.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "patch_start_deg", "ego_share", "kept"])
        w.writeheader()
        w.writerows(rows)
    if review:
        sheet(a.out, review)
    kept = sum(int(r["kept"]) for r in rows)
    print(f"\n[OK] {kept}/{len(rows)} kept -> {a.out}")


if __name__ == "__main__":
    main()
