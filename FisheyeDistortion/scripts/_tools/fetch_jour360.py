"""
Real 360 deg street panoramas from Hugging Face Jour/equirectangular_street_view_masking (MIT, 231
images, ~3040 x 1520, captured walking / cycling) -> <out>/jour_XXXX.jpg + jour_XXXX_mask.png.

The masks (255 = the person / bike / rig that took the photo) are kept next to each panorama;
synth_v3.make_sample redraws any view where more than 2% of the image is masked.

Usage
-----
    python fetch_jour360.py --raw ../../media/pano_jour_raw --out ../../media/pano_jour
"""

import argparse
import io
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

REPO = "https://huggingface.co/datasets/Jour/equirectangular_street_view_masking/resolve/main/data/"
FILES = ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet", "test-00000-of-00001.parquet"]
SAVE_W = 4096


def decode(cell) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(cell["bytes"], np.uint8), cv2.IMREAD_UNCHANGED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="folder for the parquet files")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in FILES:
        src = a.raw / f
        if not src.exists():
            urllib.request.urlretrieve(REPO + f, src)
        t = pq.read_table(src).to_pylist()
        for row in t:
            img, mask = decode(row["image"]), decode(row["mask"])
            if mask.ndim == 3:
                mask = mask[..., 0]
            h = SAVE_W // 2
            if img.shape[1] > SAVE_W:
                img = cv2.resize(img, (SAVE_W, h), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            stem = f"jour_{n:04d}"
            cv2.imwrite(str(a.out / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(a.out / f"{stem}_mask.png"), (mask > 127).astype(np.uint8) * 255)
            n += 1
        print(f"{f}: {len(t)} rows", flush=True)
    print(f"[OK] {n} panoramas + masks -> {a.out}")


if __name__ == "__main__":
    main()
