"""
Batch pipeline: flat street images -> KB fisheye images + labels.

Usage
-----
    python process_flat.py --src ../raw/kitti   --source_name kitti   --n 15000
    python process_flat.py --src ../raw/bdd100k --source_name bdd100k --n 25000

Output
------
  ../dataset/pending/<source_name>/images/<uuid>.jpg
  ../dataset/pending/<source_name>/labels.csv

  (organize.py later moves these into train/val/test)
"""

import argparse
import csv
import gc
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# Allow running from scripts/ dir
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # _tools/
from sampler import KBParams, sample_kb_params
from distort import apply_kb_distortion

OUT_SIZE   = 640
JPEG_QUALITY = 95
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def collect_images(src_dir: Path) -> list[Path]:
    paths = [p for p in src_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
    paths.sort()
    return paths


def process_source(
    src_dir: Path,
    out_dir: Path,
    source_name: str,
    n: int,
    seed: int = 42,
) -> None:
    images     = collect_images(src_dir)
    if not images:
        print(f"[!] No images found in {src_dir}")
        return

    rng        = np.random.default_rng(seed)
    # sample without replacement if possible, else with replacement
    replace    = n > len(images)
    chosen_idx = rng.choice(len(images), size=n, replace=replace)
    chosen     = [images[i] for i in chosen_idx]

    img_out_dir = out_dir / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    csv_path    = out_dir / "labels.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy", "source"])

        for i, src_path in enumerate(tqdm(chosen, desc=source_name)):
            src_img = cv2.imread(str(src_path))
            if src_img is None:
                continue

            params    = sample_kb_params(OUT_SIZE, rng)
            distorted, _ = apply_kb_distortion(src_img, params, OUT_SIZE)
            del src_img

            fname = f"{uuid.uuid4().hex}.jpg"
            cv2.imwrite(
                str(img_out_dir / fname),
                distorted,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )
            del distorted

            row = [fname] + [f"{v:.8f}" for v in params.to_list()] + [source_name]
            writer.writerow(row)

            if i % 500 == 0:
                gc.collect()

    print(f"[OK] {source_name}: wrote {n} images -> {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src",         required=True, help="Directory of flat source images")
    parser.add_argument("--source_name", required=True, help="Label for this dataset (kitti / bdd100k)")
    parser.add_argument("--n",           type=int, required=True, help="How many fisheye images to generate")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    root    = Path(__file__).resolve().parents[2]
    src_dir = Path(args.src)
    out_dir = root / "dataset" / "pending" / args.source_name

    process_source(src_dir, out_dir, args.source_name, args.n, args.seed)


if __name__ == "__main__":
    main()
