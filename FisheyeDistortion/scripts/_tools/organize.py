"""
Merge all pending/<source>/labels.csv + images into dataset/train|val|test.

Split: 70 / 15 / 15  (stratified by source so each split keeps the same mix)

Usage
-----
    python organize.py [--seed 42]
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

SPLIT_RATIOS = {"train": 0.90, "val": 0.05, "test": 0.05}


def load_pending(pending_dir: Path) -> list[dict]:
    rows = []
    for labels_csv in pending_dir.glob("*/labels.csv"):
        source_dir = labels_csv.parent
        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                row["_src_img"] = str(source_dir / "images" / row["filename"])
                rows.append(row)
    return rows


def split_rows(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)

    # group by source for stratified split
    by_source: dict[str, list[dict]] = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for source, src_rows in by_source.items():
        rng.shuffle(src_rows)
        n     = len(src_rows)
        n_val  = max(1, int(n * SPLIT_RATIOS["val"]))
        n_test = max(1, int(n * SPLIT_RATIOS["test"]))
        splits["test"]  += src_rows[:n_test]
        splits["val"]   += src_rows[n_test: n_test + n_val]
        splits["train"] += src_rows[n_test + n_val:]

    return splits


def write_split(split_name: str, rows: list[dict], dataset_dir: Path) -> None:
    img_dir  = dataset_dir / split_name / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dataset_dir / split_name / "labels.csv"

    fieldnames = ["filename", "k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy", "source"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in tqdm(rows, desc=split_name):
            src = Path(row["_src_img"])
            dst = img_dir / row["filename"]

            if not dst.exists():
                shutil.copy2(src, dst)

            out_row = {k: row[k] for k in fieldnames}
            writer.writerow(out_row)

    print(f"[OK] {split_name}: {len(rows)} images")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root        = Path(__file__).resolve().parents[2]
    pending_dir = root / "dataset" / "pending"
    dataset_dir = root / "dataset"

    if not pending_dir.exists():
        print("[!] No pending/ directory found. Run process_flat.py / process_woodscape.py first.")
        sys.exit(1)

    print("Loading pending labels …")
    rows = load_pending(pending_dir)
    if not rows:
        print("[!] No rows found in pending/")
        sys.exit(1)

    print(f"  Total images: {len(rows)}")
    splits = split_rows(rows, args.seed)

    for name, rows_for_split in splits.items():
        write_split(name, rows_for_split, dataset_dir)

    total = sum(len(v) for v in splits.values())
    print(f"\n[OK] Done - {total} images organised into train/val/test")


if __name__ == "__main__":
    main()
