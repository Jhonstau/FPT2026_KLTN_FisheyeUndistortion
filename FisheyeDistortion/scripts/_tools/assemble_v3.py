"""
Merge v3 generator shards (the split zips from both Kaggle kernels, or plain folders) into one dataset
in the v1 layout: <out>/{train,val,test}/images + labels.csv, and <out>/norm_stats.json from train.

Usage
-----
    python assemble_v3.py --shards kout/fisheye-v3-gen-flat kout/fisheye-v3-gen-pano --out D:/kltn_tmp/fisheye_v3
"""

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=Path, nargs="+", required=True, help="folders holding v3_<prefix>_<split>.zip")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    for split in ("train", "val", "test"):
        frames = []
        for shard in a.shards:
            for z in sorted(shard.glob(f"v3_*_{split}.zip")):
                dst = a.out / split
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(a.out)                     # zip holds <split>/images + <split>/labels.csv
                frames.append(pd.read_csv(dst / "labels.csv"))
                (dst / "labels.csv").unlink()
        if frames:
            df = pd.concat(frames, ignore_index=True)
            df.to_csv(a.out / split / "labels.csv", index=False)
            print(f"{split}: {len(df)} images  ({df['kind'].value_counts().to_dict()})")
            if split == "train":
                stats = {c: {"mean": float(df[c].mean()), "std": float(df[c].std()),
                             "min": float(df[c].min()), "max": float(df[c].max())} for c in LABEL_COLS}
                (a.out / "norm_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[OK] {a.out}")


if __name__ == "__main__":
    main()
