"""
Mapillary 360 panorama set: the vehicle-patched panoramas (mask_ego_vehicle.py) that pass the quality
rule, each with its split pinned in panorama_sources.csv (gen_v3.pinned_splits) and its CC BY-SA credit.

Rules
  - kept by mask_ego_vehicle.py (the vehicle starts at least 15 deg below the horizon)
  - sharpness (Laplacian variance of the band from 45 deg up to 10 deg down, at 4096 wide) >= 250,
    the floor used for the OpenPano set; drops night smear, overexposed and stitching-blurred frames
  - split by group: GPS grid cells (CELL_DEG, ~550 m) and capture sequences are joined into connected
    groups (two cells share a group when one drive has frames in both; two drives share one when they pass
    the same cell), and the group's hash picks train / val / test (80 / 10 / 10). So neither one street
    corner nor one drive (same car, day and light) straddles splits.

Licence: CC BY-SA 4.0. panorama_sources.csv keeps the Mapillary image id, creator and capture time: the
credit each image needs. The dataset stays private.

Usage
-----
    python build_mly_set.py --raw ../../media/pano_mly_raw --patched ../../media/pano_mly \
        --out ../../kaggle_upload/dataset_mly_panoramas
"""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MIN_SHARP = 250.0
CELL_DEG = 0.005
SPLITS = (("train", 0.80), ("val", 0.10), ("test", 0.10))


def cell_of(lon, lat):
    return f"{int(np.floor(lon / CELL_DEG))}_{int(np.floor(lat / CELL_DEG))}"


def split_of(key):
    u = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, share in SPLITS:
        acc += share
        if u < acc:
            return name
    return SPLITS[-1][0]


def groups(cells, seqs):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for c, q in zip(cells, seqs):
        parent[find("c" + c)] = find("s" + q)
    root = [find("c" + c) for c in cells]
    members = {}
    for c, r in zip(cells, root):
        members.setdefault(r, set()).add(c)
    return [min(members[r]) for r in root]          # a group is named by its smallest cell


def sharpness(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h = g.shape[0]
    band = g[int(h * 45 / 180): int(h * 100 / 180)]          # 45 deg above to 10 deg below the horizon
    return float(cv2.Laplacian(band, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--patched", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(a.raw / "mapillary_sources.csv", dtype={"id": str, "sequence": str})
    ego = pd.read_csv(a.patched / "ego_mask.csv", dtype={"id": str})
    df = meta.merge(ego, on="id")
    drop = Counter({"vehicle too high": int((df.kept == 0).sum())})
    df = df[df.kept == 1].copy()
    df["sharpness"] = [sharpness(a.patched / f"mly_{i}.jpg") for i in df.id]
    drop["soft"] = int((df.sharpness < MIN_SHARP).sum())
    df = df[df.sharpness >= MIN_SHARP].copy()
    df["cell"] = [cell_of(lo, la) for lo, la in zip(df.lon, df.lat)]
    df["group"] = groups(df.cell, df.sequence.fillna(df.id))
    df["split"] = [split_of(g) for g in df.group]
    df["file"] = [f"mly_{i}.jpg" for i in df.id]
    for f in df.file:
        if not (a.out / f).exists():
            shutil.copy2(a.patched / f, a.out / f)
    keep = set(df.file)
    for f in a.out.glob("mly_*.jpg"):
        if f.name not in keep:
            f.unlink()
    df["set"] = "Mapillary 360 (" + df.city + ")"
    df["license"] = "CC BY-SA 4.0"
    df["credit"] = "Mapillary image " + df.id + " by " + df.creator.fillna("unknown") + ", CC BY-SA 4.0"
    cols = ["file", "set", "license", "split", "id", "creator", "captured_at", "lon", "lat", "sequence", "cell", "group",
            "city", "patch_start_deg", "sharpness", "credit"]
    df[cols].to_csv(a.out / "panorama_sources.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    (a.out / "dataset-metadata.json").write_text(json.dumps({
        "title": "Fisheye Mapillary 360 Panoramas", "id": "dangnguyenminhduy/fisheye-mly-panoramas",
        "licenses": [{"name": "CC-BY-SA-4.0"}],
        "description": "Mapillary 360 street panoramas (CC BY-SA 4.0) from Southeast and South Asian cities, capture "
                       "vehicle replaced by a nadir patch. Credit per image in panorama_sources.csv."}, indent=2),
        encoding="utf-8")
    print(f"{len(df)} panoramas; dropped {dict(drop)}")
    print("splits:", dict(Counter(df.split)), "| cells:", df.cell.nunique(), "| sequences:", df.sequence.nunique())
    print("cities:", df.city.value_counts().to_dict())
    gs = df.group.value_counts()
    print(f"groups: {gs.size}, largest {gs.iloc[0]} panoramas ({gs.iloc[0] / len(df):.1%})")
    for col in ("sequence", "cell"):
        print(f"{col}s in two splits:", int((df.groupby(col).split.nunique() > 1).sum()))


if __name__ == "__main__":
    main()
