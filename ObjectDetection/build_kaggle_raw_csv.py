#!/usr/bin/env python3
"""Build the RAW object-detection table (BDD100K + IDD + Mapillary Vistas, before any cleaning)
on Kaggle, where the source mirrors live, and download it.

One row per image: dataset, split, image, width, height, label -- `label` is a JSON list of
{"category", "bbox"} with every source label kept as-is (no class mapping, no filtering, no
re-split) and boxes as pixel [x1, y1, x2, y2]. This is the table dataset_ObjDetect.csv was cleaned
from.

  python build_kaggle_raw_csv.py --push      # CPU kernel, no GPU quota
  python build_kaggle_raw_csv.py --status
  python build_kaggle_raw_csv.py --fetch     # -> kaggle_upload/fetched/objdet-raw-dataframe/
"""
from __future__ import annotations

import argparse
import json
import sys

import build_kaggle_yolo26n as bk

SOURCES = ["awsaf49/bdd100k-dataset",
           "kaggleprollc/mapillary-vistas-image-data-collection",
           "redzapdos123/indian-driving-dataset-detections-yolov11"]

CELL_SETUP = r'''
import sys, json, time
from pathlib import Path
import pandas as pd
import yaml
from PIL import Image

WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")

def find_root(marker, max_depth=4):
    """Shallowest directory under /kaggle/input that contains a folder named `marker`."""
    frontier = [(INPUT, 0)]
    while frontier:
        d, depth = frontier.pop(0)
        if depth > max_depth:
            continue
        try:
            children = sorted(d.iterdir())
        except (PermissionError, FileNotFoundError):
            continue
        if any(c.is_dir() and c.name == marker for c in children):
            return d
        frontier += [(c, depth + 1) for c in children if c.is_dir()]
    return None

code = next(INPUT.rglob("get_dataframe.py"), None)
if code is None:
    raise SystemExit("get_dataframe.py not found -- attach 'objdet-code'")
sys.path.insert(0, str(code.parent))
from get_dataframe import get_bdd100k_dataframe, get_mapillary_dataframe

BDD, MAP, IDD = find_root("bdd100k"), find_root("Mapillary Vistas"), find_root("IDDDetectionsYOLODataset")
print("BDD100K:", BDD, "\nMapillary:", MAP, "\nIDD:", IDD)
if None in (BDD, MAP, IDD):
    raise SystemExit("a source dataset is not attached")
'''

CELL_IDD = r'''
# IDD comes as a YOLO export: labels/<split>/*.txt with normalised "cls xc yc w h". Turned back
# into pixel [x1, y1, x2, y2] with the class NAME, like the other two sources.
root = IDD / "IDDDetectionsYOLODataset"
for q in sorted(root.iterdir()):
    print(q.name, "/" if q.is_dir() else "")
spec = next(root.rglob("*.yaml"))
names = yaml.safe_load(spec.read_text())["names"]
names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
print("IDD classes:", names)

def label_of(img):
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")

rows = []
for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                  and "images" in p.parts):
    rel = img.relative_to(IDD).as_posix()
    split = next((s for s in ("train", "val", "test") if f"/{s}/" in f"/{rel}"), "unknown")
    with Image.open(img) as im:                 # header only
        w, h = im.size
    boxes = []
    lbl = label_of(img)
    if lbl.exists():
        for r in lbl.read_text().split("\n"):
            r = r.split()
            if len(r) >= 5:
                c, xc, yc, bw, bh = int(r[0]), *map(float, r[1:5])
                boxes.append({"category": names.get(c, str(c)),
                              "bbox": [(xc - bw / 2) * w, (yc - bh / 2) * h,
                                       (xc + bw / 2) * w, (yc + bh / 2) * h]})
    rows.append(("IDD", split, rel, w, h, boxes))
idd = pd.DataFrame(rows, columns=["dataset", "split", "image", "width", "height", "label"])
print(idd.groupby("split").size().to_string())
'''

CELL_SAVE = r'''
t = time.time()
bdd = get_bdd100k_dataframe(BDD)
mapi = get_mapillary_dataframe(MAP)
print(f"BDD100K {len(bdd):,}  Mapillary {len(mapi):,}  ({time.time() - t:.0f} s)")

df = pd.concat([bdd, idd, mapi], ignore_index=True)
round_box = lambda labels: [{"category": x["category"], "bbox": [round(v, 2) for v in x["bbox"]]}
                            for x in labels]
df["label"] = df["label"].apply(lambda l: json.dumps(round_box(l), ensure_ascii=False))

out = WORK / "dataset_ObjDetect_raw.csv"
df.to_csv(out, index=False, encoding="utf-8")
n_obj = df["label"].str.count('"category"')
summary = {"rows": len(df), "objects": int(n_obj.sum()),
           "images_x_split": pd.crosstab(df["dataset"], df["split"]).to_dict(),
           "size_mb": round(out.stat().st_size / 2**20, 1)}
json.dump(summary, open(WORK / "summary.json", "w"), indent=2, default=int)
print(json.dumps(summary, indent=2, default=int))
'''


def build_kernel() -> bk.Path:
    cells = [("markdown", "# Object detection — raw combined table\n\nBDD100K + IDD + Mapillary "
              "Vistas, one row per image, every source label as-is (pixel xyxy boxes). No class "
              "mapping, filtering or re-split: this is the input the cleaning started from."),
             ("code", CELL_SETUP), ("code", CELL_IDD), ("code", CELL_SAVE)]
    d = bk.UP / "kernel_objdet_raw"
    d.mkdir(parents=True, exist_ok=True)
    (d / "objdet_raw.ipynb").write_text(json.dumps(bk.notebook(cells), indent=1), encoding="utf-8")
    meta = {"id": f"{bk.USER}/objdet-raw-dataframe", "title": "ObjDet Raw Dataframe",
            "code_file": "objdet_raw.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "kernel_sources": [],
            "dataset_sources": [f"{bk.USER}/objdet-code", *SOURCES],
            "competition_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", d)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--kaggle-dir")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bk.use_account(a.kaggle_dir)
    kid = f"{bk.USER}/objdet-raw-dataframe"
    if a.status:
        bk.kaggle("kernels", "status", kid, check=False)
    elif a.fetch:
        bk.fetch(kid)
    else:
        d = build_kernel()
        if a.push:
            bk.kaggle("kernels", "push", "-p", str(d))


if __name__ == "__main__":
    main()
