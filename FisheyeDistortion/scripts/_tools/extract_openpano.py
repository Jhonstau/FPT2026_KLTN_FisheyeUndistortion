"""
Every OpenPano panorama (GeoCalib, 749 Poly Haven + HDRMaps panoramas) not already in the v3 panorama set
-> <out>/op_<name>.jpg at 4096 x 2048, plus contact sheets for review by eye.

Why: v3 cut its 35k panorama squares from only 147 panoramas (~240 squares per scene) and every v3 model
overfits (train loss keeps falling, val flat from epoch ~10). More scenes is the direct fix.

Duplicates: names are compared after dropping the "op_" prefix and the "_16k" style suffix, so a scene
already in the set under its Poly Haven name is skipped (splits are hashed from the file name; the same
scene under two names could land in train and test).

Writes <out>/openpano_new.csv (file, source_width, sharpness) and <out>/_sheets/sheet_XX.jpg.

Usage
-----
    python extract_openpano.py --zip ../../media/openpano_raw/openpano.zip \
        --have ../../kaggle_upload/dataset_v3_panoramas --out ../../media/pano_openpano_all
"""

import argparse
import csv
import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

OUT_W = 4096
THUMB_W, COLS, PER_SHEET = 320, 6, 36


def norm(name):
    return re.sub(r"(_\d+k)?$", "", re.sub(r"^op_", "", Path(name).stem.lower()))


def extract(args):
    zpath, member, out = args
    dst = Path(out) / f"op_{norm(member)}.jpg"
    with zipfile.ZipFile(zpath) as z:
        img = cv2.imdecode(np.frombuffer(z.read(member), np.uint8), cv2.IMREAD_COLOR)
    w = img.shape[1]
    img = cv2.resize(img, (OUT_W, OUT_W // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    g = cv2.cvtColor(img[OUT_W // 8: 3 * OUT_W // 8], cv2.COLOR_BGR2GRAY)   # middle band: skip sky / nadir
    return dst.name, w, float(cv2.Laplacian(g, cv2.CV_64F).var())


def sheets(out, names):
    (out / "_sheets").mkdir(exist_ok=True)
    for s in range(0, len(names), PER_SHEET):
        tiles = []
        for i, n in enumerate(names[s:s + PER_SHEET]):
            t = cv2.resize(cv2.imread(str(out / n)), (THUMB_W, THUMB_W // 2), interpolation=cv2.INTER_AREA)
            cv2.putText(t, f"{s + i}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(t, f"{s + i}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            tiles.append(t)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLS)
        rows = [np.hstack(tiles[r:r + COLS]) for r in range(0, len(tiles), COLS)]
        cv2.imwrite(str(out / "_sheets" / f"sheet_{s // PER_SHEET:02d}.jpg"), np.vstack(rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--have", type=Path, required=True, help="current panorama set (names to skip)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)   # a 16k panorama decodes to ~400 MB
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    have = {norm(f) for f in os.listdir(a.have) if f.endswith(".jpg")}
    with zipfile.ZipFile(a.zip) as z:
        members = sorted(m for m in z.namelist() if m.lower().endswith(".jpg") and norm(m) not in have)
    todo = [m for m in members if not (a.out / f"op_{norm(m)}.jpg").exists()]
    print(f"{len(members)} new panoramas, {len(todo)} to extract")
    with ProcessPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(extract, [(str(a.zip), m, str(a.out)) for m in todo])):
            print(f"  {i + 1}/{len(todo)}", end="\r", flush=True)
    rows = []
    for m in members:   # sharpness recomputed for all so the CSV is complete after a resumed run
        n = f"op_{norm(m)}.jpg"
        img = cv2.imread(str(a.out / n))
        g = cv2.cvtColor(img[OUT_W // 8: 3 * OUT_W // 8], cv2.COLOR_BGR2GRAY)
        rows.append((n, float(cv2.Laplacian(g, cv2.CV_64F).var())))
    with open(a.out / "openpano_new.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "sharpness", "sheet_index"])
        for i, (n, s) in enumerate(rows):
            w.writerow([n, round(s, 1), i])
    sheets(a.out, [n for n, _ in rows])
    print(f"\nwrote {len(rows)} panoramas + sheets to {a.out}")


if __name__ == "__main__":
    main()
