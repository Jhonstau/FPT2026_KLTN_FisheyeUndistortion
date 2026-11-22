"""
Download Poly Haven outdoor panoramas that show a road (CC0), as tonemapped JPGs resized to 4096 x 2048.

Selection (2026-10-31): outdoor HDRIs whose category is a street / road / bridge / underpass / parking /
rural-road category, or whose tags name a road or street. Parks, gardens, rooftops and playgrounds are
left out: they rarely have a road and would teach the model scenes unlike the target video.

Writes <out>/<id>.jpg and <out>/polyhaven_index.csv (id, name, category, tags). Skips files already there.

Usage
-----
    python fetch_polyhaven.py --out ../../media/pano_dl
"""

import argparse
import csv
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

API = "https://api.polyhaven.com/assets?t=hdris"
JPG = "https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/{}.jpg"
HEADERS = {"User-Agent": "kltn-fisheye-research"}
OUT_W = 4096

ROAD_CATEGORIES = (
    "Streets & Town/Streets & Alleys/",
    "Streets & Town/Bridges & Underpasses/Underpasses",
    "Streets & Town/Bridges & Underpasses/Overpasses",
    "Streets & Town/Bridges & Underpasses/Road Bridges",
    "Streets & Town/Parking/Surface Lots",
    "Streets & Town/Parking/Rooftop Car Parks",
    "Streets & Town/Squares & Plazas/City Squares",
    "Fields & Countryside/Farmland/Farm Roads",
    "Fields & Countryside/Grassland & Meadows/Rural Roads",
    "Desert & Arid/Karoo & Scrubland/Dirt Roads",
    "Forest & Woodland/Woodland Paths/Forest Roads",
    "Mountains & Hills/Mountains & Alpine/Mountain Roads",
)
ROAD_TAGS = {"road", "street", "highway", "asphalt", "crossroads", "intersection", "parking lot", "car park"}
EXCLUDE_CATEGORIES = ("Parks & Gardens/", "Streets & Town/Rooftops", "Indoor", "Studio")


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout).read()


def select(assets: dict) -> list:
    keep = []
    for aid, a in assets.items():
        if a.get("attributes", {}).get("environment") != "outdoor":
            continue
        cat = a.get("category", "")
        if cat.startswith(EXCLUDE_CATEGORIES):
            continue
        tags = {t.lower() for t in a.get("tags", [])}
        if cat.startswith(ROAD_CATEGORIES) or tags & ROAD_TAGS:
            keep.append(aid)
    return sorted(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    assets = json.loads(get(API))
    ids = select(assets)[:a.limit]
    print(f"{len(assets)} HDRIs, {len(ids)} selected")
    with open(a.out / "polyhaven_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "category", "tags"])
        for aid in ids:
            x = assets[aid]
            w.writerow([aid, x.get("name", ""), x.get("category", ""), "; ".join(x.get("tags", []))])

    done = failed = 0
    for i, aid in enumerate(ids):
        dst = a.out / f"{aid}.jpg"
        if dst.exists():
            done += 1
            continue
        for attempt in range(3):
            try:
                img = cv2.imdecode(np.frombuffer(get(JPG.format(aid)), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("not an image")
                if img.shape[1] > OUT_W:
                    img = cv2.resize(img, (OUT_W, OUT_W // 2), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                done += 1
                break
            except Exception as e:            # network hiccup: retry, then move on
                if attempt == 2:
                    failed += 1
                    print(f"  failed {aid}: {e}")
                time.sleep(3)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(ids)}  ok {done}  failed {failed}", flush=True)
    print(f"done: {done} ok, {failed} failed -> {a.out}")


if __name__ == "__main__":
    main()
