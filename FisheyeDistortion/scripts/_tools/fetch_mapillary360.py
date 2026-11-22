"""
Real 360 deg street panoramas from Mapillary (CC BY-SA 4.0) -> <out>/mly_<id>.jpg at 4096 x 2048 plus
<out>/mapillary_sources.csv (id, creator, captured_at, lon, lat, sequence, city, source width): the
credit line each image needs under CC BY-SA, and the data to group a sequence into one split.

Why: the v3 panoramas are Poly Haven / HDRMaps scenes, few of them streets and none in Southeast Asia.
Mapillary has many 360 captures of exactly the target traffic (motorbikes, shop fronts, wires).

Sampling: each city is a grid of small query boxes (the API rejects boxes much larger than ~200 m with
"reduce the amount of data") spaced ~1 km apart, so consecutive frames of one drive are not all taken.
Per box at most one image per sequence, per sequence at most MAX_PER_SEQ images, per city at most --per-city.
Only camera_type "spherical" / "equirectangular" with width >= 4096.

Most captures are car-roof or helmet rigs: the vehicle fills the bottom of the panorama. This script only
downloads; mask_ego_vehicle.py finds the vehicle and patches the ground below it.

The token is read from a file outside the repo (never commit it).

Usage
-----
    python fetch_mapillary360.py --token-file D:/kltn_tmp/secrets/mapillary_token.txt \
        --out ../../media/pano_mly_raw --per-city 150
"""

import argparse
import csv
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

API = "https://graph.mapillary.com"
OUT_W = 4096
MIN_W = 4096
MAX_PER_SEQ = 3
BOX, STEP, HALF = 0.002, 0.01, 0.05        # query box, grid spacing, grid half-size (degrees)
# (lon, lat) centres. Southeast and South Asia first: the target is motorbike street traffic.
CITIES = {
    "Ho Chi Minh City": (106.70, 10.78), "Hanoi": (105.85, 21.03), "Da Nang": (108.21, 16.05),
    "Hai Phong": (106.68, 20.85), "Can Tho": (105.77, 10.03), "Hue": (107.59, 16.46),
    "Nha Trang": (109.19, 12.24), "Bangkok": (100.52, 13.75), "Chiang Mai": (98.99, 18.79),
    "Phnom Penh": (104.92, 11.56), "Kuala Lumpur": (101.69, 3.14), "Jakarta": (106.83, -6.20),
    "Manila": (120.98, 14.60), "Taipei": (121.56, 25.04), "Delhi": (77.21, 28.61),
    "Bangalore": (77.59, 12.97),
}
FIELDS = ["id", "city", "creator", "captured_at", "lon", "lat", "sequence", "camera", "src_width"]


def get(session, url, params, tries=6):
    for k in range(tries):
        try:
            r = session.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503):
                time.sleep(3 * 2 ** k)
                continue
            r.raise_for_status()
        except requests.RequestException:
            time.sleep(3 * 2 ** k)
    return None


def candidates(session, token, lon0, lat0, step=STEP, offset=0.0):
    """Spherical images on the city grid, one per sequence per box. A box query takes 5-13 s, so the
    grid is queried 8 boxes at a time."""
    n = int(round(HALF / step))
    boxes = [(lon0 + offset + i * step, lat0 + offset + j * step) for i in range(-n, n + 1) for j in range(-n, n + 1)]

    def one(box):
        lon, lat = box
        bbox = f"{lon:.4f},{lat:.4f},{lon + BOX:.4f},{lat + BOX:.4f}"
        r = get(session, f"{API}/images", {"access_token": token, "bbox": bbox, "limit": 100,
                                           "fields": "id,camera_type,sequence,width"}, tries=3)
        found, seen = [], set()
        for x in (r.json().get("data", []) if r is not None else []):
            if x.get("camera_type") in ("spherical", "equirectangular") and (x.get("width") or 0) >= MIN_W \
                    and x.get("sequence") not in seen:
                seen.add(x.get("sequence"))
                found.append(x)
        return found

    with ThreadPoolExecutor(8) as ex:
        return [x for found in ex.map(one, boxes) for x in found]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-city", type=int, default=150)
    ap.add_argument("--cities", nargs="*", default=list(CITIES))
    ap.add_argument("--step", type=float, default=STEP, help="grid spacing (deg); a second pass can use a finer one")
    ap.add_argument("--offset", type=float, default=0.0, help="grid shift (deg), so a second pass queries new boxes")
    a = ap.parse_args()
    token = a.token_file.read_text().strip()
    a.out.mkdir(parents=True, exist_ok=True)
    meta_path = a.out / "mapillary_sources.csv"
    done = {}
    if meta_path.exists():
        with open(meta_path, newline="", encoding="utf-8") as f:
            done = {r["id"]: r for r in csv.DictReader(f)}
    S = requests.Session()
    for city in a.cities:
        have = sum(r["city"] == city for r in done.values())
        if have >= a.per_city:
            print(f"{city}: {have} already"); continue
        cand = candidates(S, token, *CITIES[city], step=a.step, offset=a.offset)
        per_seq = {}
        for r in done.values():
            per_seq[r["sequence"]] = per_seq.get(r["sequence"], 0) + 1
        rng = np.random.default_rng(zlib.crc32(city.encode()))
        rng.shuffle(cand)
        got = 0
        for x in cand:
            if have + got >= a.per_city:
                break
            if x["id"] in done or per_seq.get(x["sequence"], 0) >= MAX_PER_SEQ:
                continue
            r = get(S, f"{API}/{x['id']}", {"access_token": token,
                                            "fields": "thumb_original_url,creator,captured_at,geometry,make,model"})
            if r is None:
                continue
            d = r.json()
            img_r = get(S, d.get("thumb_original_url", ""), {}) if d.get("thumb_original_url") else None
            if img_r is None:
                continue
            img = cv2.imdecode(np.frombuffer(img_r.content, np.uint8), cv2.IMREAD_COLOR)
            if img is None or abs(img.shape[1] / img.shape[0] - 2.0) > 0.02:   # not a full equirectangular sphere
                continue
            src_w = img.shape[1]
            img = cv2.resize(img, (OUT_W, OUT_W // 2), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(a.out / f"mly_{x['id']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lon, lat = (d.get("geometry") or {}).get("coordinates", [None, None])
            done[x["id"]] = {"id": x["id"], "city": city, "creator": (d.get("creator") or {}).get("username", ""),
                             "captured_at": d.get("captured_at", ""), "lon": lon, "lat": lat,
                             "sequence": x["sequence"], "camera": f"{d.get('make', '')} {d.get('model', '')}".strip(),
                             "src_width": src_w}
            per_seq[x["sequence"]] = per_seq.get(x["sequence"], 0) + 1
            got += 1
            with open(meta_path, "w", newline="", encoding="utf-8") as f:   # rewritten each image: resumable
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(done.values())
        print(f"{city}: {len(cand)} candidates, +{got} (total {have + got})", flush=True)
    print(f"[OK] {len(done)} panoramas -> {a.out}")


if __name__ == "__main__":
    main()
