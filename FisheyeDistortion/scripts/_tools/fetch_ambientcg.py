"""
Download street-like HDRI panoramas from ambientCG (CC0) as tonemapped 2048 x 1024 JPGs.

Selection: assets of type HDRI tagged road / street / city / urban / town / village / parking and not
indoor. Each 2K zip is fetched and only its *_TONEMAPPED.jpg is kept. Pick by eye afterwards: move
scenes with no drivable road into <out>/_excluded (the generator skips "_" folders).

Usage
-----
    python fetch_ambientcg.py --out ../../media/pano_acg
"""

import argparse
import csv
import io
import json
import urllib.request
import zipfile
from pathlib import Path

API = "https://ambientcg.com/api/v2/full_json?type=HDRI&limit=1000&include=tagData"
GET = "https://ambientcg.com/get?file={}_2K.zip"
KEEP_TAGS = {"road", "street", "city", "urban", "town", "village", "parking"}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "kltn-fisheye-research"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    assets = json.loads(fetch(API))["foundAssets"]
    sel = [x for x in assets if set(x.get("tags", [])) & KEEP_TAGS and "indoor" not in x.get("tags", [])]
    print(f"{len(sel)} of {len(assets)} HDRIs selected")
    rows = []
    for i, x in enumerate(sel):
        aid = x["assetId"]
        dst = a.out / f"acg_{aid}.jpg"
        if not dst.exists():
            try:
                z = zipfile.ZipFile(io.BytesIO(fetch(GET.format(aid))))
                name = next(n for n in z.namelist() if n.endswith("_TONEMAPPED.jpg"))
                dst.write_bytes(z.read(name))
            except Exception as e:                       # one bad asset should not stop the run
                print(f"  skip {aid}: {e}")
                continue
        rows.append(dict(file=dst.name, asset=aid, tags=" ".join(x.get("tags", [])),
                         url=f"https://ambientcg.com/view?id={aid}", license="CC0"))
        print(f"  {i + 1}/{len(sel)} {aid}", flush=True)
    with open(a.out / "ambientcg_index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] {len(rows)} panoramas -> {a.out}")


if __name__ == "__main__":
    main()
