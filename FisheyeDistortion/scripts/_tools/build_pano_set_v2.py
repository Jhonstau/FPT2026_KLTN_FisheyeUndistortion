"""
Panorama set v2 = the v3 set (147) + OpenPano panoramas not in it, with every panorama's split pinned in
panorama_sources.csv (gen_v3.pinned_splits reads the `split` column).

Why: every v3 model overfits on 147 scenes (~240 squares each). Per-image error does not depend on how
many straight lines a frame shows (TinyViT run_2, C test, line-content quintiles 4.6-4.9 px), so new
scenes are not filtered for lines, only for quality:
  - sharpness (Laplacian variance of the middle band at 4096 wide) >= 250, the v3 set's 5th percentile
  - no studio / cyclorama shots (blank backdrops, staged lighting)
  - at most 2 panoramas per place (Poly Haven shoots e.g. kiara_1_dawn .. kiara_9_dusk at one spot under
    different light: near duplicates), the sharpest kept

Splits: one per location group, so a place never lands in two splits.
  - groups: the series name without numbers and time-of-day words (kiara_8_sunset -> kiara), joined with
    every pair whose edge maps (+-45 deg band, normalised cross-correlation maximised over yaw) correlate
    >= 0.53, plus pairs confirmed by eye below that (SAME_BY_EYE). By eye, same places scored 0.50-0.73
    and unrelated open fields up to 0.52; at 0.48 open-road scenes chained into one group of 18.
  - a group holding v3 panoramas takes the strongest v3 split among them (test > val > train): the C test
    panoramas stay in test, and their same-place twins that v3 had in train (zwartkops, cedar_bridge,
    signal_hill) leave train. Other groups: hash of the group's first file name.
  - leaked.csv lists v3 test / val panoramas whose group had a v3 train member: the C test images cut from
    them are optimistic for models trained on v3, so evals also report the C test without them.

Usage
-----
    python build_pano_set_v2.py --old ../../kaggle_upload/dataset_v3_panoramas \
        --new ../../media/pano_openpano_all --out ../../kaggle_upload/dataset_v3_panoramas_v2
"""

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from gen_v3 import split_of

MIN_SHARP = 250.0
PER_SERIES = 2
EXCLUDE = ("studio", "cyclorama")
SAME_PLACE = 0.53
SAME_BY_EYE = [("op_119_hdrmaps_com_free.jpg", "op_120_hdrmaps_com_free.jpg")]   # same hills, 0.50
TIME_WORDS = set("sunrise sunset dawn dusk night morning afternoon midday noon evening twilight golden hour blue "
                 "no lamps lamp clouds cloudy overcast puresky pure sky partly clear sunny late early mid day".split())
RANK = {"test": 2, "val": 1, "train": 0}


def place(name):
    """Series name without numbers and time-of-day words: kiara_8_sunset and kiara_2_sunrise -> kiara."""
    if "hdrmaps" in name:        # HDRMaps files are only numbered: grouped by image similarity alone
        return Path(name).stem
    words = [w for w in re.split(r"[_\-]", re.sub(r"^op_", "", Path(name).stem.lower()))
             if w and not w.isdigit() and w not in TIME_WORDS]
    return "_".join(words) or Path(name).stem


def edge_band(path, w=512, h=256):
    g = cv2.cvtColor(cv2.resize(cv2.imread(str(path)), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = np.log1p(g.astype(np.float32))
    e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))[h // 4: 3 * h // 4]
    return (e - e.mean()) / (e.std() + 1e-6)


def similarity(paths):
    """Edge-map correlation of every pair, maximised over yaw (circular shift along the panorama)."""
    with ThreadPoolExecutor(12) as ex:
        E = np.stack(list(ex.map(edge_band, paths)))
    F = np.fft.rfft(E, axis=2)
    S = np.zeros((len(E), len(E)), np.float32)
    for i in range(len(E)):
        S[i] = np.fft.irfft((F[i][None] * np.conj(F)).sum(1), n=E.shape[2], axis=1).max(1) / E[0].size
    np.fill_diagonal(S, 0)
    return S


def groups(names, S):
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    first = {}
    for i, n in enumerate(names):
        k = place(n)
        if k in first:
            parent[find(i)] = find(first[k])
        first.setdefault(k, i)
    for i, j in zip(*np.nonzero(np.triu(S >= SAME_PLACE, 1))):
        parent[find(i)] = find(j)
    at = {n: i for i, n in enumerate(names)}
    for x, y in SAME_BY_EYE:
        if x in at and y in at:
            parent[find(at[x])] = find(at[y])
    return [find(i) for i in range(len(names))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    with open(a.old / "panorama_sources.csv", newline="", encoding="utf-8") as f:
        old = list(csv.DictReader(f))
    rows = [{**r, "old": True, "hash_split": split_of(Path(r["file"]), "pano")} for r in old]

    with open(a.new / "openpano_new.csv", newline="", encoding="utf-8") as f:
        cand = list(csv.DictReader(f))
    drop = Counter()
    keep = defaultdict(list)
    for r in cand:
        if float(r["sharpness"]) < MIN_SHARP:
            drop["soft"] += 1
        elif any(w in r["file"].lower() for w in EXCLUDE):
            drop["studio"] += 1
        else:
            keep[place(r["file"])].append(r)
    for key, rs in keep.items():
        rs = sorted(rs, key=lambda r: -float(r["sharpness"]))
        drop["place cap"] += max(0, len(rs) - PER_SERIES)
        src = "HDRMaps" if "hdrmaps" in key else "Poly Haven"
        for r in rs[:PER_SERIES]:
            rows.append({"file": r["file"], "set": f"{src} (OpenPano)",
                         "license": "CC0" if src == "Poly Haven" else "HDRMaps free", "old": False})

    names = [r["file"] for r in rows]
    S = similarity([(a.old if r["old"] else a.new) / r["file"] for r in rows])
    members = defaultdict(list)
    for i, gi in enumerate(groups(names, S)):
        members[gi].append(i)
    leaked = []
    for idx in members.values():
        olds = [rows[i]["hash_split"] for i in idx if rows[i]["old"]]
        s = max(olds, key=RANK.get) if olds else split_of(Path(min(names[i] for i in idx)), "pano")
        for i in idx:
            rows[i]["split"] = s
        if "train" in olds and s != "train":
            leaked += [names[i] for i in idx if rows[i]["old"] and rows[i]["hash_split"] != "train"]
    moved = [r["file"] for r in rows if r["old"] and r["split"] != r["hash_split"]]

    for r in rows:
        dst = a.out / r["file"]
        if not dst.exists():
            shutil.copy2((a.old if r["old"] else a.new) / r["file"], dst)
    for f in a.out.glob("*.jpg"):              # files from an earlier build that the rules now drop
        if f.name not in set(names):
            f.unlink()
    with open(a.out / "panorama_sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "set", "license", "split"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (a.out / "leaked.csv").write_text("file\n" + "".join(n + "\n" for n in leaked), encoding="utf-8")
    meta = {"title": "Fisheye v3 Panoramas v2", "id": "dangnguyenminhduy/fisheye-v3-panoramas-v2",
            "licenses": [{"name": "other"}],
            "description": "v3 road panoramas + OpenPano (GeoCalib) panoramas: Poly Haven (CC0) and HDRMaps free. "
                           "Per-file source, licence and pinned train/val/test split in panorama_sources.csv."}
    (a.out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"v3 {len(old)} + new {len(rows) - len(old)} = {len(rows)} panoramas in {len(members)} location groups; "
          f"dropped {dict(drop)}")
    print("splits:", dict(Counter(r["split"] for r in rows)),
          "| new only:", dict(Counter(r["split"] for r in rows if not r["old"])))
    print("v3 panoramas moved out of their hash split:", moved)
    print("v3 test/val panoramas with a same-place twin in v3 train (leaked.csv):", leaked)


if __name__ == "__main__":
    main()
