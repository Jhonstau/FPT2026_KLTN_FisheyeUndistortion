"""
v3 dataset generator: N synthetic fisheye images + labels, drawn with synth_v3.make_sample.

Every source image is assigned to train / val / test by a hash of its file name (flat 90/5/5,
panorama 80/10/10), so the same scene never appears in two splits (the v1 WoodScape leak was exactly that). A shard
writes <out>/<split>/images/*.jpg and <out>/<split>/labels.csv; assemble_v3.py merges shards from
both Kaggle accounts and writes norm_stats.json from the train split. Column layout matches v1
(filename, k1..k4, fx, fy, cx, cy first), so the training notebook reads it unchanged.

Usage
-----
    # 50-image preview, random sources, contact sheet + label check
    python gen_v3.py --flat-dir ../../media/flat_dl/flat_samples --pano-dir ../../media/pano_dl \
        --n 50 --out ../../out/v3_preview --preview --seed 7

    # one Kaggle shard (flat only on one account, panorama only on the other)
    python gen_v3.py --flat-dir /kaggle/input/... --source flat --n 25000 --out /kaggle/working/v3 --prefix fa
"""

import argparse
import csv
import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_v3 import SynthConfig, pick_source, load_pano, make_sample   # noqa: E402
from lens_v2 import undistort_check, LensBank, FlatLensChooser, PANO_SQUARE_HFOV_DEG, PANO_MIN_RIM_DEG                                        # noqa: E402

LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
# panoramas: ~190 scenes, so 80/10/10 gives ~19 val / test scenes instead of ~10 (EDA, 2026-10-31)
SPLITS = {"flat": (("train", 0.90), ("val", 0.05), ("test", 0.05)),
          "pano": (("train", 0.80), ("val", 0.10), ("test", 0.10))}
IMG_EXT = (".jpg", ".jpeg", ".png")
# Flat photos are stretched up to ~2x at the fisheye centre, so small ones come out soft (BDD100K 720p
# measured 108 vs street frames 809, Laplacian variance). 720 keeps BDD100K in (user, 2026-10-31).
MIN_FLAT_SIDE = 720


def split_of(path: Path, kind: str = "flat") -> str:
    """Stable split from the file name: the same source image always lands in the same split."""
    u = int(hashlib.md5(path.name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, share in SPLITS[kind]:
        acc += share
        if u < acc:
            return name
    return SPLITS[kind][-1][0]


def pinned_splits(dirs) -> dict:
    """file name -> split from a `split` column in <dir>/panorama_sources.csv, when present. Pins every
    panorama of one location (Poly Haven series such as kloppenheim_02 / _06) to one split, and keeps the
    panoramas of earlier versions in the split their name hash gave them."""
    out = {}
    for d in dirs:
        f = Path(d) / "panorama_sources.csv"
        if f.exists():
            with open(f, newline="", encoding="utf-8") as fh:
                out.update({r["file"]: r["split"] for r in csv.DictReader(fh) if r.get("split")})
    return out


def list_images(root, cap_per_dir=None):
    """Images under root; cap_per_dir keeps huge Kaggle datasets fast to scan."""
    if not root:
        return []
    out = []
    dirs = {p.parent for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT}
    dirs = {d for d in dirs if not any(part.startswith("_") for part in d.relative_to(root).parts)}   # _excluded etc.
    for d in sorted(dirs):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
        out += files[:cap_per_dir] if cap_per_dir else files
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flat-dir")
    ap.add_argument("--flat-list", type=Path, help="text file of flat image paths (instead of scanning --flat-dir)")
    ap.add_argument("--pano-dir", nargs="+", default=[], help="one or more panorama folders")
    ap.add_argument("--source", choices=["flat", "pano", "mix"], default="mix")
    ap.add_argument("--mix-flat", type=float, default=0.5)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="v3", help="file name prefix, unique per shard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap-per-dir", type=int, default=None)
    ap.add_argument("--no-look", action="store_true", help="clean renders, no camera-look augmentation")
    ap.add_argument("--preview", action="store_true", help="also write a contact sheet and a label check")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    cfg = SynthConfig(source=a.source, mix_flat=a.mix_flat, look=not a.no_look)
    flats = ([Path(s) for s in a.flat_list.read_text(encoding="utf-8").split("\n") if s.strip()]
             if a.flat_list else list_images(a.flat_dir, a.cap_per_dir))
    pools = {"flat": flats, "pano": [f for d in a.pano_dir for f in list_images(d)]}
    pools = {k: [p for p in v if not p.stem.endswith("_mask")] for k, v in pools.items()}
    if a.source != "pano" and not pools["flat"]:
        sys.exit("no flat images found")
    if a.source != "flat" and not pools["pano"]:
        sys.exit("no panoramas found")
    pinned = pinned_splits(a.pano_dir)
    split_fn = lambda p, k: (pinned.get(p.name) or split_of(p, k)) if k == "pano" else split_of(p, k)
    by_split = {k: {s: [p for p in v if split_fn(p, k) == s] for s, _ in SPLITS[k]} for k, v in pools.items()}
    for k, v in by_split.items():
        if pools[k]:
            print(f"{k}: {len(pools[k])} sources -> " + ", ".join(f"{s} {len(x)}" for s, x in v.items()))

    # even k1..k4 spread: panorama squares from one bank; flat photos per resolution class, as wide as
    # the photo stays sharp (FlatLensChooser)
    banks = {}
    if pools["pano"]:
        banks["pano"] = LensBank(rng, PANO_SQUARE_HFOV_DEG, pool=max(200_000, 8 * a.n),
                                 accept=lambda L: np.degrees(L.theta_max) >= PANO_MIN_RIM_DEG)
    if pools["flat"]:
        banks["flat"] = FlatLensChooser(rng, pool=max(20_000, 2 * a.n))
    writers, files, t0 = {}, {}, time.time()
    pano_cache = {}
    previews = []
    for i in range(a.n):
        kind = pick_source(cfg, rng)
        split = "train" if a.preview else rng.choice([s for s, _ in SPLITS[kind]], p=[w for _, w in SPLITS[kind]])
        pool = by_split[kind][split] or pools[kind]          # tiny local pools may miss a split
        src = None
        while src is None:                                   # unreadable / tiny source: draw again
            path = pool[rng.integers(len(pool))]
            if kind == "pano":
                if path not in pano_cache:
                    if len(pano_cache) > 24:                # keep memory bounded (2048 x 1024 each)
                        pano_cache.pop(next(iter(pano_cache)))
                    pano_cache[path] = load_pano(path)
                src = pano_cache[path]
            else:
                src = cv2.imread(str(path))
                if src is not None and min(src.shape[:2]) < MIN_FLAT_SIDE:
                    src = None
        lens = banks["flat"].draw(rng, min(src.shape[:2])) if kind == "flat" else banks["pano"].draw(rng)
        img, L, info = make_sample(kind, src, cfg, rng, lens=lens)

        d = a.out / split / "images"
        if split not in writers:
            d.mkdir(parents=True, exist_ok=True)
            files[split] = open(a.out / split / "labels.csv", "w", newline="", encoding="utf-8")
            writers[split] = None
        name = f"{a.prefix}_{i:06d}.jpg"
        cv2.imwrite(str(d / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        row = dict(filename=name, **dict(zip(LABEL_COLS, L.params.to_list())),
                   source=f"{kind}:{path.parent.name}/{path.name}", **info)
        if writers[split] is None:
            writers[split] = csv.DictWriter(files[split], fieldnames=list(row.keys()))
            writers[split].writeheader()
        writers[split].writerow(row)
        if a.preview:
            previews.append((img, L, row))
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{a.n}  {el / (i + 1) * 1000:.0f} ms/img  eta {el / (i + 1) * (a.n - i - 1) / 60:.0f} min", flush=True)
    for f in files.values():
        f.close()
    print(f"[OK] {a.n} images -> {a.out}  ({(time.time() - t0) / max(a.n, 1) * 1000:.0f} ms/img)")
    if a.preview:
        write_preview(previews, a.out)


def write_preview(items, out: Path, size=256, cols=10):
    """Contact sheet of every image with its lens and look, plus each image undistorted by its own label
    (uncropped, full 1024 px copies in undistorted/)."""
    def caption(t, lines):
        for j, s in enumerate(lines):
            cv2.putText(t, s, (4, 14 + 13 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(t, s, (4, 14 + 13 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        return t

    def grid(tiles):
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])

    sheet, check = [], []
    und_dir = out / "undistorted"
    und_dir.mkdir(exist_ok=True)
    for k, (img, L, row) in enumerate(items):
        p = L.params
        t = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        src = row["kind"] if row["kind"] != "flat" else "flat:" + row["source"].split(":")[1].split("/")[0]
        sheet.append(caption(t, [f"#{k} {src} rim {row['theta_rim_deg']:.0f}deg fx {p.fx:.0f}",
                                 f"k {p.k1:+.3f} {p.k2:+.3f} {p.k3:+.3f} {p.k4:+.4f}",
                                 f"exp {row.get('exposure', 1):.2f} blur {row.get('blur_sigma', 0):.1f} jpg {row.get('jpeg_quality', 0)}"]))
        # whole distorted frame undistorted, no rim mask, black background (user rule, never a crop)
        full, view = undistort_check(img, p, row["theta_rim_deg"])
        cv2.imwrite(str(und_dir / f"{k:02d}_{row['filename']}"), full, [cv2.IMWRITE_JPEG_QUALITY, 92])
        u = cv2.resize(full, (size, size), interpolation=cv2.INTER_AREA)
        check.append(caption(u, [f"#{k} undistorted ({view})", f"rim {row['theta_rim_deg']:.0f}deg"]))
    cv2.imwrite(str(out / "preview_sheet.jpg"), grid(sheet), [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(out / "preview_undistorted.jpg"), grid(check), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[OK] preview_sheet.jpg, preview_undistorted.jpg, undistorted/ -> {out}")


if __name__ == "__main__":
    main()
