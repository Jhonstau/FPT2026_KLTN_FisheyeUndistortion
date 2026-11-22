#!/usr/bin/env python3
"""Package + push the BezierLaneNet (ResNet-18) baseline to Kaggle.

Kaggle objects (account dangnguyenminhduy, all private):

  kernel   bezier-prep-{tusimple,culane,curvelanes}   CPU only: raw mirror -> <DS>_bz.zip
  dataset  bezier-baseline-code                       bezier_src.zip -- LaneDetection_baseline/
  kernel   bezier-baseline(-smoke)                    the training notebook (GPU)
  dataset  bezier-baseline-v2-ckpt                    the run dir (last.pt, logs), so the 30-epoch
                                                      plan can span 12-hour sessions

v2 retrains on the re-cleaned CSV at the repo root (cleaned_laneDataset.csv, +7,185 rows,
mostly CurveLanes). That CSV has no curve_class, which the split and the per-class test report
need, so --push-csv adds it back (see build_csv) and publishes it as `bezier-baseline-csv`; the
prep kernels must then be re-run, since the new rows' images are not in the v1 *_bz.zip files.
v1 (laneatt-code CSV) results stay under fetched/bezier-baseline.

Why prep: 59 % of the images are CurveLanes at 2560x1440, and Kaggle's 4 CPU cores decode those
at ~88 img/s (measured by the LaneATT prep) -- ~35 min/epoch of pure JPEG decoding. The prep
shrinks every image once, to the smallest size that still covers the 288x800 input (CurveLanes
800x450, CULane 800x288), and packs it under the CSV's own member names. Labels stay in
original-image pixels; MultiLaneDataset rescales them by the decoded size. The prep also packs
the CULane / CurveLanes GT label files, which the F1 evaluation reads.

  python build_kaggle_bezier.py --push-csv           # curve_class-augmented CSV -> Kaggle
  python build_kaggle_bezier.py --push-prep          # 3 CPU kernels (no GPU quota)
  python build_kaggle_bezier.py --prep-status
  python build_kaggle_bezier.py --push --smoke       # 2 % of train, exercises stop + resume
  python build_kaggle_bezier.py --push               # the real 30-epoch plan, session 1
  python build_kaggle_bezier.py --status / --log     # kernel status / log tail
  python build_kaggle_bezier.py --fetch              # download the run dir to D:
  python build_kaggle_bezier.py --sync-ckpt          # publish the fetched run dir as a dataset
  python build_kaggle_bezier.py --push --resume      # next session, continuing from it
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE / "LaneDetection_baseline"            # the team's baseline folder
UP = HERE / "kaggle_upload"
CODE_DIR = UP / "bezier_pkg"
CKPT_DIR = UP / "bezier_v2_ckpt"
FETCH_DIR = UP / "fetched"

USER = "dangnguyenminhduy"
CSV_DIR = UP / "bezier_csv"
NEW_CSV = HERE.parents[1] / "cleaned_laneDataset.csv"                    # repo root, re-cleaned
OLD_CSV = HERE.parent / "kaggle_upload" / "laneatt_pkg" / "cleaned_laneDataset.csv"   # v1

CSV_ID = f"{USER}/bezier-baseline-csv"
CODE_ID = f"{USER}/bezier-baseline-code"
CKPT_ID = f"{USER}/bezier-baseline-v2-ckpt"
KERNEL_ID = f"{USER}/bezier-baseline-v2"
SMOKE_KERNEL_ID = f"{USER}/bezier-baseline-v2-smoke"
RUN_NAME = "ResNet18_Bezier_baseline_v2"
SEED = None                     # set by use_seed(): a repeat of the v2 run with another training seed


def use_seed(seed: int) -> None:
    """Name every Kaggle object of a repeat run after its seed, so it never touches the seed-0 run.
    The data split stays on seed 0 (CFG["seed"] also drives tu.make_split): only the training
    randomness -- weight init of the head, shuffling, augmentation -- changes."""
    global SEED, CKPT_ID, KERNEL_ID, RUN_NAME, CKPT_DIR
    SEED = seed
    CKPT_ID = f"{USER}/bezier-baseline-v2-seed{seed}-ckpt"
    KERNEL_ID = f"{USER}/bezier-baseline-v2-seed{seed}"
    RUN_NAME = f"ResNet18_Bezier_baseline_v2_seed{seed}"
    CKPT_DIR = UP / f"bezier_v2_seed{seed}_ckpt"

RAW = {"TuSimple": "manideep1108/tusimple",
       "CULane": "manideep1108/culane",
       "CurveLanes": "bnyadmohammed/curvelanes"}
PREP_KERNELS = {ds: f"{USER}/bezier-prep-{ds.lower()}" for ds in RAW}


def kaggle(*args: str, check: bool = True) -> str:
    """Run the Kaggle CLI as a module -- `kaggle` itself is not on PATH on this machine."""
    exe = Path(sys.executable).with_name("kaggle.exe")    # kaggle 1.7 has no `python -m kaggle`
    cmd = [str(exe), *args] if exe.exists() else [sys.executable, "-m", "kaggle", *args]
    print("$ kaggle", " ".join(args), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    print(out.rstrip())
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle CLI failed ({r.returncode})")
    return out


def wait_ready(dataset_id: str, tries: int = 60) -> None:
    """A kernel pushed before Kaggle finishes processing a dataset version mounts it EMPTY,
    with no error anywhere (this cost the UFLD arm a smoke run), so block until it is ready."""
    for i in range(tries):
        out = kaggle("datasets", "status", dataset_id, check=False).strip().lower()
        if "ready" in out:
            return
        if "403" in out:            # a just-created dataset is briefly not visible yet
            pass
        elif "error" in out or "fail" in out:
            raise SystemExit(f"{dataset_id} failed to process: {out}")
        print(f"  ... {dataset_id} still processing ({i + 1}/{tries})")
        time.sleep(15)
    raise SystemExit(f"{dataset_id} not ready after {tries * 15}s")


def notebook(cells: list[tuple[str, str]]) -> dict:
    return {"cells": [{"cell_type": t, "metadata": {}, "source": src.strip("\n"),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})}
                      for t, src in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def write_kernel(d: Path, kid: str, title: str, code_file: str, nb: dict, gpu: bool,
                 datasets: list[str], kernels: list[str]) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / code_file).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": kid, "title": title, "code_file": code_file, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu,
            "enable_tpu": False, "enable_internet": True, "keywords": [],
            "dataset_sources": datasets, "kernel_sources": kernels,
            "competition_sources": [], "model_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {d / code_file}  (datasets={datasets}, kernels={kernels})")
    return d


# =========================================================================== CSV
CURVE_COLS = ["n_oob", "sag_max", "sag_mean", "ang_max", "curve_class"]


def bezier_sag_max(s: str) -> float:
    """Image-level sag (max deviation from the chord / chord length, label.lane_curvature) of
    the cubic Bezier lanes, sampled at 100 points."""
    import ast
    import numpy as np
    try:
        cp = json.loads(s)
    except ValueError:
        cp = ast.literal_eval(s)
    cp = np.asarray(cp, np.float64).reshape(-1, 4, 2)
    if not len(cp):
        return 0.0
    t = np.linspace(0.0, 1.0, 100)[:, None]
    basis = np.hstack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3])
    pts = np.einsum("tk,lkd->ltd", basis, cp)
    v = pts[:, -1] - pts[:, 0]
    chord = np.hypot(v[:, 0], v[:, 1]) + 1e-9
    d = pts - pts[:, :1]
    cross = (v[:, None, 0] * d[..., 1] - v[:, None, 1] * d[..., 0]) / chord[:, None]
    return float((np.abs(cross).max(1) / chord).max())


def build_csv() -> None:
    """The new CSV + curve_class. The raw zips are not on this machine, so the exact metric
    (sag of the cleaned polylines, get_dataset.ipynb) cannot be recomputed: rows already in the
    v1 CSV keep their v1 curvature columns -- the classes every other model was reported on --
    and only the new rows get the class from their Bezier label (87 % agreement with the exact
    metric on the v1 rows), with the same thresholds: sag < 0.01 straight, >= 0.05 sharp."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv(NEW_CSV, low_memory=False)
    old = pd.read_csv(OLD_CSV, low_memory=False, usecols=["image"] + CURVE_COLS)
    df = df.merge(old.drop_duplicates("image"), on="image", how="left", validate="m:1")
    new = df["curve_class"].isna()
    sag = df.loc[new, "bezier_label"].map(bezier_sag_max)
    df.loc[new, "sag_max"] = sag
    df.loc[new, "curve_class"] = pd.cut(sag, [-np.inf, 0.010, 0.050, np.inf],
                                        labels=["straight", "curve", "sharp"]).astype(str)
    print(f"{len(df):,} rows, {int(new.sum()):,} without a v1 curve_class (Bezier-derived)")
    print(pd.crosstab([df["dataset"], new.map({False: "v1", True: "new"})],
                      df["curve_class"]).to_string())
    assert df["curve_class"].notna().all()
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_DIR / "cleaned_laneDataset.csv", index=False)
    (CSV_DIR / "dataset-metadata.json").write_text(json.dumps(
        {"title": "Bezier Baseline CSV", "id": CSV_ID,
         "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    print("wrote", CSV_DIR / "cleaned_laneDataset.csv")


def push_csv() -> None:
    build_csv()
    if "ready" in kaggle("datasets", "status", CSV_ID, check=False).lower():
        kaggle("datasets", "version", "-p", str(CSV_DIR), "-m", "rebuild CSV")
        time.sleep(60)
    else:
        kaggle("datasets", "create", "-p", str(CSV_DIR))
    wait_ready(CSV_ID)


# =========================================================================== prep kernels
PREP_CODE = r'''
import time, json, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

DS      = "__DS__"
IN_H, IN_W = 288, 800        # BezierLaneNet's input; images shrink only as far as still covers it
QUALITY = 92
WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")

csvs = list(INPUT.rglob("cleaned_laneDataset.csv"))
if not csvs:
    raise SystemExit("cleaned_laneDataset.csv not found -- attach 'bezier-baseline-csv'")
df = pd.read_csv(csvs[0], low_memory=False,
                 usecols=["dataset", "image", "label", "img_w", "img_h"])
df = df[df["dataset"] == DS].reset_index(drop=True)
print(f"{DS}: {len(df):,} rows")

# The CSV's paths follow the project's own zips, not the public mirrors' layout (CULane's zip
# nests driver_*frame/ twice, the mirror does not). Key every file on its last 3 path components,
# which is unique in all three sets and blind to whatever prefix sits above it. No bare-filename
# fallback: CULane names every frame 00000.jpg, 00030.jpg, ... so that would silently mismatch.
def key(p):
    return "/".join(Path(str(p)).parts[-3:]).lower()

t0, index = time.time(), {}
csv_root = csvs[0].parent               # the CSV attachment: nothing to index there
for p in INPUT.rglob("*"):
    if p.suffix.lower() in (".jpg", ".png", ".txt", ".json") and csv_root not in p.parents:
        index.setdefault(key(p), p)
print(f"indexed {len(index):,} files in {time.time() - t0:.0f}s")

images = [(r.image, index.get(key(r.image)), (int(r.img_h), int(r.img_w)))
          for r in df.itertuples(index=False)]
labels = [] if DS == "TuSimple" else sorted({r.label for r in df.itertuples(index=False)
                                             if isinstance(r.label, str)})
labels = [(m, index.get(key(m))) for m in labels]

miss_img = [m for m, p, _ in images if p is None]
miss_lbl = [m for m, p in labels if p is None]
print(f"images resolved {len(images) - len(miss_img):,}/{len(images):,} | "
      f"labels resolved {len(labels) - len(miss_lbl):,}/{len(labels):,}")
for m in (miss_img + miss_lbl)[:10]:
    print("  MISSING:", m)
if len(miss_img) > 0.001 * len(images):
    raise SystemExit("too many images missing -- the mirror layout does not match the CSV")
'''

PREP_PACK = r'''
enc = [int(cv2.IMWRITE_JPEG_QUALITY), QUALITY]

def convert(item):
    member, path, (h0, w0) = item
    s = min(1.0, max(IN_W / w0, IN_H / h0))
    # libjpeg can decode straight at 1/2 or 1/4 scale (DCT scaling): far cheaper than a full
    # 2560x1440 decode, and still larger than the target so INTER_AREA does the final step.
    flag, f = cv2.IMREAD_COLOR, 1
    if s <= 0.25:
        flag, f = cv2.IMREAD_REDUCED_COLOR_4, 4
    elif s <= 0.5:
        flag, f = cv2.IMREAD_REDUCED_COLOR_2, 2
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if img is None:
        return member, None, "undecodable"
    # the CSV's img_w/img_h is what the labels' pixel coordinates refer to; a raw image of a
    # different size would get silently wrong targets, so flag it instead
    if abs(img.shape[0] - h0 / f) > 1 or abs(img.shape[1] - w0 / f) > 1:
        return member, None, f"size {img.shape[:2]}x{f} != csv {(h0, w0)}"
    size = (round(w0 * s), round(h0 * s))
    if (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    ok, out = cv2.imencode(".jpg", img, enc)
    return member, (out.tobytes() if ok else None), (None if ok else "encode failed")

todo = [it for it in images if it[1] is not None]
out_zip = WORK / f"{DS}_bz.zip"
failed, written, t0 = [], 0, time.time()
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_STORED) as zf, ThreadPoolExecutor(4) as pool:
    for i in range(0, len(todo), 512):
        for member, blob, err in pool.map(convert, todo[i:i + 512]):
            if blob is None:
                failed.append((member, err))
                continue
            zf.writestr(member, blob)
            written += 1
        if (i // 512) % 20 == 0 or i + 512 >= len(todo):
            done = min(i + 512, len(todo))
            rate = done / max(1e-9, time.time() - t0)
            print(f"  {done:,}/{len(todo):,}  {rate:.0f} img/s  "
                  f"eta {(len(todo) - done) / max(1e-9, rate) / 60:.1f} min", flush=True)
    for member, path in labels:                      # GT files for the F1 evaluation, verbatim
        if path is not None:
            zf.writestr(member, path.read_bytes())

size_gb = out_zip.stat().st_size / 2**30
print(f"\nwrote {out_zip.name}: {written:,} images + {len(labels) - len(miss_lbl):,} labels, "
      f"{size_gb:.2f} GB, {time.time() - t0:.0f}s, {len(failed)} failed")
for m, e in failed[:10]:
    print("  FAILED:", m, e)
json.dump({"dataset": DS, "rows": len(images), "written": written,
           "n_missing_images": len(miss_img), "missing_images": miss_img[:50],
           "n_labels": len(labels), "n_missing_labels": len(miss_lbl),
           "missing_labels": miss_lbl[:50], "n_failed": len(failed), "failed": failed[:50],
           "size_gb": size_gb, "cover": [IN_H, IN_W], "quality": QUALITY},
          open(WORK / f"prep_{DS}_bz.json", "w"), indent=2)
'''

PREP_VERIFY = r'''
# Read members back the way MultiLaneDataset will, and check they cover the network input.
with zipfile.ZipFile(out_zip) as zf:
    names = set(zf.namelist())
    for m, _, (h0, w0) in todo[:: max(1, len(todo) // 5)][:5]:
        img = cv2.imdecode(np.frombuffer(zf.read(m), np.uint8), cv2.IMREAD_COLOR)
        print(f"  {m}  {h0}x{w0} -> {img.shape[0]}x{img.shape[1]}")
        assert img.shape[0] >= IN_H - 1 and img.shape[1] >= IN_W - 1, img.shape
    assert all(m in names for m, p in labels if p is not None)
print("OK")
'''


def build_prep(ds: str) -> Path:
    nb = notebook([
        ("markdown", f"# BezierLaneNet prep — {ds} → `{ds}_bz.zip`\n\n"
                     f"Reads every {ds} image referenced by `cleaned_laneDataset.csv` from the "
                     f"mounted mirror `{RAW[ds]}`, shrinks it to the smallest size that still "
                     f"covers the 288×800 network input, and packs it (plus the GT label files) "
                     f"under the CSV's own member names. CPU only — no GPU quota."),
        ("code", PREP_CODE.replace("__DS__", ds)),
        ("code", PREP_PACK),
        ("code", PREP_VERIFY),
    ])
    return write_kernel(UP / f"prep_{ds.lower()}", PREP_KERNELS[ds], f"Bezier Prep {ds}",
                        f"prep_{ds.lower()}.ipynb", nb, gpu=False,
                        datasets=[CSV_ID, RAW[ds]], kernels=[])


# =========================================================================== code package
def build_code_package() -> None:
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    zpath = CODE_DIR / "bezier_src.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PROJ.rglob("*")):
            rel = p.relative_to(PROJ)
            if p.is_dir() or "__pycache__" in rel.parts or rel.parts[0] == "runs":
                continue
            if p.suffix in (".py", ".ipynb", ".txt", ".md"):
                z.write(p, rel.as_posix())
    (CODE_DIR / "dataset-metadata.json").write_text(json.dumps(
        {"title": "Bezier Baseline Code", "id": CODE_ID,
         "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    names = zipfile.ZipFile(zpath).namelist()
    print(f"wrote {zpath} ({zpath.stat().st_size / 1024:.0f} KB): {len(names)} files")
    for n in names:
        print("   ", n)


def push_code() -> None:
    build_code_package()
    exists = "ready" in kaggle("datasets", "status", CODE_ID, check=False).lower()
    if exists:
        kaggle("datasets", "version", "-p", str(CODE_DIR), "-m", "sync baseline code", "-d")
        time.sleep(60)          # status still reads "ready" for the OLD version right after upload
    else:
        kaggle("datasets", "create", "-p", str(CODE_DIR))
    wait_ready(CODE_ID)


# =========================================================================== training kernel
CELL_SETUP = r'''
import os, sys, json, time, shutil, zipfile
from pathlib import Path

T0 = time.time()                         # the whole Kaggle session is capped at 12 hours
WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")

def tree(root, depth=2, prefix=""):
    if depth < 0 or not root.exists():
        return
    for q in sorted(root.iterdir())[:12]:
        print(f"{prefix}{q.name}{'/' if q.is_dir() else ''}")
        if q.is_dir():
            tree(q, depth - 1, prefix + "  ")

print("=== /kaggle/input ===")
tree(INPUT)

# Kaggle does not reliably mount attachments at /kaggle/input/<slug>, and it extracts uploaded
# archives, so everything is located by searching for the files themselves.
def locate(marker, archive, label):
    hits = list(INPUT.rglob(marker))
    if hits:
        return hits[0].parents[len(Path(marker).parts) - 1]
    zips = list(INPUT.rglob(archive))
    if not zips:
        raise SystemExit(f"{label} not found under /kaggle/input ({marker} / {archive})")
    dst = WORK / f"src_{label}"
    if not dst.exists():
        zipfile.ZipFile(zips[0]).extractall(dst)
    return dst

CODE = locate("Model/baseline_model.py", "bezier_src.zip", "bezier")
sys.path.insert(0, str(CODE))
CSV = next(INPUT.rglob("cleaned_laneDataset.csv"))

SOURCES = {}
for ds in ("TuSimple", "CULane", "CurveLanes"):
    hit = next(iter(INPUT.rglob(f"{ds}_bz.zip")), None)
    if hit is None:                      # extracted by Kaggle: a folder holding the members
        hit = next((p for p in INPUT.rglob(f"{ds}_bz") if p.is_dir()), None)
    if hit is None:
        raise SystemExit(f"{ds}_bz.zip not mounted -- attach kernel {ds.lower()} prep output")
    SOURCES[ds] = hit
    print(f"{ds:11s} {hit}")

# the previous session's run dir (dataset bezier-baseline-v2-ckpt), if attached
PREV = next((p.parent for p in INPUT.rglob("last.pt") if (p.parent / "history.csv").exists()),
            None)
print("code:", CODE, "| csv:", CSV, "| resume from:", PREV)
'''

CELL_IMPORTS = r'''
import numpy as np
import pandas as pd
import torch

from Model.baseline_model import BezierLaneNet
from Model.utils.loss import HungarianBezierLoss
from utils import train_utils as tu

tu.ZIPS.update(SOURCES)                  # zip or folder; images pre-shrunk by the prep kernels
tu.RUNS_ROOT = WORK / "runs"             # CODE sits under the read-only /kaggle/input

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "",
      "| torch", torch.__version__)
'''

# identical to train_baseline.ipynb's CFG; only the Kaggle-specific keys are appended
CELL_CFG = r'''
CFG = dict(
    split_ratios   = (0.98, 0.01, 0.01),
    epochs         = 30,
    batch_size     = 16,
    input_size     = (288, 800),
    lr             = 6e-4,
    weight_decay   = 1e-4,
    warmup_epochs  = 3,
    grad_clip      = 10.0,
    train_fraction = 1.0,
    amp            = torch.cuda.is_available(),
    seed           = 0,
    num_workers     = 4,             # Kaggle has 4 CPU cores (train_baseline.ipynb: 8)
    prefetch_factor = 2,
    loader_timeout  = 300,
    thresh     = 0.5,
    lmw        = 9,
    eval_every = 2,
    bar_every      = 10,
    log_every_step = 20,
    save_every     = 5,
)
SMOKE = __SMOKE__
if SMOKE:
    # 2 % of train, 2 epochs; the budget is forced tiny so fit() stops after epoch 1 exactly as
    # it would at the 12-hour wall, then the resume cell continues -- every path of the real plan
    CFG.update(train_fraction=0.02, epochs=2, eval_every=1, save_every=1)

RUN_DIR = tu.prepare(CFG, device, run_name="__RUN_NAME__")
if PREV is not None and not (RUN_DIR / "last.pt").exists():
    shutil.copytree(PREV, RUN_DIR, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("dataset-metadata.json"))
    print("copied previous session's run dir:", sorted(p.name for p in RUN_DIR.iterdir()))
'''

CELL_DATA = r'''
df = pd.read_csv(CSV, low_memory=False)
df = tu.split_dataframe(df, CFG)

# every member must be present, or the run would quietly train on a subset
for ds, src in SOURCES.items():
    if src.is_dir():
        have = lambda m, src=src: (src / m).exists()
    else:
        names = set(zipfile.ZipFile(src).namelist())
        have = names.__contains__
    sub = df[df["dataset"] == ds]
    need = list(sub["image"]) + ([] if ds == "TuSimple" else
                                 list(sub.loc[sub["subset"] != "train", "label"].dropna()))
    miss = [m for m in need if not have(m)]
    print(f"{ds:11s} {len(need) - len(miss):,}/{len(need):,} members present")
    if miss:
        raise SystemExit(f"{ds}: {len(miss)} members missing, e.g. {miss[:3]}")

TRAIN_SEED = __TRAIN_SEED__
if TRAIN_SEED is not None:
    # split above was made with CFG["seed"] = 0, the same test set as the seed-0 run;
    # everything from here on (loaders, augmentation, model init) uses the repeat's seed
    CFG["seed"] = TRAIN_SEED
    tu.seed_everything(TRAIN_SEED)
    print("training seed:", TRAIN_SEED, "| split seed: 0")

data = tu.build_data(df, CFG)
tu.preview_augment(data, CFG)
'''

CELL_MODEL = r'''
def new_trainer():
    model = BezierLaneNet(backbone_name="resnet18", backbone_pretrained=True,
                          flip_fusion="dcn", dilations=(4, 8))
    criterion = HungarianBezierLoss()
    return tu.build_trainer(model, criterion, CFG, device,
                            steps_per_epoch=len(data.train_loader))

trainer = new_trainer()
start_epoch = 1
if (RUN_DIR / "last.pt").exists():
    ckpt = tu.resume(trainer, RUN_DIR / "last.pt")
    start_epoch = ckpt["epoch"] + 1
print("start epoch:", start_epoch)
'''

CELL_FIT = r'''
# stop at an epoch boundary while there is still time to evaluate and save the outputs
spent = (time.time() - T0) / 3600
CFG["budget_hours"] = 1e-6 if SMOKE else 11.2 - spent
print(f"session time spent before fit: {spent:.2f} h -> budget {CFG['budget_hours']:.2f} h")
logger = tu.fit(trainer, data, RUN_DIR, start_epoch=start_epoch,
                note="baseline ResNet-18, 30 epoch, AdamW 6e-4 + cosine (Kaggle)")
'''

CELL_SMOKE_RESUME = r'''
# SMOKE ONLY: pretend this is the next session -- fresh model and trainer, resume from last.pt
if SMOKE:
    CFG["budget_hours"] = None
    trainer = new_trainer()
    ckpt = tu.resume(trainer, RUN_DIR / "last.pt")
    logger = tu.fit(trainer, data, RUN_DIR, start_epoch=ckpt["epoch"] + 1,
                    note="smoke: resumed")
'''

CELL_FINISH = r'''
done = len(tu.load_run(RUN_DIR).history) >= CFG["epochs"]
print(tu.load_run(RUN_DIR).summary())
if done:
    run = tu.load_run(RUN_DIR)
    tu.plot_history(run)
    tu.plot_diagnostics(run)
    tu.plot_f1_breakdown(run)
    tu.load_best(trainer, RUN_DIR)
    res = tu.evaluate_run(trainer, data, RUN_DIR)
    tu.show_predictions(trainer, data, res.best_t, run_dir=RUN_DIR)
else:
    print("NOT FINISHED -- fetch this run dir, publish it as bezier-baseline-v2-ckpt, and push "
          "the kernel again with --resume")
'''


def build_kernel(smoke: bool, resume: bool) -> Path:
    sub = lambda s: (s.replace("__SMOKE__", str(smoke))
                      .replace("__RUN_NAME__", RUN_NAME + ("_smoke" if smoke else "")))
    cells = [("markdown", "# BezierLaneNet baseline (ResNet-18) — Kaggle\n\n"
                          "Same code, CFG and split as `train_baseline.ipynb`; images come "
                          "pre-shrunk from the `bezier-prep-*` kernels. The run stops at an "
                          "epoch boundary before the 12-hour limit and continues from `last.pt` "
                          "when `bezier-baseline-v2-ckpt` is attached."),
             ("code", CELL_SETUP), ("code", CELL_IMPORTS), ("code", sub(CELL_CFG)),
             ("code", CELL_DATA.replace("__TRAIN_SEED__", str(SEED))), ("code", CELL_MODEL), ("code", CELL_FIT)]
    if smoke:
        cells.append(("code", CELL_SMOKE_RESUME))
    cells.append(("code", CELL_FINISH))
    datasets = [CSV_ID, CODE_ID] + ([CKPT_ID] if resume and not smoke else [])
    kid = SMOKE_KERNEL_ID if smoke else KERNEL_ID
    folder = "kernel_smoke" if smoke else ("kernel" if SEED is None else f"kernel_seed{SEED}")
    return write_kernel(UP / folder, kid,
                        "Bezier Baseline V2" + (" Smoke" if smoke else "")
                        + (f" Seed{SEED}" if SEED is not None else ""),
                        "bezier_train.ipynb", notebook(cells), gpu=True,
                        datasets=datasets, kernels=list(PREP_KERNELS.values()))


# =========================================================================== results
def fetch(kernel_id: str) -> Path:
    """Download the kernel's output to D: -- the run dir the README asks to hand back."""
    dst = FETCH_DIR / kernel_id.split("/")[1]
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    kaggle("kernels", "output", kernel_id, "-p", str(dst), "--force")
    runs = [p for p in dst.rglob("history.csv")]
    for h in runs:
        print("run dir:", h.parent, sorted(q.name for q in h.parent.iterdir()))
    return dst


def sync_ckpt(kernel_id: str) -> None:
    src = next((h.parent for h in (FETCH_DIR / kernel_id.split("/")[1]).rglob("history.csv")),
               None)
    if src is None or not (src / "last.pt").exists():
        raise SystemExit("no fetched run dir with last.pt -- run --fetch first")
    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR)
    # flat files only (a zipped sub-folder may not be extracted on Kaggle); the epoch snapshots
    # stay on D: -- the next session needs last.pt, best.pt and the logs
    CKPT_DIR.mkdir(parents=True)
    for p in src.iterdir():
        if p.is_file() and p.suffix != ".png":
            shutil.copy2(p, CKPT_DIR / p.name)
    (CKPT_DIR / "dataset-metadata.json").write_text(json.dumps(
        {"title": "Bezier Baseline Ckpt" + (f" Seed{SEED}" if SEED is not None else ""),
         "id": CKPT_ID,
         "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    print("publishing:", sorted(p.name for p in CKPT_DIR.iterdir()))
    exists = "ready" in kaggle("datasets", "status", CKPT_ID, check=False).lower()
    if exists:
        kaggle("datasets", "version", "-p", str(CKPT_DIR), "-m", "next session")
    else:
        kaggle("datasets", "create", "-p", str(CKPT_DIR))
    wait_ready(CKPT_ID)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push-csv", action="store_true")
    ap.add_argument("--push-prep", action="store_true")
    ap.add_argument("--prep-status", action="store_true")
    ap.add_argument("--build", action="store_true", help="write package + notebook only")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="attach bezier-baseline-v2-ckpt")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--sync-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, help="repeat the v2 run with this training seed "
                    "(own kernel + ckpt dataset; split and code stay as seed 0)")
    a = ap.parse_args()
    if a.seed is not None:
        if a.smoke:
            raise SystemExit("--seed repeats the full run; smoke-test with the seed-0 kernel")
        use_seed(a.seed)
    kid = SMOKE_KERNEL_ID if a.smoke else KERNEL_ID

    if a.push_csv:
        push_csv()
        return
    if a.push_prep:
        for ds in RAW:
            kaggle("kernels", "push", "-p", str(build_prep(ds)))
        return
    if a.prep_status:
        for k in PREP_KERNELS.values():
            kaggle("kernels", "status", k, check=False)
        return
    if a.status:
        kaggle("kernels", "status", kid, check=False)
        return
    if a.log:
        d = fetch(kid)
        for lg in d.glob("*.log"):
            text = "".join(x.get("data", "") for x in json.loads(lg.read_text(encoding="utf-8")))
            print("\n".join(text.splitlines()[-60:]))
        return
    if a.fetch:
        fetch(kid)
        return
    if a.sync_ckpt:
        sync_ckpt(kid)
        return
    if a.build or a.push:
        if SEED is not None:
            pass                # reuse the published bezier-baseline-code as-is
        elif a.push:
            push_code()
        else:
            build_code_package()
        d = build_kernel(a.smoke, a.resume)
        if a.push:
            if a.resume and not a.smoke:
                wait_ready(CKPT_ID)
            kaggle("kernels", "push", "-p", str(d))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
