#!/usr/bin/env python3
"""Package + push the YOLO26n baseline (YOLO26n_baseline/train_yolo26n.py) to Kaggle.

Kaggle objects (all private, under the account whose kaggle.json --kaggle-dir points at;
default ~/.kaggle):
  dataset  yolo26n-baseline-code        train_yolo26n.py
  kernel   objdet-yolo26n-baseline      the training notebook (GPU, one T4)
  kernel   objdet-yolo26n-baseline-smoke   2 % of train, 3 epochs, exercises stop + resume
  dataset  yolo26n-baseline-ckpt        the run's resume.pt / best.pt / results.csv, so the
                                        plan can span 12-hour sessions
The images are not uploaded from here: the kernel attaches the team's dataset (DATASET_ID, or
--dataset <owner/slug> once the cleaned version is published under another name).

  python build_kaggle_yolo26n.py --build                 # write the notebook only, push nothing
  python build_kaggle_yolo26n.py --push --smoke          # check the setup end to end
  python build_kaggle_yolo26n.py --push                  # the real plan, session 1
  python build_kaggle_yolo26n.py --status / --log        # kernel status / log tail
  python build_kaggle_yolo26n.py --fetch                 # download the run dir to D:
  python build_kaggle_yolo26n.py --sync-ckpt             # publish it as yolo26n-baseline-ckpt
  python build_kaggle_yolo26n.py --push --resume         # next session, continuing from it
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE / "YOLO26n_baseline"
UP = HERE / "kaggle_upload"
CODE_DIR = UP / "yolo26n_pkg"
CKPT_DIR = UP / "yolo26n_ckpt"
FETCH_DIR = UP / "fetched"

DATASET_ID = "stayley/dataset-for-object-detection-new"   # the cleaned set, 4 classes
USER = CODE_ID = CKPT_ID = KERNEL_ID = SMOKE_KERNEL_ID = ""   # set by use_account()


def use_account(kaggle_dir: str | None) -> None:
    """Point the Kaggle CLI at `kaggle_dir`/kaggle.json and name every object after its owner."""
    global USER, CODE_ID, CKPT_ID, KERNEL_ID, SMOKE_KERNEL_ID
    d = Path(kaggle_dir).expanduser() if kaggle_dir else Path.home() / ".kaggle"
    cred = d / "kaggle.json"
    if not cred.exists():
        raise SystemExit(f"{cred} not found")
    os.environ["KAGGLE_CONFIG_DIR"] = str(d)      # inherited by the CLI subprocesses
    USER = json.loads(cred.read_text())["username"]
    CODE_ID = f"{USER}/yolo26n-baseline-code"
    CKPT_ID = f"{USER}/yolo26n-baseline-ckpt"
    KERNEL_ID = f"{USER}/objdet-yolo26n-baseline"
    SMOKE_KERNEL_ID = f"{USER}/objdet-yolo26n-baseline-smoke"
    print(f"kaggle account: {USER}  ({cred})")
ULTRALYTICS = "8.4.160"        # pinned: every session of one run must load the same checkpoint format
CKPT_FILES = ("resume.pt", "best.pt", "results.csv", "args.yaml")


def kaggle(*args: str, check: bool = True) -> str:
    """Run the Kaggle CLI as a module -- `kaggle` itself is not on PATH on this machine."""
    cmd = [sys.executable, "-m", "kaggle", *args]
    print("$ kaggle", " ".join(args), flush=True)
    # PYTHONUTF8: the CLI writes the kernel log with the locale encoding, and cp1252 cannot hold
    # ultralytics' progress bars -- the log came down empty and the command "failed"
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONUTF8": "1"})
    out = (r.stdout or "") + (r.stderr or "")
    print(out.rstrip())
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle CLI failed ({r.returncode})")
    return out


def wait_ready(dataset_id: str, tries: int = 60) -> None:
    """A kernel pushed before Kaggle finishes processing a dataset version mounts it EMPTY,
    with no error anywhere, so block until it is ready."""
    for i in range(tries):
        out = kaggle("datasets", "status", dataset_id, check=False).strip().lower()
        if "ready" in out:
            return
        if "error" in out or "fail" in out:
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


def publish(folder: Path, dataset_id: str, title: str, message: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": dataset_id, "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    if "ready" in kaggle("datasets", "status", dataset_id, check=False).lower():
        kaggle("datasets", "version", "-p", str(folder), "-m", message)
    else:
        kaggle("datasets", "create", "-p", str(folder))
    wait_ready(dataset_id)


# =========================================================================== code package
def build_code_package() -> None:
    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    CODE_DIR.mkdir(parents=True)
    shutil.copy2(PROJ / "train_yolo26n.py", CODE_DIR / "train_yolo26n.py")
    print(f"wrote {CODE_DIR}: train_yolo26n.py")


# =========================================================================== training kernel
CELL_INSTALL = r'''
# Kaggle's preinstalled ultralytics may be older or newer than the one the run started with; a
# resumed checkpoint must be read by the same version, so pin it.
!pip install -q "ultralytics==__ULTRALYTICS__"
import ultralytics
print("ultralytics", ultralytics.__version__)
'''

CELL_SETUP = r'''
import os, sys, json, time, shutil
from pathlib import Path

T0 = time.time()                         # the whole Kaggle session is capped at 12 hours
WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
os.chdir(WORK)                           # ultralytics drops yolo26n.pt / the AMP-check model in cwd
SMOKE = __SMOKE__

def tree(root, depth=2, prefix=""):
    if depth < 0 or not root.exists():
        return
    for q in sorted(root.iterdir())[:12]:
        print(f"{prefix}{q.name}{'/' if q.is_dir() else ''}")
        if q.is_dir():
            tree(q, depth - 1, prefix + "  ")

print("=== /kaggle/input ===")
tree(INPUT)

# Kaggle does not reliably mount attachments at /kaggle/input/<slug>: find things by their files.
code = next(INPUT.rglob("train_yolo26n.py"), None)
if code is None:
    raise SystemExit("train_yolo26n.py not found -- attach 'yolo26n-baseline-code'")
sys.path.insert(0, str(code.parent))
import train_yolo26n as ty

yamls = [q for q in INPUT.rglob("data.yaml") if (q.parent / "images").is_dir()]
if not yamls:
    raise SystemExit("no data.yaml with an images/ folder beside it -- attach the dataset")
RUN = WORK / "runs" / ("YOLO26n_baseline_smoke" if SMOKE else "YOLO26n_baseline")
DATA = ty.prepare_data_yaml(yamls[0], WORK)    # /kaggle/input is read-only; fix `path:` in a copy
print("code:", code, "\ndataset:", yamls[0].parent, "\nrun:", RUN)
print(DATA.read_text())
'''

CELL_CHECK = r'''
report = ty.check_dataset(DATA)
json.dump(report, open(WORK / "dataset_check.json", "w"), indent=2, default=str)
if not report["ok"]:
    raise SystemExit("dataset check failed -- see the report above")
'''

CELL_RESTORE = r'''
# The previous session's files (dataset yolo26n-baseline-ckpt), if attached. resume.pt still has
# the optimizer state; train() continues from it into this same run dir.
prev = next(INPUT.rglob("resume.pt"), None)
if prev is not None and not SMOKE:
    (RUN / "weights").mkdir(parents=True, exist_ok=True)
    for name in __CKPT_FILES__:
        src = prev.parent / name
        if src.exists():
            shutil.copy2(src, RUN / ("weights" if name.endswith(".pt") else "") / name)
    print("restored from", prev.parent, "->", ty.epochs_done(RUN), "(done, planned) epochs")
else:
    print("no checkpoint attached: new run")
'''

CELL_TRAIN = r'''
import torch
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

if SMOKE:
    # 2 % of train, 3 epochs: stop after the first epoch as if the session ran out, then resume
    # in a "new session" and finish -- the same path the real plan takes across sessions.
    ty.train(DATA, RUN, budget_hours=1e-6, device=0, epochs=3, fraction=0.02)
    print("\n=== smoke: resuming ===\n")
    ty.train(DATA, RUN, device=0)
else:
    spent = (time.time() - T0) / 3600
    budget = 11.2 - spent                # leave time for the final val and saving the outputs
    print(f"session time spent before training: {spent:.2f} h -> budget {budget:.2f} h")
    # one GPU on purpose: ultralytics runs multi-GPU in fresh DDP processes, which would lose
    # the resume.pt and budget callbacks
    EPOCHS = __EPOCHS__                  # None: HYP's plan; above a resumed run's plan: extends it
    ty.train(DATA, RUN, budget_hours=budget, device=0, **({"epochs": EPOCHS} if EPOCHS else {}))
'''

CELL_FINISH = r'''
done, plan = ty.epochs_done(RUN)
print(f"{done}/{plan} epochs complete")
summary = {"epochs_done": done, "epochs_planned": plan}
# The test split is scored once, when the plan is finished -- scoring it every session would
# turn it into a second validation set.
if done >= plan:
    summary["test"] = ty.test(DATA, RUN, device=0)
    print("TEST:", json.dumps(summary["test"], indent=2))
else:
    print("NOT FINISHED -- run --fetch and --sync-ckpt, then push again with --resume")
json.dump(summary, open(WORK / "metrics.json", "w"), indent=2)
for q in WORK.glob("*.pt"):                # downloaded weights, not outputs
    q.unlink()
'''


def build_kernel(smoke: bool, resume: bool, dataset: str, epochs: int | None = None) -> Path:
    sub = lambda s: (s.replace("__SMOKE__", str(smoke))
                      .replace("__EPOCHS__", str(epochs))
                      .replace("__ULTRALYTICS__", ULTRALYTICS)
                      .replace("__CKPT_FILES__", repr(CKPT_FILES)))
    cells = [
        ("markdown",
         "# YOLO26n baseline — object detection\n\n"
         "ultralytics' COCO-pretrained `yolo26n.pt`, fine-tuned on the team's dataset with plain "
         "ultralytics training (recipe: `HYP` in `train_yolo26n.py`). The run stops at an epoch "
         "boundary before the 12-hour limit and continues from `resume.pt` when "
         "`yolo26n-baseline-ckpt` is attached."
         + ("\n\n**Smoke run**: 2 % of train, 3 epochs, forced stop after epoch 1, then resume."
            if smoke else "")),
        ("code", sub(CELL_INSTALL)), ("code", sub(CELL_SETUP)), ("code", CELL_CHECK),
        ("code", sub(CELL_RESTORE)), ("code", sub(CELL_TRAIN)), ("code", CELL_FINISH),
    ]
    d = UP / ("kernel_yolo26n_smoke" if smoke else "kernel_yolo26n")
    d.mkdir(parents=True, exist_ok=True)
    code_file = "yolo26n_train.ipynb"
    (d / code_file).write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False),
                               encoding="utf-8")
    datasets = [CODE_ID, dataset] + ([CKPT_ID] if resume and not smoke else [])
    meta = {"id": SMOKE_KERNEL_ID if smoke else KERNEL_ID,
            "title": "ObjDet YOLO26n Baseline" + (" Smoke" if smoke else ""),
            "code_file": code_file, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True,       # pip + the COCO yolo26n.pt download
            "keywords": ["gpu"], "dataset_sources": datasets, "kernel_sources": [],
            "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {d / code_file}  (datasets={datasets})")
    return d


# =========================================================================== results
def fetch(kernel_id: str) -> Path:
    """Download the kernel's output to D:."""
    dst = FETCH_DIR / kernel_id.split("/")[1]
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    kaggle("kernels", "output", kernel_id, "-p", str(dst), "--force")
    for r in dst.rglob("resume.pt"):
        print("run dir:", r.parent.parent)
    return dst


def sync_ckpt(kernel_id: str) -> None:
    hit = next((FETCH_DIR / kernel_id.split("/")[1]).rglob("resume.pt"), None)
    if hit is None:
        raise SystemExit("no fetched run dir with weights/resume.pt -- run --fetch first")
    run = hit.parent.parent
    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR)
    CKPT_DIR.mkdir(parents=True)
    # flat files only: the next session puts the .pt files back under weights/
    for name in CKPT_FILES:
        src = run / ("weights" if name.endswith(".pt") else "") / name
        if src.exists():
            shutil.copy2(src, CKPT_DIR / name)
    print("publishing:", sorted(p.name for p in CKPT_DIR.iterdir()))
    publish(CKPT_DIR, CKPT_ID, "YOLO26n Baseline Ckpt", "next session")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="write package + notebook only")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="attach yolo26n-baseline-ckpt")
    ap.add_argument("--dataset", default=DATASET_ID, help="Kaggle dataset holding yolo/data.yaml")
    ap.add_argument("--kaggle-dir", help="folder with the kaggle.json to use (default ~/.kaggle)")
    ap.add_argument("--epochs", type=int, help="plan length; with --resume, a larger value "
                                               "extends a finished or running plan")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--sync-ckpt", action="store_true")
    a = ap.parse_args()
    # the CLI's output (progress bars) is UTF-8; a cp1252 console or pipe cannot print it
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    use_account(a.kaggle_dir)
    kid = SMOKE_KERNEL_ID if a.smoke else KERNEL_ID

    if a.status:
        kaggle("kernels", "status", kid, check=False)
    elif a.log:
        for lg in fetch(kid).glob("*.log"):
            text = "".join(x.get("data", "") for x in json.loads(lg.read_text(encoding="utf-8")))
            print("\n".join(text.splitlines()[-60:]))
    elif a.fetch:
        fetch(kid)
    elif a.sync_ckpt:
        sync_ckpt(kid)
    elif a.build or a.push:
        build_code_package()
        d = build_kernel(a.smoke, a.resume, a.dataset, a.epochs)
        if a.push:
            publish(CODE_DIR, CODE_ID, "YOLO26n Baseline Code", "sync code")
            if a.resume and not a.smoke:
                wait_ready(CKPT_ID)
            kaggle("kernels", "push", "-p", str(d))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
