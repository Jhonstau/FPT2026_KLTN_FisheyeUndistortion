#!/usr/bin/env python3
"""YOLO26n object-detection baseline: ultralytics' COCO-pretrained `yolo26n.pt`, fine-tuned on the
team's YOLO-format dataset. Plain ultralytics training -- no custom backbone, loss or loop -- with
a recipe tuned for dashcam footage (MuSGD, cosine lr, lighter colour/geometry augmentation). It sits
beside the YOLO11n baseline (../YOLO11n_baseline) and the YOLO26n + Bezier-backbone arm
(../TrainObjDetect).

  python train_yolo26n.py check --data path/to/yolo/data.yaml    # dataset report, trains nothing
  python train_yolo26n.py train --data path/to/yolo/data.yaml    # train, or resume the run dir
  python train_yolo26n.py test  --data path/to/yolo/data.yaml    # best.pt on the test split

`train` resumes by itself: if <run>/weights/resume.pt exists, it continues that run instead of
starting over. ultralytics strips the optimizer out of last.pt whenever training ends -- including
a stop forced by `--budget-hours` -- so resume.pt is an untouched copy of last.pt taken every epoch.
The Kaggle notebook built by build_kaggle_yolo26n.py imports this file and calls the same functions.
"""
from __future__ import annotations

import argparse
import shutil
import time
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE / "runs" / "YOLO26n_baseline"
WEIGHTS = "yolo26n.pt"                    # COCO-pretrained; ultralytics downloads it on first use
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Fixed so every session and every rerun trains the same recipe. Everything not listed is the
# ultralytics default (loss gains, remaining augmentation).
HYP = dict(
    # Training
    epochs=60,
    batch=32,
    imgsz=640,
    workers=4,
    patience=35,         # early stop is on; its counter is not saved, so it restarts on every resume
    amp=True,
    seed=0,
    deterministic=True,

    # Optimizer / scheduler
    optimizer="MuSGD",   # explicit: "auto" would pick from the iteration count, i.e. the dataset size
    lr0=0.0054,
    lrf=0.0495,
    cos_lr=True,
    warmup_epochs=3.0,
    momentum=0.937,
    weight_decay=0.0005,

    # Augmentation tuned for dashcam
    mosaic=0.9,
    close_mosaic=15,
    mixup=0.05,
    copy_paste=0.0,
    hsv_h=0.015,
    hsv_s=0.5,
    hsv_v=0.35,
    degrees=0.0,
    translate=0.10,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    fliplr=0.5,
    flipud=0.0,
)


# =========================================================================== data.yaml
def prepare_data_yaml(src: str | Path, out_dir: str | Path) -> Path:
    """Write a copy of `src` whose `path:` points at the folder the yaml actually sits in.

    The dataset's data.yaml carries the absolute Windows path it was built on, which exists on
    nobody else's machine (and never on Kaggle, where /kaggle/input is read-only too)."""
    src = Path(src).resolve()
    spec = yaml.safe_load(src.read_text(encoding="utf-8"))
    root = Path(str(spec.get("path") or ""))
    if not (root.is_absolute() and root.is_dir()):
        spec["path"] = str(src.parent)
    out = Path(out_dir) / "data.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def _split_images(root: Path, entry) -> list[Path]:
    """Images of one split: a folder, a .txt list of image paths, or a list of either."""
    if entry is None:
        return []
    if isinstance(entry, (list, tuple)):
        return [p for e in entry for p in _split_images(root, e)]
    p = Path(entry) if Path(entry).is_absolute() else root / entry
    if p.suffix == ".txt":
        lines = p.read_text(encoding="utf-8").split()
        return [Path(q) if Path(q).is_absolute() else root / q for q in lines]
    return sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXTS) if p.is_dir() else []


def _label_path(img: Path) -> Path:
    """ultralytics' convention: the last /images/ in the path becomes /labels/, suffix .txt."""
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


# =========================================================================== check
def check_dataset(data_yaml: str | Path, show: int = 5) -> dict:
    """Read every label file the way ultralytics will and report what would go wrong.

    Errors (return value `ok` False): class ids outside `names`, malformed rows, coordinates
    outside [0, 1], an empty train/val split. Warnings only: images without a label file (trained
    as pure background), empty label files, zero-area boxes, duplicate rows (ultralytics drops them)."""
    spec = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    names = spec["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    nc = len(names)
    root = Path(str(spec.get("path") or ""))
    if not (root.is_absolute() and root.is_dir()):     # same fallback as prepare_data_yaml
        root = Path(data_yaml).resolve().parent
    print(f"root: {root}\nclasses ({nc}): {names}\n")

    report, ok = {"nc": nc, "names": names, "splits": {}}, True
    for split in ("train", "val", "test"):
        imgs = _split_images(root, spec.get(split))
        s = Counter()
        inst, problems = Counter(), []
        for img in imgs:
            try:
                lbl = _label_path(img)
            except ValueError:
                s["no_images_dir"] += 1
                continue
            if not lbl.exists():
                s["no_label_file"] += 1
                continue
            rows = [r.split() for r in lbl.read_text(encoding="utf-8").splitlines() if r.strip()]
            if not rows:
                s["empty"] += 1
            if len(rows) != len({tuple(r) for r in rows}):
                s["duplicate_rows"] += 1
            for r in rows:
                if len(r) != 5:
                    s["malformed"] += 1
                    problems.append(f"{lbl.name}: {len(r)} columns (detection needs 5)")
                    continue
                try:
                    c, x, y, w, h = int(r[0]), *map(float, r[1:])
                except ValueError:
                    s["malformed"] += 1
                    problems.append(f"{lbl.name}: not numeric: {' '.join(r)}")
                    continue
                if not 0 <= c < nc:
                    s["bad_class"] += 1
                    problems.append(f"{lbl.name}: class {c} not in 0..{nc - 1}")
                    continue
                if not all(0 <= v <= 1 for v in (x, y, w, h)):
                    s["out_of_range"] += 1
                    problems.append(f"{lbl.name}: coords outside [0,1]: {' '.join(r)}")
                if w <= 0 or h <= 0:
                    s["zero_area"] += 1
                inst[names[c]] += 1
        errors = s["malformed"] + s["bad_class"] + s["out_of_range"] + s["no_images_dir"]
        if errors or (split in ("train", "val") and not imgs):
            ok = False
        report["splits"][split] = {"images": len(imgs), **s, "instances": dict(inst)}

        print(f"[{split}] {len(imgs):,} images, {sum(inst.values()):,} boxes"
              + ("" if spec.get(split) else "  (not set in data.yaml)"))
        for k in ("no_label_file", "empty", "duplicate_rows", "zero_area",
                  "malformed", "bad_class", "out_of_range", "no_images_dir"):
            if s[k]:
                print(f"    {k:15s} {s[k]:,}")
        for cid in sorted(names):
            print(f"    {names[cid]:15s} {inst[names[cid]]:>9,}")
        for p in problems[:show]:
            print("    !", p)
        if len(problems) > show:
            print(f"    ! ... {len(problems) - show:,} more")
    print("\nOK -- ready to train" if ok else "\nNOT READY -- fix the errors above first")
    report["ok"] = ok
    return report


# =========================================================================== train
def _keep_resumable(trainer) -> None:
    """on_model_save: copy last.pt while it still carries the optimizer state."""
    if trainer.last.exists():
        shutil.copy2(trainer.last, trainer.last.with_name("resume.pt"))


def _stop_before(deadline: float):
    """on_fit_epoch_end: stop at this epoch boundary unless another epoch plus ultralytics' final
    validation of best.pt still fits before `deadline`. `epoch_time` already includes this
    epoch's validation pass."""
    def cb(trainer):
        if trainer.stop:                 # last epoch of the plan, or final_eval's own call
            return
        if time.time() + 1.5 * trainer.epoch_time > deadline:
            trainer.stop = True
            print(f"\n[budget] stopping after epoch {trainer.epoch + 1}/{trainer.epochs}: "
                  f"weights/resume.pt continues the run", flush=True)
    return cb


def epochs_done(run_dir: str | Path = RUN_DIR) -> tuple[int, int] | None:
    """(finished epochs, planned epochs) of the run in `run_dir`, or None if it has not started."""
    import torch

    pt = Path(run_dir) / "weights" / "resume.pt"
    if not pt.exists():
        return None
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    return ck["epoch"] + 1, int(ck["train_args"]["epochs"])


def train(data_yaml: str | Path, run_dir: str | Path = RUN_DIR, budget_hours: float | None = None,
          weights: str = WEIGHTS, **overrides) -> Path:
    """Fine-tune `weights` (COCO yolo26n.pt) on `data_yaml`, or resume the run already in `run_dir`.

    `overrides` go on top of HYP for a fresh run. On resume the checkpoint's own settings win, except
    batch / workers / device, which ultralytics lets a resumed run change, and `epochs` larger than
    the checkpoint's plan, which extends the plan."""
    import torch
    from ultralytics import YOLO

    run_dir = Path(run_dir).resolve()
    resume_pt = run_dir / "weights" / "resume.pt"
    if resume_pt.exists():
        ck = torch.load(resume_pt, map_location="cpu", weights_only=False)
        if ck.get("optimizer") is None or ck.get("epoch", -1) < 0:
            raise SystemExit(f"{resume_pt} has no optimizer state -- cannot resume from it")
        done, plan = ck["epoch"] + 1, int(ck["train_args"]["epochs"])
        want = overrides.get("epochs")
        if want and want > plan:
            # Extend the plan: ultralytics takes the resumed run's length from train_args, and on
            # resume rebuilds the lr schedule for it and reopens mosaic until the last close_mosaic
            # epochs. The epochs already done keep the schedule they were trained under.
            ck["train_args"]["epochs"] = want
            ck["train_args"]["patience"] = max(int(ck["train_args"].get("patience") or 0), want)
            torch.save(ck, resume_pt)
            print(f"{run_dir.name}: plan extended {plan} -> {want} epochs")
            plan = want
        if done >= plan:
            print(f"{run_dir.name}: {done}/{plan} epochs -- plan finished, nothing to train")
            return run_dir
        print(f"{run_dir.name}: resuming at epoch {done + 1}/{plan}")
        last = resume_pt.with_name("last.pt")
        shutil.copy2(resume_pt, last)
        model = YOLO(str(last))
        kwargs = {k: v for k, v in overrides.items()
                  if k in ("batch", "workers", "device")}
        kwargs.update(resume=True)
    else:
        print(f"{run_dir.name}: new run from {weights}")
        model = YOLO(weights)
        kwargs = {**HYP, **overrides}
    model.add_callback("on_model_save", _keep_resumable)
    if budget_hours:
        model.add_callback("on_fit_epoch_end", _stop_before(time.time() + budget_hours * 3600))
    # save_dir (not project/name) so a resumed run keeps writing into this same folder
    model.train(data=str(data_yaml), save_dir=str(run_dir), **kwargs)
    return run_dir


def test(data_yaml: str | Path, run_dir: str | Path = RUN_DIR, split: str = "test",
         **overrides) -> dict:
    """Score <run>/weights/best.pt on `split`. Only meant for a finished plan: scoring the test split
    during training would make it a second validation set."""
    from ultralytics import YOLO

    run_dir = Path(run_dir).resolve()
    metrics = YOLO(str(run_dir / "weights" / "best.pt")).val(
        data=str(data_yaml), split=split, project=str(run_dir), name=split, exist_ok=True,
        **overrides)
    return {k: float(v) for k, v in metrics.results_dict.items()}


# =========================================================================== CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "train", "test"])
    ap.add_argument("--data", required=True, help="the dataset's data.yaml")
    ap.add_argument("--run-dir", default=str(RUN_DIR))
    ap.add_argument("--budget-hours", type=float, help="stop at an epoch boundary before this")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--device", help="0, cpu, ... (one GPU: callbacks do not reach DDP workers)")
    ap.add_argument("--fraction", type=float, help="train on this share of the train split")
    a = ap.parse_args()

    if a.cmd == "check":
        raise SystemExit(0 if check_dataset(a.data)["ok"] else 1)
    data = prepare_data_yaml(a.data, a.run_dir)
    overrides = {k: v for k, v in dict(epochs=a.epochs, batch=a.batch, workers=a.workers,
                                       device=a.device, fraction=a.fraction).items() if v is not None}
    if a.cmd == "train":
        train(data, a.run_dir, budget_hours=a.budget_hours, **overrides)
    else:
        print(test(data, a.run_dir, **{k: v for k, v in overrides.items() if k in ("batch", "device")}))


if __name__ == "__main__":
    main()
