# YOLO26n baseline (object detection)

This baseline takes ultralytics' **COCO-pretrained `yolo26n.pt`** and fine-tunes it on the team's
YOLO-format dataset. It uses plain ultralytics training (no custom backbone, loss or training
loop) with a recipe tuned for dashcam footage. It sits beside the YOLO11n baseline
(`../YOLO11n_baseline`).

**Status:** trained (2026-09-29) on Kaggle (account `dangnguyenminhduy`) on the cleaned dataset
`stayley/dataset-for-object-detection-new` (4 classes; 50,000 / 4,998 / 2,998 images). 60 epochs
took 13.7 h on one T4, over two sessions (epochs 1–45: 10.5 h, then 46–60: 3.3 h). Test split,
`best.pt`:

| Class | P | R | mAP50 | mAP50-95 | Δ mAP50-95 vs YOLO11n (60 ep) |
|---|---|---|---|---|---|
| **all** | 0.770 | 0.549 | 0.630 | 0.391 | +0.011 |
| pedestrian | 0.739 | 0.473 | 0.565 | 0.303 | +0.008 |
| bicycle | 0.669 | 0.357 | 0.421 | 0.245 | +0.021 |
| motorcycle | 0.835 | 0.637 | 0.722 | 0.468 | +0.011 |
| vehicle | 0.837 | 0.728 | 0.812 | 0.549 | +0.003 |

Val mAP50-95 was flat over the last 15 epochs (0.338 → 0.339), so a longer plan is unlikely to
help much. The comparison with YOLO11n is not architecture-only: the recipes differ too (below),
and YOLO11n's 60 epochs came from extending a 30-epoch plan.

The run is in `../kaggle_upload/fetched/objdet-yolo26n-baseline/runs/YOLO26n_baseline/`; the state
after session 1 is kept in `../kaggle_upload/fetched/objdet-yolo26n-baseline_45ep/`.

## Files

| File | What it does |
|---|---|
| `train_yolo26n.py` | `check` / `train` / `test`, as functions and as a CLI. The recipe is `HYP` at the top. |
| `../build_kaggle_yolo26n.py` | Builds and pushes the Kaggle notebook, fetches its output, and publishes the checkpoint for the next session. |

## Recipe (`HYP`)

| Group | Settings |
|---|---|
| Training | 60 epochs, `imgsz=640`, `batch=32`, `patience=35`, AMP, `seed=0`, deterministic |
| Optimizer | MuSGD, `lr0=0.0054`, `lrf=0.0495`, cosine lr, 3 warmup epochs, `momentum=0.937`, `weight_decay=0.0005` |
| Augmentation | `mosaic=0.9` (off for the last 15 epochs), `mixup=0.05`, `hsv_h/s/v=0.015/0.5/0.35`, `translate=0.1`, `scale=0.5`, `fliplr=0.5`; no rotation, shear, perspective, vertical flip or copy-paste |

Everything else is left at the ultralytics defaults. Early stopping is on (`patience=35`), but
its counter is not saved in the checkpoint, so it restarts at every resume.

## Running it

Same commands as the YOLO11n baseline, with `26n` in the names (`pip install ultralytics==8.4.160`):

```bash
python train_yolo26n.py check --data path/to/yolo/data.yaml        # label sanity check
python train_yolo26n.py train --data path/to/yolo/data.yaml --device 0
python train_yolo26n.py test  --data path/to/yolo/data.yaml

# Kaggle (run from ObjectDetection/; add --kaggle-dir <folder> for another account)
python build_kaggle_yolo26n.py --push --smoke
python build_kaggle_yolo26n.py --push
python build_kaggle_yolo26n.py --fetch && python build_kaggle_yolo26n.py --sync-ckpt
python build_kaggle_yolo26n.py --push --resume
```

Resuming across the 12-hour Kaggle limit works as in `../YOLO11n_baseline/README.md`: the run
stops at an epoch boundary, `resume.pt` keeps the optimizer state, and the next session continues
the same run.
