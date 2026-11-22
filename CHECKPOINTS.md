# Model checkpoints

The checkpoints are in this folder at the paths the code expects, but they are not committed to git (`*.pt` is in `.gitignore`). For the hand-over (checklist 6.3) upload them to public storage (Hugging Face Hub or Google Drive) keeping the same relative paths, and put the link here:

**Download link:** _to be added_

| Model | Path | Size | SHA-256 (first 16 hex digits) |
|---|---|---|---|
| Our lens model (proposed), seed 42, used by the pipeline | `FisheyeDistortion/models/kout/fisheye-polar-w1-v3d/best.pt` | 1.3 MB | `7d567939d89c6963` |
| Our lens model, seed 1 | `FisheyeDistortion/models/kout/fisheye-polar-w1-v3d-seed1/best.pt` | 1.3 MB | `1b69a32105d5ddcb` |
| Our lens model, seed 2 | `FisheyeDistortion/models/kout/fisheye-polar-w1-v3d-seed2/best.pt` | 1.3 MB | `d23689aa809fb9ca` |
| TinyViT-21M (large reference lens model) | `FisheyeDistortion/models/kout/fisheye-tinyvit-21m-v3-d/best.pt` | 78.8 MB | `3cdef0c7ba80c1de` |
| TinyViT-5M (lens baseline) | `FisheyeDistortion/models/kout/fisheye-tinyvit-5m-v3-d/best.pt` | 19.5 MB | `f33779621f183fca` |
| TinyCNN-224 (lens baseline) | `FisheyeDistortion/models/kout/fisheye-tinycnn-224-v3-d/best.pt` | 1.1 MB | `3a15373e2360a3d4` |
| BezierLaneNet ResNet-18 (lanes) | `LaneDetection/LaneDetection_baseline/kaggle_upload/fetched/bezier-baseline-v2/runs/ResNet18_Bezier_baseline_v2/best.pt` | 48.8 MB | `65909ba8d3cd1a44` |
| YOLO26n (vehicles and road users) | `Pipeline/models/YOLO26n/best.pt` | 5.1 MB | `4d269f09139d16c5` |

After downloading, place each file at its path and check it with `python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()[:16])" <file>`.
