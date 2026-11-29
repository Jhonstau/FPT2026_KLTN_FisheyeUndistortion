# Checkpoints: fisheye lens estimation and driver warning pipeline

Checkpoints and result files of the FPT University capstone project "Learning Fisheye Lens Parameters for Image
Undistortion in a Driver Warning Pipeline". The `<name>.pt` files are not in git: they are attached to the GitHub
release https://github.com/Jhonstau/FPT2026_KLTN_FisheyeUndistortion/releases/tag/models-v1

Each folder holds one model; every file is named after its model.

| Folder | Model | Role | Parameters | Test result |
|---|---|---|---|---|
| `MobileViTv2/` | MobileViTv2-0.75, 5 outputs (k1 to k4, f), grid loss | lens estimation, proposed | 2.48 M | grid error 5.13 pixels, PSNR 22.44 dB, SSIM 0.746 |
| `InceptionV3/` | Inception-V3, 8 outputs, Smooth L1 | lens estimation, baseline | 21.80 M | grid error 6.14 pixels, PSNR 21.94 dB, SSIM 0.736 |
| `TinyCNN/` | depthwise-separable CNN, 8 outputs, Smooth L1 | lens estimation, baseline | 0.29 M | grid error 9.05 pixels, PSNR 20.71 dB, SSIM 0.717 |
| `MobileViTv2_NoAttention/` | MobileViTv2-0.75 with the self-attention of its 9 transformer blocks removed, 5 outputs, grid loss | lens estimation, ablation | 1.84 M | grid error 5.40 pixels, PSNR 22.22 dB, SSIM 0.741 |
| `BezierLaneNet/` | BezierLaneNet, ResNet-18 backbone | lane detection | 4.25 M | F1 0.845 (TuSimple, CULane, CurveLanes) |
| `YOLO26n/` | YOLO26n | vehicle and road-user detection | 2.38 M | mAP50 0.630, mAP50-95 0.391 |

Lens estimation results are on the test split of the synthetic fisheye dataset (4,480 images, 640 x 640).

## Files in each folder

| File | Contents |
|---|---|
| `<name>.pt` | PyTorch checkpoint (weights and training configuration) |
| `metrics_<name>.json` | test metrics written at the end of training |
| `history_<name>.csv` | loss and metric per epoch |
| `train_<name>.log` | Kaggle training log |
| `predictions_<name>.csv` | per-image test predictions (lens models) |
| `image_metrics_<name>.csv` | per-image grid error, PSNR and SSIM (lens models) |
| `training_curves_<name>.png`, other `*.png` | figures of the run |

## Use

```bash
python scripts/download_models.py          # from the code repository: puts every <name>.pt in models/<name>/
```

```python
from undistortion.lens_estimator import LensEstimator      # with src/ on the Python path
lens = LensEstimator("MobileViTv2")
params = lens.predict_median(frames, scale_to=frame_side)    # k1..k4, fx, fy, cx, cy
```
