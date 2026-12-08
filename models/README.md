# Checkpoints: fisheye lens estimation and driver warning pipeline

Checkpoints and result files of the FPT University capstone project "Learning Fisheye Lens Parameters for Image
Undistortion in a Driver Warning Pipeline". Every `<name>.pt` is attached to the GitHub release
https://github.com/Jhonstau/FPT2026_KLTN_FisheyeUndistortion/releases/tag/models-v2. All of them except
`SingleNet/SingleNet.pt` (240 MB, over GitHub's 100 MB file limit) are also in git.

Each folder holds one model; every file is named after its model.

| Folder | Model | Role | Parameters | Test result |
|---|---|---|---|---|
| `OurModel/` | Our Model: MobileViTv2-0.75 with attention pooling, 5 outputs (k1 to k4, f), our loss | lens estimation, ours | 4.00 M | grid error 5.31 pixels, PSNR 23.64 dB, SSIM 0.729 |
| `TinyCNN/` | TinyCNN (arXiv:2609.20290) with a regression head, 5 outputs, Smooth L1 | lens estimation, baseline | 0.22 M | grid error 7.86 pixels, PSNR 22.19 dB, SSIM 0.706 |
| `SingleNet/` | SingleNet (Inception-V3 backbone) with classification outputs, 5 outputs | lens estimation, baseline | 59.80 M | grid error 9.14 pixels, PSNR 23.09 dB, SSIM 0.722 |
| `OurModel_NoAttention/` | Ablation: No Attention (backbone self-attention removed, mean pooling instead of attention pooling) | lens estimation, ablation | 2.30 M | grid error 5.61 pixels, PSNR 23.46 dB, SSIM 0.725 |
| `OurModel_BaselineLoss/` | Ablation: Baseline Loss (grid pixels / 10 + 0.3 x Smooth L1 instead of our loss) | lens estimation, ablation | 4.00 M | grid error 5.00 pixels, PSNR 23.80 dB, SSIM 0.731 |
| `OurModel_NoAttention_BaselineLoss/` | Ablation: No Attention + Baseline Loss | lens estimation, ablation | 2.30 M | grid error 5.32 pixels, PSNR 23.62 dB, SSIM 0.729 |
| `BezierLaneNet/` | BezierLaneNet, ResNet-18 backbone | lane detection | 4.25 M | F1 0.845 (TuSimple, CULane, CurveLanes) |
| `YOLO26n_run2/` | YOLO26n run_2 (best checkpoint = highest Dev recall, epoch 9) | vehicle and road-user detection, dashboard default | 2.38 M | mAP50 0.458, mAP50-95 0.262 (611 test images) |
| `YOLO26n/` | YOLO26n run_1 | vehicle and road-user detection | 2.38 M | mAP50 0.630, mAP50-95 0.391 (2,998 test images) |

Lens estimation results are the mean over the test split of the synthetic fisheye dataset (4,480 images,
640 x 640). Our Model and TinyCNN were trained with 3 seeds (42, 1, 2); the checkpoints here are seed 42, as are
the three ablation runs. The two YOLO26n runs use different data splits, so their scores are not directly
comparable.

## Files in each folder

| File | Contents |
|---|---|
| `<name>.pt` | PyTorch checkpoint (weights and training configuration) |
| `metrics_<name>.json`, `test_metrics_<name>.json` | test metrics written at the end of training |
| `history_<name>.csv` | loss and metric per epoch |
| `train_<name>.log` | Kaggle training log |
| `predictions_<name>.csv` | per-image test predictions (lens models) |
| `image_metrics_<name>.csv` | per-image grid error, PSNR and SSIM (lens models) |
| `test_metrics_per_class_<name>.csv`, `latency_<name>.csv` | per-class test results and latency (YOLO26n run_2) |
| `training_curves_<name>.png`, other `*.png` | figures of the run |

## Use

```bash
python scripts/download_models.py          # from the code repository: puts every <name>.pt in models/<name>/
```

```python
from undistortion.lens_estimator import LensEstimator      # with src/ on the Python path
lens = LensEstimator("OurModel")                            # or "TinyCNN", "SingleNet", "OurModel_NoAttention", ...
params = lens.predict_median(frames, scale_to=frame_side)    # k1..k4, fx, fy, cx, cy
```
