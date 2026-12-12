# Checkpoints: fisheye lens estimation and driver warning pipeline

Checkpoints and result files of the FPT University capstone project "Real-time Vision-Based Lane Detection, Object
Detection, and Collision Warning System using Fisheye Camera for Driver Assistance" (group GFA26AI05). All of them
are in git except the three SingleNet checkpoints (240 MB each, over GitHub's 100 MB file limit), which are on Google
Drive: https://drive.google.com/drive/folders/1OGvYD3lUD6IsKXm0P0TufgKms67xhIz8 (see the main README, section 1).

Each folder holds one model; every file is named after its model. Every lens model was trained with seeds 1, 2 and 3,
so its files come in threes (`<name>_seed1.pt`, `<name>_seed2.pt`, `<name>_seed3.pt`, ...).

| Folder | Model | Role | Parameters | Test result |
|---|---|---|---|---|
| `OurModel/` | Our Model: MobileViTv2-0.75 with attention pooling, 5 outputs (k1 to k4, f), our loss | lens estimation, ours | 3.99 M | PSNR 23.61 dB, SSIM 0.728 |
| `TinyCNN/` | TinyCNN (arXiv:2609.20290) with a regression head, 5 outputs, Smooth L1 | lens estimation, baseline | 0.21 M | PSNR 22.19 dB, SSIM 0.706 |
| `SingleNet/` | SingleNet (Inception-V3 backbone) with classification outputs, 5 outputs | lens estimation, baseline | 59.79 M | PSNR 23.03 dB, SSIM 0.721 |
| `OurModel_NoAttention/` | Ablation: No Attention (backbone self-attention removed, mean pooling instead of attention pooling) | lens estimation, ablation | 2.30 M | PSNR 23.46 dB, SSIM 0.726 |
| `OurModel_BaselineLoss/` | Ablation: Baseline Loss (Smooth L1 on the parameters only, the baseline models' loss, instead of our loss) | lens estimation, ablation | 3.99 M | PSNR 23.59 dB, SSIM 0.728 |
| `OurModel_NoAttention_BaselineLoss/` | Ablation: No Attention + Baseline Loss | lens estimation, ablation | 2.30 M | PSNR 23.30 dB, SSIM 0.724 |
| `BezierLaneNet/` | BezierLaneNet, ResNet-18 backbone | lane detection | 4.10 M | F1 0.845 (TuSimple, CULane, CurveLanes) |
| `YOLO26n_run2/` | YOLO26n (best checkpoint = highest Dev recall, epoch 9) | vehicle and road-user detection | 2.37 M | mAP50 0.458, mAP50-95 0.262 (611 test images) |

Lens estimation results are the mean over the test split of the synthetic fisheye dataset (4,480 images,
640 x 640), as the mean of seeds 1, 2 and 3 (per seed in `metrics_<name>_seed<seed>.json`). Every lens model keeps
the epoch with the best mean Dev PSNR. Parameters are those used at inference: BezierLaneNet without its training-only
segmentation head, YOLO26n with its layers fused.

## Files in each folder

| File | Contents |
|---|---|
| `<name>.pt` (detectors), `<name>_seed<seed>.pt` (lens models) | PyTorch checkpoint (weights and training configuration) |
| `metrics_<name>.json`, `test_metrics_<name>.json` | test metrics written at the end of training (lens models: one per seed, `_seed<seed>`, as all their files) |
| `history_<name>.csv` | loss and metric per epoch |
| `train_<name>.log` | Kaggle training log |
| `predictions_<name>.csv` | per-image test predictions (lens models) |
| `image_metrics_<name>.csv` | per-image PSNR and SSIM (lens models) |
| `test_metrics_per_class_<name>.csv`, `latency_<name>.csv` | per-class test results and latency (YOLO26n) |
| `training_curves_<name>.png`, other `*.png` | figures of the run |

## Use

```bash
python scripts/download_models.py          # from the code repository: puts every checkpoint in models/<name>/
```

```python
from undistortion.lens_estimator import LensEstimator      # with src/ on the Python path
lens = LensEstimator("OurModel", seed=1)                    # or "TinyCNN", "SingleNet", ...; seed 1, 2 or 3
params = lens.predict_median(frames, scale_to=frame_side)    # k1..k4, fx, fy, cx, cy
```
