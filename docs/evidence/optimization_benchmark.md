# Inference optimisation benchmark

Machine: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel · NVIDIA GeForce RTX 4060 Laptop GPU · PyTorch 2.14.1+cu130 · 2026-11-11

| Model | Configuration | Device | Latency median (ms) | vs FP32 | Memory (MB) | Accuracy / agreement | Value |
|---|---|---|---|---|---|---|---|
| PolarCurveNet | PyTorch FP32 | CPU | 5.96 |  | 29.2 (RAM added) | grid error px (test) | 4.67 |
| PolarCurveNet | ONNX Runtime FP32 | CPU | 2.42 | -59 % | 24.6 (RAM added) | grid error px (test) | 4.67 |
| PolarCurveNet | ONNX Runtime INT8 (static QDQ) | CPU | 1.11 | -81 % | – | grid error px (test), 4280 images not used for calibration | 20.99 (FP32 on the same images: 4.66) |
| PolarCurveNet | PyTorch FP32 | GPU | 1.82 |  | 674.0 (VRAM peak, batch 64) | grid error px (test) | 4.66 |
| PolarCurveNet | PyTorch FP16 (autocast) | GPU | 2.31 | +27 % | 354.0 (VRAM peak, batch 64) | grid error px (test) | 5.25 |
| BezierLaneNet (ResNet-18) | PyTorch FP32 | GPU | 3.94 |  | 123.0 (VRAM peak, batch 4) | same lane count as FP32 (% frames) | 100.00; mean point distance to FP32 lanes 0.00 px |
| YOLO26n | PyTorch FP32 | GPU | 8.02 |  | 57.2 (VRAM peak, batch 4, includes pre/post-processing) | box F1 vs FP32 output (IoU 0.5) | 100.00 |
| BezierLaneNet (ResNet-18) | PyTorch FP16 (autocast) | GPU | 4.52 | +15 % | 80.0 (VRAM peak, batch 4) | same lane count as FP32 (% frames) | 100.00; mean point distance to FP32 lanes 0.06 px |
| YOLO26n | PyTorch FP16 | GPU | 8.17 | +2 % | 28.4 (VRAM peak, batch 4, includes pre/post-processing) | box F1 vs FP32 output (IoU 0.5) | 99.68 |
| BezierLaneNet (ResNet-18) | PyTorch FP32 | CPU | 71.96 |  | – | - | – |
| YOLO26n | PyTorch FP32 | CPU | 32.13 |  | – | box F1 vs GPU FP32 output (IoU 0.5) | 99.84 |
| YOLO26n | ONNX Runtime FP32 | CPU | 21.18 | -34 % | 67.1 (RAM added) | box F1 vs GPU FP32 output (IoU 0.5) | 92.52 |
| Full pipeline | PyTorch FP32 | GPU | 29.06 (34.4 fps) |  | 363.1 (VRAM peak (all models)) | - | – |
| Full pipeline | PyTorch FP16 | GPU | 32.08 (31.2 fps) | +10 % | 372.8 (VRAM peak (all models)) | - | – |

Latency: batch 1, network only unless noted; YOLO26n rows include ultralytics pre/post-processing. Detector accuracy rows compare with the FP32 output on street-video frames (no labels on this machine).
