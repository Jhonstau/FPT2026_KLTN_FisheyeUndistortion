"""
Kannala-Brandt straightening (Stage-1 downstream) + real-time FPS benchmark.

The 8 predicted params map directly onto OpenCV's fisheye (Kannala-Brandt) model:
    K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]      D = [k1, k2, k3, k4]
which is the same convention used to GENERATE the data in scripts/distort.py
(r(theta) = theta + k1*t^3 + k2*t^5 + k3*t^7 + k4*t^9).

Undistortion uses cv2.fisheye: precompute remap tables once (camera is fixed per video),
then only cv2.remap runs per frame -> cheap enough for real-time.
"""

import numpy as np
import cv2


def params_to_KD(params) -> tuple[np.ndarray, np.ndarray]:
    """params: sequence [k1,k2,k3,k4,fx,fy,cx,cy] -> (K 3x3, D 4x1) float64."""
    k1, k2, k3, k4, fx, fy, cx, cy = [float(v) for v in params]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([[k1], [k2], [k3], [k4]], dtype=np.float64)
    return K, D


def build_undistort_maps(params, size: int = 640, fov_deg: float = 150.0,
                         f_new: float | None = None):
    """
    Precompute the (map1, map2) remap tables for a fixed parameter set.

    Output pinhole `Knew` has an isotropic focal placed at the image centre, chosen so the output
    spans a **fixed field of view** `fov_deg` (full angle): `f_new = (size/2) / tan(fov_deg/2)`.
    We do NOT use cv2.fisheye.estimateNewCameraMatrixForUndistortRectify (auto-picks the output
    camera per image → unstable / degenerate for large/anisotropic fx/fy).

    A *fixed FOV* (rather than a camera-relative focal) means every output frame covers the SAME
    angular range, so a pixel position always maps to the same viewing angle — consistent input for
    a downstream model, and it keeps the left/right periphery instead of cropping it.

    `fov_deg` is the coverage dial (full FOV):
      - larger  → captures MORE periphery/sides (with black corners; content gets smaller)
      - smaller → tighter, less periphery
      - ~180°   → degenerate (a flat image cannot hold ~180°: tan → ∞), so keep ≲ 160°.
    Default 150° (±75°) conveys nearly all usable content. Pass `f_new` to set the focal directly.
    Returns (map1, map2, Knew).
    """
    K, D = params_to_KD(params)
    if f_new is None:
        f_new = (size / 2.0) / np.tan(np.radians(fov_deg / 2.0))
    dim = (size, size)
    Knew = np.array([[f_new, 0, size / 2.0],
                     [0, f_new, size / 2.0],
                     [0, 0, 1.0]], dtype=np.float64)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), Knew, dim, cv2.CV_16SC2
    )
    return map1, map2, Knew


def undistort_frame(frame: np.ndarray, map1, map2) -> np.ndarray:
    """Per-frame straightening: just a remap (fast)."""
    return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def straighten(frame: np.ndarray, params, size: int = 640, fov_deg: float = 150.0,
               f_new: float | None = None) -> np.ndarray:
    """Convenience one-shot: build maps + remap (use build_undistort_maps for video)."""
    map1, map2, _ = build_undistort_maps(params, size=size, fov_deg=fov_deg, f_new=f_new)
    return undistort_frame(frame, map1, map2)


def benchmark_pipeline(model, device, img_size: int = 224, frame_size: int = 640,
                       warmup: int = 10, iters: int = 100) -> dict:
    """
    Measure model inference FPS (fp16, batch 1) and per-frame remap FPS, plus the
    'video' end-to-end FPS where params/maps are precomputed once and reused.
    """
    import time
    import torch

    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    dummy_params = [0.0, 0.0, 0.0, 0.005, 250.0, 250.0, frame_size / 2, frame_size / 2]
    frame = np.random.randint(0, 255, (frame_size, frame_size, 3), dtype=np.uint8)
    map1, map2, _ = build_undistort_maps(dummy_params, size=frame_size)

    def _sync():
        if device == "cuda":
            torch.cuda.synchronize()

    # model latency
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                model(x)
        _sync()
        t0 = time.time()
        for _ in range(iters):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                model(x)
        _sync()
        model_ms = (time.time() - t0) / iters * 1000

    # remap latency
    for _ in range(warmup):
        undistort_frame(frame, map1, map2)
    t0 = time.time()
    for _ in range(iters):
        undistort_frame(frame, map1, map2)
    remap_ms = (time.time() - t0) / iters * 1000

    return {
        "model_ms": model_ms, "model_fps": 1000 / model_ms,
        "remap_ms": remap_ms, "remap_fps": 1000 / remap_ms,
        # video path: predict once, then only remap per frame
        "video_per_frame_fps": 1000 / remap_ms,
        # naive path: predict every frame + remap
        "per_frame_predict_fps": 1000 / (model_ms + remap_ms),
    }
