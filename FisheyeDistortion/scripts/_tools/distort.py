"""
KB fisheye distortion via inverse mapping + cv2.remap.

For each pixel (x, y) in the OUTPUT 640x640 fisheye image:
  1. Normalise by KB intrinsics -> get distorted radius r and azimuth phi
  2. Invert r(theta) = theta + k1*theta^3 + ... -> solve for theta (Newton)
  3. Reconstruct 3-D ray (X, Y, Z) from theta + phi
  4. Project ray onto source flat image (pinhole, f_src = min(H,W)/2)
  5. cv2.remap samples the source at that location

Returns a 640x640 JPEG-ready uint8 image with a circular mask applied.
"""

import numpy as np
import cv2

from sampler import KBParams


# ── Newton inversion ────────────────────────────────────────────────────────

def _invert_kb(r_dist: np.ndarray, k1, k2, k3, k4, max_iter: int = 15) -> np.ndarray:
    """Solve r = theta + k1*t^3 + k2*t^5 + k3*t^7 + k4*t^9 for theta."""
    theta = r_dist.astype(np.float32, copy=True)
    for _ in range(max_iter):
        t2 = theta * theta
        f_val = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - r_dist
        df   = 1 + t2 * (3*k1 + t2 * (5*k2 + t2 * (7*k3 + t2 * 9*k4)))
        df   = np.where(np.abs(df) < 1e-10, 1e-10, df)
        theta -= f_val / df
        theta  = np.clip(theta, 0.0, np.pi / 2.0 * 0.999)
    return theta


# ── Main distortion function ─────────────────────────────────────────────────

def apply_kb_distortion(
    src_img: np.ndarray,
    params: KBParams,
    out_size: int = 640,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Distort a flat (pinhole) image to a KB fisheye image.

    Returns
    -------
    distorted : np.ndarray  uint8 (out_size, out_size, 3)
    mask      : np.ndarray  bool  (out_size, out_size)  - valid circular region
    """
    src_h, src_w = src_img.shape[:2]
    k1, k2, k3, k4 = params.k1, params.k2, params.k3, params.k4
    fx, fy, cx, cy = params.fx, params.fy, params.cx, params.cy

    # Flat image assumed to be a forward-facing pinhole with 90 deg half-FOV
    f_src    = float(min(src_h, src_w)) * 0.5
    cx_src   = src_w / 2.0
    cy_src   = src_h / 2.0

    # ── build output pixel grid ───────────────────────────────────────────
    xs = np.arange(out_size, dtype=np.float32)
    ys = np.arange(out_size, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)       # (out_size, out_size)

    # normalise by KB intrinsics
    x_n   = (xv - cx) / fx
    y_n   = (yv - cy) / fy
    r_dist = np.sqrt(x_n**2 + y_n**2)
    phi    = np.arctan2(y_n, x_n)

    # invert KB model
    theta = _invert_kb(r_dist, k1, k2, k3, k4)

    # 3-D ray from theta + phi
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    X = sin_t * np.cos(phi)
    Y = sin_t * np.sin(phi)
    Z = cos_t

    # only forward-facing pixels are valid
    valid = Z > 0.01

    safe_Z = np.where(valid, Z, 1.0)

    # project onto flat image
    x_src = np.where(valid, f_src * X / safe_Z + cx_src, -1.0)
    y_src = np.where(valid, f_src * Y / safe_Z + cy_src, -1.0)

    map_x = x_src.astype(np.float32)
    map_y = y_src.astype(np.float32)

    distorted = cv2.remap(
        src_img, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # ── circular mask ─────────────────────────────────────────────────────
    r_valid = min(cx, cy, out_size - cx, out_size - cy) * 0.97
    yy, xx  = np.ogrid[:out_size, :out_size]
    mask    = ((xx - cx)**2 + (yy - cy)**2) <= r_valid**2

    distorted[~mask] = 0

    return distorted, mask
