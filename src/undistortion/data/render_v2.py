"""
v2 renderers - every output pixel is a ray, so the whole image circle gets real content.

  fisheye_from_equirect   360 deg panorama  -> fisheye with any KB lens and any camera orientation
  fisheye_from_fisheye    real fisheye frame with a known KB label -> a different KB lens
                          (only rays inside the source lens's view get content)

Camera frame: x right, y down, z forward. World frame for panoramas: same axes at yaw = pitch =
roll = 0, with the panorama's centre column straight ahead.

Both return (image uint8 640x640x3, valid mask bool). Pixels outside the image circle are black,
like the target street video.
"""

import cv2
import numpy as np

from sampler import KBParams
from lens_v2 import theta_from_radius, radius_px


# Source sampling. Bicubic keeps edges crisper than bilinear where a source is stretched (flat photos);
# synth_v3 also renders at 2x and shrinks, which removes the remaining softness and aliasing.
REMAP_INTERP = cv2.INTER_CUBIC


# ── geometry ─────────────────────────────────────────────────────────────────

def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Camera-to-world rotation, angles in radians. Pitch > 0 looks up (y is down), roll > 0 is
    clockwise."""
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def fisheye_rays(p: KBParams, theta_max: float, r_rim: float, out_size: int):
    """Unit rays (H, W, 3) in camera frame for every output pixel, plus the in-circle mask."""
    xs = np.arange(out_size, dtype=np.float64) + 0.5
    xv, yv = np.meshgrid(xs, xs)
    dx, dy = xv - p.cx, yv - p.cy
    r_px = np.hypot(dx, dy)
    phi = np.arctan2(dy / p.fy, dx / p.fx)
    r_norm = np.hypot(dx / p.fx, dy / p.fy)
    theta = theta_from_radius(p, r_norm, theta_max)
    inside = (r_px <= r_rim) & np.isfinite(theta)
    theta = np.where(inside, theta, 0.0)
    s = np.sin(theta)
    rays = np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(theta)], -1)
    return rays, inside


def _finish(img: np.ndarray, valid: np.ndarray, r_rim: float, cx: float, cy: float,
            vignette: float) -> np.ndarray:
    """Black outside the circle, optional radial falloff, 1-px soft rim."""
    h, w = valid.shape
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) / r_rim
    gain = np.clip(1.0 - vignette * rr**4, 0.0, 1.0)
    gain *= np.clip(r_rim - rr * r_rim + 0.5, 0.0, 1.0)      # anti-aliased rim
    out = img.astype(np.float32) * gain[..., None]
    out[~valid] = 0
    return np.clip(out, 0, 255).astype(np.uint8)


# ── panorama source ──────────────────────────────────────────────────────────

def fisheye_from_equirect(pano: np.ndarray, p: KBParams, theta_max: float, r_rim: float,
                          R_cam: np.ndarray, out_size: int = 640, vignette: float = 0.0):
    rays, inside = fisheye_rays(p, theta_max, r_rim, out_size)
    d = rays @ R_cam.T
    lon = np.arctan2(d[..., 0], d[..., 2])                  # 0 = panorama centre column
    lat = np.arcsin(np.clip(d[..., 1], -1, 1))              # +pi/2 = straight down
    ph, pw = pano.shape[:2]
    map_x = ((lon / (2 * np.pi) + 0.5) * pw - 0.5).astype(np.float32)
    map_y = ((lat / np.pi + 0.5) * ph - 0.5).astype(np.float32)
    img = cv2.remap(pano, map_x, map_y, REMAP_INTERP, borderMode=cv2.BORDER_WRAP)
    return _finish(img, inside, r_rim, p.cx, p.cy, vignette), inside


def fisheye_from_pano_square(pano: np.ndarray, half_fov: float, p: KBParams, theta_max: float,
                             r_rim: float, R_roll: np.ndarray, R_view: np.ndarray, out_size: int = 640,
                             vignette: float = 0.0):
    """Square pinhole view of a panorama (half_fov from centre to side, looking along R_view), then
    distorted, in one step: content is limited to the square exactly as fisheye_from_flat would see it,
    but sampled straight from the panorama, so a 176 deg square needs no 6000 px intermediate."""
    rays, inside = fisheye_rays(p, theta_max, r_rim, out_size)
    d = rays @ R_roll.T                                       # camera -> square view
    t = np.tan(half_fov)
    in_sq = (d[..., 2] > 1e-6) & (np.abs(d[..., 0]) <= t * d[..., 2]) & (np.abs(d[..., 1]) <= t * d[..., 2])
    w = d @ R_view.T                                          # square view -> panorama
    lon = np.arctan2(w[..., 0], w[..., 2])
    lat = np.arcsin(np.clip(w[..., 1], -1, 1))
    ph, pw = pano.shape[:2]
    map_x = ((lon / (2 * np.pi) + 0.5) * pw - 0.5).astype(np.float32)
    map_y = ((lat / np.pi + 0.5) * ph - 0.5).astype(np.float32)
    img = cv2.remap(pano, map_x, map_y, REMAP_INTERP, borderMode=cv2.BORDER_WRAP)
    ok = inside & in_sq
    return _finish(img, ok, r_rim, p.cx, p.cy, vignette), ok


# ── flat (pinhole) source ────────────────────────────────────────────────────

def center_square(img: np.ndarray) -> np.ndarray:
    """Side = the shorter edge, centred: trims the long edge equally on both ends."""
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def fisheye_from_flat(src: np.ndarray, half_fov: float, p: KBParams, theta_max: float,
                      r_rim: float, R_cam: np.ndarray, out_size: int = 640, vignette: float = 0.0):
    """src is treated as a pinhole image whose half-width spans half_fov (rad)."""
    rays, inside = fisheye_rays(p, theta_max, r_rim, out_size)
    d = rays @ R_cam.T
    h, w = src.shape[:2]
    f_src = (w / 2.0) / np.tan(half_fov)
    z = np.where(d[..., 2] > 1e-3, d[..., 2], 1e-3)
    map_x = (f_src * d[..., 0] / z + w / 2.0 - 0.5).astype(np.float32)
    map_y = (f_src * d[..., 1] / z + h / 2.0 - 0.5).astype(np.float32)
    ok = inside & (d[..., 2] > 1e-3) & (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
    img = cv2.remap(src, map_x, map_y, REMAP_INTERP, borderMode=cv2.BORDER_CONSTANT)
    return _finish(img, ok, r_rim, p.cx, p.cy, vignette), ok


# ── real fisheye source ──────────────────────────────────────────────────────

def fisheye_from_fisheye(src: np.ndarray, p_src: KBParams, src_theta_max: float,
                         p: KBParams, theta_max: float, r_rim: float, R_rel: np.ndarray,
                         out_size: int = 640, vignette: float = 0.0):
    """R_rel rotates output-camera rays into the source camera frame."""
    rays, inside = fisheye_rays(p, theta_max, r_rim, out_size)
    d = rays @ R_rel.T
    th = np.arccos(np.clip(d[..., 2], -1, 1))
    ph = np.arctan2(d[..., 1], d[..., 0])
    r = radius_px(p_src, th)
    map_x = (p_src.cx + p_src.fx * r * np.cos(ph) - 0.5).astype(np.float32)
    map_y = (p_src.cy + p_src.fy * r * np.sin(ph) - 0.5).astype(np.float32)
    h, w = src.shape[:2]
    ok = inside & (th <= src_theta_max) & (map_x >= 0) & (map_x <= w - 1) \
        & (map_y >= 0) & (map_y <= h - 1)
    img = cv2.remap(src, map_x, map_y, REMAP_INTERP, borderMode=cv2.BORDER_CONSTANT)
    return _finish(img, ok, r_rim, p.cx, p.cy, vignette), ok
