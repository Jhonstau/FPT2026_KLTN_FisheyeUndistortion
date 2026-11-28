"""
PSNR / SSIM of an undistorted image against the image undistorted with the true lens.

The same fisheye image is undistorted twice into the same pinhole output camera (640 x 640, 90 degree field of
view): once with the predicted [k1..k4, fx, fy, cx, cy] and once with the true label. The true result is the
reference, so a perfect prediction scores PSNR = inf and SSIM = 1.

Only pixels that are real image content in BOTH results are scored (black rim, rays that missed the source
photo and anything pushed outside the frame are masked out). SSIM: Gaussian window, sigma 1.5, on the luma
channel, averaged over the valid mask shrunk by the window radius; PSNR is over RGB.
"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from undistortion.undistort import params_to_KD

SIZE, FOV = 640, 90.0
BLACK_LEVEL = 4        # fisheye pixels at or below this luma are rim / no content (JPEG noise ~1-3)
EDGE_ERODE = 5         # pixels shaved off the content edge, where JPEG ringing and bilinear bleed live
SSIM_RADIUS = 5        # half-width of the 11 x 11 Gaussian SSIM window
MIN_VALID = 0.01       # below this fraction of scored pixels the prediction is counted as failed


def output_K(size=SIZE, fov_deg=FOV):
    f = (size / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return np.array([[f, 0.0, size / 2.0], [0.0, f, size / 2.0], [0.0, 0.0, 1.0]])


def undistort_maps(params, Knew, size=SIZE):
    K, D = params_to_KD(params)
    return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, (size, size), cv2.CV_32FC1)


def warp(img, maps, nearest=False):
    return cv2.remap(img, maps[0], maps[1], interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def content_mask(fisheye):
    gray = cv2.cvtColor(fisheye, cv2.COLOR_BGR2GRAY)
    m = (gray > BLACK_LEVEL).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # drop JPEG speckle
    return cv2.erode(m, np.ones((2 * EDGE_ERODE + 1,) * 2, np.uint8))


def score(pred_img, ref_img, valid):
    """PSNR over RGB and SSIM over luma, both restricted to `valid` (uint8 0/1)."""
    if int(valid.sum()) == 0:
        return np.nan, np.nan
    d = pred_img.astype(np.float64) - ref_img.astype(np.float64)
    mse = float((d[valid.astype(bool)] ** 2).mean())
    psnr = 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-10))
    g_p = cv2.cvtColor(pred_img, cv2.COLOR_BGR2GRAY)
    g_r = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    _, smap = structural_similarity(g_p, g_r, data_range=255, full=True, gaussian_weights=True,
                                    sigma=1.5, use_sample_covariance=False)
    inner = cv2.erode(valid, np.ones((2 * SSIM_RADIUS + 1,) * 2, np.uint8)).astype(bool)
    return psnr, (float(smap[inner].mean()) if inner.any() else np.nan)


def psnr_ssim(img, true_p, pred_p):
    """One fisheye image (BGR), true and predicted parameters -> (PSNR dB, SSIM)."""
    Knew = output_K()
    cm = content_mask(img)
    rm = undistort_maps(true_p, Knew)
    ref, ref_valid = warp(img, rm), warp(cm, rm, nearest=True)
    try:
        m = undistort_maps(pred_p, Knew)
    except cv2.error:
        return np.nan, np.nan
    valid = ref_valid & warp(cm, m, nearest=True)
    return score(warp(img, m), ref, valid) if valid.mean() >= MIN_VALID else (np.nan, np.nan)
