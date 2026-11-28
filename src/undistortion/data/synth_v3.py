"""
v3 synthetic sample - one place that turns (source image, rng, config) into (fisheye, label).

Source chooser:
    SOURCE = "flat"  every sample from a flat road image (centre square crop)
    SOURCE = "pano"  every sample from a square pinhole view cut out of a 360 deg panorama
    SOURCE = "mix"   flat with probability MIX_FLAT, panorama square otherwise
    Every sample is distorted from a square (no panorama-to-fisheye renders, user 2026-10-31).

Flat sets: BDD100K, Indian Driving Dataset, Mapillary Vistas. KITTI is out (375 px tall: the square
crop is too small and comes out blurry).

Used by sample_strip_v3.py now and by the full generator later, so both draw the same way.
"""

from dataclasses import dataclass

from pathlib import Path

import cv2
import numpy as np

from lens_v2 import sample_lens_v3, PANO_SQUARE_HFOV_DEG
from sampler import KBParams
from render_v2 import rotation, center_square, fisheye_from_flat, fisheye_from_pano_square

OUT_SIZE = 640
PANO_W = 4096                    # full panorama resolution: the 2x render samples it without softening


@dataclass
class SynthConfig:
    source: str = "mix"          # "flat" | "pano" | "mix"
    mix_flat: float = 0.3        # share of flat samples when source == "mix" (70% panorama from 2026-10-31:
                                 # flat photos only reach rim 75 deg, too little bending)
    flat_crop: str = "center"    # "center" square crop, or "none" to keep the full rectangle
    roll_deg: tuple = (-25.0, 25.0)
    flat_pitch_deg: tuple = (-5.0, 5.0)
    pano_pitch_deg: tuple = (-5.0, 20.0)
    vignette: tuple = (0.0, 0.5)
    look: bool = True            # camera-look augmentation (look_augment); False = clean render
    flip_p: float = 0.5          # mirror the source left-right (lens label unchanged)
    supersample: int = 2         # render at 2x (1280 px) and shrink to 640: crisp edges, no aliasing


# Camera look of the target (EZVIZ E4p street video): overcast, sky often blown out, soft focus,
# washed-out colour, light haze, video compression. Each step is drawn per sample and recorded in
# the label row, so the look can be traced or filtered later. Geometry is never touched: every step
# is per-pixel or a small isotropic blur, so the lens label stays exact.
LOOK = dict(
    exposure=(0.75, 1.45),       # gain; above 1 clips bright sky like the target
    gamma=(0.8, 1.25),
    haze_p=0.5, haze=(0.0, 0.25), haze_level=(190, 235),   # blend towards a bright grey
    saturation=(0.3, 0.9),        # street frames: saturation median 21 vs 44-47 before (EDA)
    hue_p=0.5, hue_deg=(-10.0, 10.0),                     # small colour cast, scene stays plausible
    white_balance=0.06,          # per-channel gain +-6%
    sharpen_p=0.5, sharpen_amount=(0.3, 1.0),           # unsharp mask, like a camera's processing
    blur_p=0.0, blur_sigma=(0.3, 0.8),   # off: street frames are sharp (user: samples must not be soft)
    motion_p=0.0, motion_len=(3, 7),
    noise_p=0.7, noise_sigma=(1.0, 6.0),
    jpeg_p=0.8, jpeg_quality=(60, 95),
)


def look_augment(img: np.ndarray, rng: np.random.Generator, r_rim: float, cx: float, cy: float):
    """Photometric camera look on a rendered fisheye; black outside the circle is restored after."""
    L = LOOK
    out = img.astype(np.float32) / 255.0
    info = {}
    info["exposure"] = e = rng.uniform(*L["exposure"])
    info["gamma"] = g = rng.uniform(*L["gamma"])
    out = np.clip(out * e, 0, 1) ** g
    info["haze"] = h = rng.uniform(*L["haze"]) if rng.random() < L["haze_p"] else 0.0
    if h:
        out = out * (1 - h) + h * rng.uniform(*L["haze_level"]) / 255.0
    info["saturation"] = s = rng.uniform(*L["saturation"])
    grey = out.mean(axis=2, keepdims=True)
    out = grey + (out - grey) * s
    info["hue_deg"] = hd = rng.uniform(*L["hue_deg"]) if rng.random() < L["hue_p"] else 0.0
    if hd:
        hsv = cv2.cvtColor((np.clip(out, 0, 1) * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + int(round(hd / 2))) % 180).astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    wb = 1 + rng.uniform(-L["white_balance"], L["white_balance"], 3)
    out = np.clip(out * wb, 0, 1)
    out = (out * 255).astype(np.uint8)
    info["sharpen"] = sh = rng.uniform(*L["sharpen_amount"]) if rng.random() < L["sharpen_p"] else 0.0
    if sh:
        soft = cv2.GaussianBlur(out, (0, 0), 1.0)
        out = cv2.addWeighted(out, 1 + sh, soft, -sh, 0)
    info["blur_sigma"] = bs = rng.uniform(*L["blur_sigma"]) if rng.random() < L["blur_p"] else 0.0
    if bs:
        out = cv2.GaussianBlur(out, (0, 0), bs)
    info["motion_len"] = ml = int(rng.integers(L["motion_len"][0], L["motion_len"][1] + 1)) if rng.random() < L["motion_p"] else 0
    if ml:
        k = np.zeros((ml, ml), np.float32)
        k[ml // 2, :] = 1.0 / ml
        M = cv2.getRotationMatrix2D(((ml - 1) / 2, (ml - 1) / 2), rng.uniform(0, 180), 1.0)
        k = cv2.warpAffine(k, M, (ml, ml))
        out = cv2.filter2D(out, -1, k / max(k.sum(), 1e-6))
    info["noise_sigma"] = ns = rng.uniform(*L["noise_sigma"]) if rng.random() < L["noise_p"] else 0.0
    if ns:
        out = np.clip(out + rng.normal(0, ns, out.shape), 0, 255).astype(np.uint8)
    info["jpeg_quality"] = q = int(rng.integers(*L["jpeg_quality"])) if rng.random() < L["jpeg_p"] else 0
    if q:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    # blur / jpeg spill light past the rim: put the black back (same soft rim as the renderer)
    hh, ww = out.shape[:2]
    yy, xx = np.mgrid[:hh, :ww]
    rr = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
    mask = np.clip(r_rim - rr + 0.5, 0.0, 1.0)[..., None]
    out = (out.astype(np.float32) * mask).astype(np.uint8)
    return out, info


def pick_source(cfg: SynthConfig, rng: np.random.Generator) -> str:
    if cfg.source == "mix":
        return "flat" if rng.random() < cfg.mix_flat else "pano"
    return cfg.source


# Jour 360 street panoramas carry the capture rig (bike, rider's legs, car mount) or a flat band
# (watermark, black or white fill) straight down; the band starts 46-58 deg below the horizon depending
# on the image. Below the band start (minus a margin; 55 deg when no band) the ground is replaced by the
# ground at that angle, blurred along the row and faded to its mean colour: the usual 360 "nadir patch".
NADIR_PATCH_DEG = 55.0
NADIR_MARGIN_DEG = 6.0
NADIR_PATCH_PREFIX = ("jour_",)


def band_start_deg(pano: np.ndarray) -> float | None:
    """Degrees below the horizon where a flat band (saturated yellow / purple, near black, near white)
    first covers 60% of a row, searching the lower half; None if there is no band."""
    small = cv2.resize(pano, (720, 360), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    flat = (((h > 15) & (h < 35) & (sat > 150) & (val > 150)) | ((h > 120) & (h < 150) & (sat > 120) & (val < 120))
            | (small.max(axis=2) < 12) | (small.min(axis=2) > 235))
    rows = np.nonzero(flat[180:].mean(axis=1) > 0.6)[0]
    return float((rows[0] + 180) / 360 * 180 - 90) if len(rows) else None


def nadir_patch(pano: np.ndarray, below: float | None = None, smooth: float = 200.0) -> np.ndarray:
    """below: degrees under the horizon where the patch starts; None finds it (flat band or 55 deg).
    smooth: the start row is blurred along the panorama with sigma = width / smooth (wrapping around);
    Mapillary uses 16 so a rider or rig part crossing that row fades instead of leaving a streak."""
    if below is None:
        band = band_start_deg(pano)
        below = NADIR_PATCH_DEG if band is None else min(NADIR_PATCH_DEG, band - NADIR_MARGIN_DEG)
    h, w = pano.shape[:2]
    y0 = int(round((90.0 + below) / 180.0 * h))
    sig = w / smooth
    pad = min(w, int(3 * sig) + 1)
    band_rows = pano[y0 - 3:y0 + 1].astype(np.float32)
    band_rows = np.concatenate([band_rows[:, -pad:], band_rows, band_rows[:, :pad]], axis=1)
    row = cv2.GaussianBlur(band_rows, (0, 0), sigmaX=sig, sigmaY=1)[-1, pad:pad + w]
    mean = row.mean(axis=0, keepdims=True)
    t = np.linspace(0.0, 1.0, h - y0)[:, None, None]
    out = pano.copy()
    out[y0:] = np.clip(row[None] * (1 - t) + mean[None] * t, 0, 255).astype(np.uint8)
    return out


def load_pano(path) -> np.ndarray:
    path = Path(path)
    pano = cv2.resize(cv2.imread(str(path)), (PANO_W, PANO_W // 2), interpolation=cv2.INTER_AREA)
    return nadir_patch(pano) if path.name.startswith(NADIR_PATCH_PREFIX) else pano


def _render_params(L, cfg: SynthConfig):
    """The label lens scaled to the supersampled canvas (pixel coordinates scale exactly by ss)."""
    ss = max(1, int(cfg.supersample))
    p = L.params
    return ss, KBParams(k1=p.k1, k2=p.k2, k3=p.k3, k4=p.k4, fx=p.fx * ss, fy=p.fy * ss, cx=p.cx * ss, cy=p.cy * ss)


def make_sample(kind: str, src, cfg: SynthConfig, rng: np.random.Generator, lens=None):
    """Returns (image, LensSample, render-settings dict). Every sample is distorted from a square
    (user, 2026-10-31): a flat photo's centre square (135-150 deg across), or a square pinhole view of
    a panorama (150-176 deg across, so rims reach ~88 deg). lens: a LensSample from a LensBank
    (generator, even k spread); None draws one directly."""
    flip = rng.random() < cfg.flip_p
    roll = np.radians(rng.uniform(*cfg.roll_deg))
    vig = rng.uniform(*cfg.vignette)
    if kind == "flat":
        L = lens or sample_lens_v3(rng, "flat", OUT_SIZE)
        ss, P = _render_params(L, cfg)
        if cfg.flat_crop == "center":
            src = center_square(src)
        if flip:
            src = src[:, ::-1]
        yaw, pitch = 0.0, np.radians(rng.uniform(*cfg.flat_pitch_deg))
        img, _ = fisheye_from_flat(src, L.flat_half_fov, P, L.theta_max, L.r_rim * ss,
                                   rotation(0.0, pitch, roll), OUT_SIZE * ss, vig)
    else:
        pano = src[:, ::-1] if flip else src
        L = lens or sample_lens_v3(rng, "flat", OUT_SIZE, hfov_deg=PANO_SQUARE_HFOV_DEG)
        ss, P = _render_params(L, cfg)
        yaw, pitch = rng.uniform(-np.pi, np.pi), np.radians(rng.uniform(*cfg.pano_pitch_deg))
        img, _ = fisheye_from_pano_square(pano, L.flat_half_fov, P, L.theta_max, L.r_rim * ss,
                                          rotation(0.0, 0.0, roll), rotation(yaw, pitch, 0.0), OUT_SIZE * ss, vig)
    if ss > 1:
        img = cv2.resize(img, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
    info = dict(kind="flat" if kind == "flat" else "pano_square", theta_rim_deg=np.degrees(L.theta_max),
                r_rim=L.r_rim, flat_hfov_deg=2 * np.degrees(L.flat_half_fov),
                yaw_deg=np.degrees(yaw), pitch_deg=np.degrees(pitch), roll_deg=np.degrees(roll),
                flip=int(flip), vignette=vig)
    if cfg.look:
        img, look = look_augment(img, rng, L.r_rim, L.params.cx, L.params.cy)
        info.update(look)
    return img, L, info
