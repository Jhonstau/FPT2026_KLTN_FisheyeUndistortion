"""
PolarCurveNet: a compact CNN that reads a fisheye frame in polar coordinates and outputs the lens curve.

Same network as kaggle_upload/kernel_polar_v3A/kernel_polar.py (state dicts load into either).

Input: the frame unwrapped around the lens centre (rows = angle, cols = radius out to R_MAX pixels of the
640 frame), grey, normalised. Rotations are circular shifts along the angle axis, and pooling over angle
makes the output rotation invariant, as a radial lens is.

Output: 5 curve coefficients c with r(theta) = c0 theta + c1 theta^3 + ... + c4 theta^9 (pixels), from 12
predicted radii at fixed ray angles through a fixed least-squares layer. KB parameters: f = c0,
k_i = c_i / c0 (fx = fy, centre = the unwrap centre).
"""

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

R_MAX = 320.0
N_ANG, N_RAD = 512, 256
TH_OUT = torch.linspace(math.radians(7.5), math.radians(90.0), 12)


def powers(th):
    return torch.stack([th ** (2 * i + 1) for i in range(5)], -1)


PINV = torch.linalg.pinv(powers(TH_OUT.double())).float()


def to_polar(img_bgr, center=(320.0, 320.0), n_ang=N_ANG, n_rad=N_RAD):
    """640 x 640 BGR frame -> (n_ang, n_rad) uint8 grey polar image around `center`."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p = cv2.warpPolar(g, (n_rad, 2 * n_ang), tuple(center), R_MAX, cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR)
    return cv2.resize(p, (n_rad, n_ang), interpolation=cv2.INTER_AREA)


def normalise(polar_u8):
    """(B, n_ang, n_rad) uint8 array or tensor -> (B, 1, n_ang, n_rad) float tensor."""
    x = torch.as_tensor(polar_u8).float().unsqueeze(1)
    return (x / 255.0 - 0.45) / 0.25


def ls_layer(radii, pinv=PINV):
    """(B, 12) radii -> (B, 5) curve coefficients exactly as the Kaggle checkpoints were trained: under
    fp16 autocast the least-squares matmul ran in half precision (inputs and output rounded, fp32
    accumulate) and the radii head learned around that rounding. In fp32 the same radii move the
    80-90 deg radius by 5-10 px (Polar run_1 A test: 5.97 px fp32 vs 5.29 fp16 on 400 frames)."""
    return (radii.float().half().float() @ pinv.float().half().float().T).half().float()


def coef_to_params(c, center=(320.0, 320.0)):
    """(B, 5) curve coefficients -> (B, 8) [k1..k4, fx, fy, cx, cy]."""
    f = c[:, :1]
    return torch.cat([c[:, 1:] / f, f, f, torch.full_like(f, center[0]), torch.full_like(f, center[1])], 1)


def _r8(c):
    return max(8, int(round(c / 8)) * 8)


class CircConv(nn.Module):
    """Conv2d over (angle, radius): circular padding along angle, zero padding along radius."""

    def __init__(self, cin, cout, k=3, stride=(1, 1), groups=1):
        super().__init__()
        self.p = k // 2
        self.conv = nn.Conv2d(cin, cout, k, stride, (0, self.p), groups=groups, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 0, self.p, self.p), mode="circular"))


def cbr(cin, cout, k=3, stride=(1, 1), groups=1):
    return nn.Sequential(CircConv(cin, cout, k, stride, groups), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def dw_sep(cin, cout, stride):
    return nn.Sequential(cbr(cin, cin, 3, stride, cin),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PolarCurveNet(nn.Module):
    def __init__(self, width=1.0, n_rad=N_RAD):
        super().__init__()
        ch = [_r8(c * width) for c in (16, 24, 32, 48, 64, 96, 96)]
        strides = [(2, 1), (2, 2), (2, 1), (2, 2), (2, 1), (1, 1)]   # (angle, radius): angle shrinks first
        layers = [cbr(1, ch[0], 3, (2, 1))]
        layers += [dw_sep(ch[i], ch[i + 1], s) for i, s in enumerate(strides)]
        self.features = nn.Sequential(*layers)
        c, d = ch[-1], _r8(96 * width)
        self.radial = nn.Sequential(
            nn.Conv1d(2 * c, d, 5, 1, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
            nn.Conv1d(d, d, 5, 2, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
            nn.Conv1d(d, _r8(64 * width), 5, 2, 2, bias=False), nn.BatchNorm1d(_r8(64 * width)),
            nn.ReLU(inplace=True))
        n_flat = _r8(64 * width) * (n_rad // 16)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 128), nn.ReLU(inplace=True), nn.Linear(128, 12))
        self.register_buffer("pinv", PINV.clone())

    def radii(self, x):
        """Monotone pixel radii at TH_OUT, (B, 12)."""
        h = self.features(x)
        h = torch.cat([h.mean(2), h.amax(2)], 1)
        z = self.head(self.radial(h)).float()
        return R_MAX * torch.cumsum(0.1 * F.softplus(z), 1)

    def forward(self, x):
        r = self.radii(x)
        with torch.autocast(r.device.type, enabled=False):   # the least-squares layer stays fp32 (ls_layer)
            return r.float() @ self.pinv.T


def load(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    m = PolarCurveNet(cfg.get("width", 1.0))
    m.load_state_dict(ck["model"])
    m.ls_fp16 = not cfg.get("ls_fp32", False)   # Polar run_1-3 were trained with the fp16 layer
    return m.to(device).eval()


def predict_coef(m, x):
    """Curve coefficients the way checkpoint m was trained (see ls_layer)."""
    r = m.radii(x)
    return ls_layer(r) if getattr(m, "ls_fp16", False) else r.float() @ m.pinv.T
