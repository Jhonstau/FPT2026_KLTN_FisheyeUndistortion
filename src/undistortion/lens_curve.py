"""
Kannala-Brandt lens curve helpers.

A radial fisheye lens maps a ray at angle theta from the optical axis to the image radius
    r(theta) = f * (theta + k1 theta^3 + k2 theta^5 + k3 theta^7 + k4 theta^9)     (pixels)
which is a polynomial c0 theta + c1 theta^3 + ... + c4 theta^9 with c0 = f and c_i = f * k_i.

The individual k1-k4 trade off against each other (only the curve is identifiable from an image), so a
median over several frames is taken over the curve, sampled at the 12 ray angles TH_OUT
(7.5, 15, 22.5, 30, 37.5, 45, 52.5, 60, 67.5, 75, 82.5 and 90 degrees), and turned back into the 5 curve
coefficients by the fixed least-squares layer PINV.
"""

import math

import numpy as np
import torch

TH_OUT = torch.linspace(math.radians(7.5), math.radians(90.0), 12)


def powers(th):
    """(..., ) angles -> (..., 5) odd powers theta, theta^3, ..., theta^9."""
    return torch.stack([th ** (2 * i + 1) for i in range(5)], -1)


PINV = torch.linalg.pinv(powers(TH_OUT.double())).float()       # (5, 12): radii -> coefficients


def curve_radii(params):
    """(N, 8) [k1..k4, fx, fy, cx, cy] array -> (N, 12) image radius (pixels) at TH_OUT, using fx as f."""
    th = TH_OUT.double().numpy()[None]
    k = np.asarray(params, dtype=np.float64)
    poly = th + k[:, :1] * th ** 3 + k[:, 1:2] * th ** 5 + k[:, 2:3] * th ** 7 + k[:, 3:4] * th ** 9
    return k[:, 4:5] * poly


def coef_to_params(c, center=(320.0, 320.0)):
    """(B, 5) curve coefficients -> (B, 8) [k1..k4, fx, fy, cx, cy] with fx = fy = c0 and k_i = c_i / c0."""
    f = c[:, :1]
    return torch.cat([c[:, 1:] / f, f, f, torch.full_like(f, center[0]), torch.full_like(f, center[1])], 1)


def radii_to_params(radii, center=(320.0, 320.0)):
    """(12,) radii at TH_OUT -> (8,) parameters, through the least-squares layer."""
    coef = torch.as_tensor(radii, dtype=torch.float64) @ PINV.double().T
    return coef_to_params(coef[None], center)[0].numpy()
