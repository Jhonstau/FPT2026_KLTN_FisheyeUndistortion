"""
Grid distance: the evaluation metric of every lens model in the report, whatever loss it was trained with.

A grid of 1,024 rays, 32 angles from the optical axis x 32 directions around it, is projected through the predicted
lens and through the true lens with the Kannala-Brandt formula, and the grid distance is the mean pixel distance
between the two projections. The 32 angles are the middles of 32 equal steps from 0 to the largest angle where the
TRUE lens curve still rises and stays within R_LIM pixels (the inscribed circle of the 640 x 640 frame), at most
THETA_CAP, so every ray lands on a pixel the image actually shows.
"""

import math

import torch

N_THETA, N_PHI = 32, 32
R_LIM = 320.0          # pixels on the 640 frame
THETA_CAP = 1.75       # rad, ~100 deg: no lens in either dataset reaches further


def kb_radius(theta, k):
    """theta (..., ) and k (B, 4) broadcast -> normalised KB radius."""
    t2 = theta * theta
    k1, k2, k3, k4 = (k[:, i].view(-1, *([1] * (theta.dim() - 1))) for i in range(4))
    return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


@torch.no_grad()
def theta_limit(p_true, n=256):
    """Per sample: largest theta where the true lens is still rising and inside R_LIM pixels."""
    t = torch.linspace(0, THETA_CAP, n, device=p_true.device).expand(p_true.shape[0], n)
    r = kb_radius(t, p_true[:, :4]) * torch.minimum(p_true[:, 4], p_true[:, 5]).unsqueeze(1)
    rising = torch.cat([torch.ones_like(r[:, :1], dtype=torch.bool), r[:, 1:] > r[:, :-1]], 1)
    ok = (torch.cumprod(rising.int(), 1).bool()) & (r <= R_LIM)
    idx = ok.int().cumsum(1).argmax(1)              # last index still ok
    return t[torch.arange(len(t)), idx].clamp_min(THETA_CAP / n)


def project_grid(p, theta, phi):
    """p (B, 8) real units; theta (B, T, 1); phi (1, 1, P) -> pixel x, y (B, T, P)."""
    r = kb_radius(theta, p[:, :4])
    fx, fy, cx, cy = (p[:, i].view(-1, 1, 1) for i in range(4, 8))
    return fx * r * torch.cos(phi) + cx, fy * r * torch.sin(phi) + cy


def grid_px(p_pred, p_true):
    """Mean pixel distance between the two lenses' projections of the same ray grid, per sample (B,)."""
    p_pred, p_true = p_pred.float(), p_true.float()
    tl = theta_limit(p_true)
    i = (torch.arange(N_THETA, device=p_true.device, dtype=torch.float32) + 0.5) / N_THETA
    theta = (tl.view(-1, 1) * i.view(1, -1)).unsqueeze(-1)
    phi = (torch.arange(N_PHI, device=p_true.device, dtype=torch.float32) * (2 * math.pi / N_PHI)).view(1, 1, -1)
    xp, yp = project_grid(p_pred, theta, phi)
    xt, yt = project_grid(p_true, theta, phi)
    return torch.sqrt((xp - xt) ** 2 + (yp - yt) ** 2 + 1e-6).mean(dim=(1, 2))

