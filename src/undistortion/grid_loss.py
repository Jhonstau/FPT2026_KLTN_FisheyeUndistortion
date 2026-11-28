"""
Grid reprojection loss for Kannala-Brandt regression (after LaRecNet's global curvature constraint, Eq. 8).

Instead of comparing the 8 numbers, it compares what they do: a grid of incoming ray directions
(32 angles from the axis x 32 around it) is projected through the predicted lens and through the true
lens, and the loss is the mean pixel distance between the two projections. Two parameter sets that
bend the image the same way score the same, so correlated k terms and their different scales need
no hand-set weights. LaRecNet's Eq. 8 measures this on marked line pixels; a uniform grid needs no
line labels. Projection is forward only (theta -> pixel), so r(theta) never has to be inverted.

    L = grid_px / PIX_SCALE + HUBER_W * Huber(pred_z, true_z)

The Huber term on z-scored parameters (weight 0.3) steadies the first epochs, when predictions are
far off and the pixel term's gradients are large. PIX_SCALE puts ~10 px of error at loss 1.

The grid of each sample stops where the TRUE lens reaches R_LIM pixels (the inscribed circle of the
640 frame) or folds back, so every grid point is a pixel the image actually shows.

Also used as an evaluation metric (grid_px, in pixels) for every model, whatever loss it trained with.
"""

import math

import torch
import torch.nn.functional as F

N_THETA, N_PHI = 32, 32
R_LIM = 320.0          # pixels on the 640 frame
THETA_CAP = 1.75       # rad, ~100 deg: no lens in either dataset reaches further
PIX_SCALE = 10.0
HUBER_W = 0.3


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


def curv_loss(pred_z, true_z, mean, std):
    """pred_z / true_z: z-scored (B, 8); mean / std: tensors (8,) to get real units back."""
    pred_z, true_z = pred_z.float(), true_z.float()
    px = grid_px(pred_z * std + mean, true_z * std + mean).mean()
    return px / PIX_SCALE + HUBER_W * F.smooth_l1_loss(pred_z, true_z), px
