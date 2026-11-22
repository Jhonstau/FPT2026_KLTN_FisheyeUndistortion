"""PolarCurveNet's fixed least-squares layer and the curve-median logic (no checkpoint needed)."""
import math

import numpy as np
import torch

from FisheyeDistortion.scripts import model_polar as mp


def kb_radius(theta, f, k):
    return f * (theta + k[0] * theta ** 3 + k[1] * theta ** 5 + k[2] * theta ** 7 + k[3] * theta ** 9)


def test_least_squares_layer_recovers_a_kannala_brandt_lens():
    f, k = 210.0, (-0.003, -0.034, 0.010, -0.0004)
    radii = torch.tensor([[kb_radius(t, f, k) for t in mp.TH_OUT.tolist()]], dtype=torch.float32)
    coef = radii @ mp.PINV.T
    p = mp.coef_to_params(coef.double())[0].numpy()
    assert abs(p[4] - f) < 0.5                       # focal length
    assert p[4] == p[5] and p[6] == p[7] == 320.0    # fx = fy, centre fixed
    th = np.radians(np.linspace(5, 90, 18))          # the curve itself matches to well under a pixel
    assert np.abs(kb_radius(th, p[4], p[:4]) - kb_radius(th, f, k)).max() < 0.5


def test_model_output_is_monotone_and_has_right_shape():
    m = mp.PolarCurveNet().eval()
    x = torch.randn(2, 1, mp.N_ANG, mp.N_RAD)
    with torch.no_grad():
        r = m.radii(x)
        c = m(x)
    assert r.shape == (2, 12) and c.shape == (2, 5)
    assert torch.all(r[:, 1:] > r[:, :-1])           # softplus + cumsum: the lens can never fold


def test_polar_unwrap_shape():
    img = np.zeros((640, 640, 3), np.uint8)
    img[300:340, :] = 255
    p = mp.to_polar(img)
    assert p.shape == (mp.N_ANG, mp.N_RAD) and p.dtype == np.uint8
    x = mp.normalise(np.stack([p]))
    assert x.shape == (1, 1, mp.N_ANG, mp.N_RAD)


def test_parameter_count_matches_the_report():
    n = sum(p.numel() for p in mp.PolarCurveNet().parameters())
    assert n == 327_316
