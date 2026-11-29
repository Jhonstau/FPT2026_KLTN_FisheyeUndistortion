"""Lens models: the curve least-squares layer and the TinyCNN shape (no checkpoint needed), and the three report
models and the ablation model loaded from their checkpoints (skipped when models/<name>/<name>.pt is missing, for example in CI)."""
import numpy as np
import pytest
import torch

from undistortion.lens_curve import PINV, TH_OUT, coef_to_params, curve_radii, radii_to_params
from undistortion.lens_estimator import ALL_MODELS, LensEstimator, checkpoint_path
from undistortion.tinycnn import TinyCNN


def kb_radius(theta, f, k):
    return f * (theta + k[0] * theta ** 3 + k[1] * theta ** 5 + k[2] * theta ** 7 + k[3] * theta ** 9)


def test_least_squares_layer_recovers_a_kannala_brandt_lens():
    f, k = 210.0, (-0.003, -0.034, 0.010, -0.0004)
    radii = torch.tensor([[kb_radius(t, f, k) for t in TH_OUT.tolist()]], dtype=torch.float32)
    p = coef_to_params((radii @ PINV.T).double())[0].numpy()
    assert abs(p[4] - f) < 0.5                       # focal length
    assert p[4] == p[5] and p[6] == p[7] == 320.0    # fx = fy, centre fixed
    th = np.radians(np.linspace(5, 90, 18))          # the curve itself matches to well under a pixel
    assert np.abs(kb_radius(th, p[4], p[:4]) - kb_radius(th, f, k)).max() < 0.5


def test_curve_round_trip():
    p = np.array([[-0.003, -0.034, 0.010, -0.0004, 210.0, 210.0, 320.0, 320.0]])
    q = radii_to_params(curve_radii(p)[0])
    assert np.abs(curve_radii(q[None]) - curve_radii(p)).max() < 0.05


def test_tinycnn_shape_and_size():
    m = TinyCNN(width=1.5, img_size=224).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 8)
    assert sum(p.numel() for p in m.parameters()) == 285_976          # 0.29 M in the report


PARAMS = {"MobileViTv2": 2_482_934, "InceptionV3": 21_801_960, "TinyCNN": 285_976,
          "MobileViTv2_NoAttention": 1_838_957}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(ALL_MODELS))
def test_checkpoint_predicts_a_plausible_lens(name):
    if not checkpoint_path(name).exists():
        pytest.skip(f"{checkpoint_path(name)} not present")
    pytest.importorskip("timm")
    est = LensEstimator(name, device="cpu")
    assert sum(p.numel() for p in est.model.parameters()) == PARAMS[name]
    frames = [np.random.default_rng(i).integers(0, 255, (640, 640, 3), dtype=np.uint8) for i in range(3)]
    P = est.predict_params(frames)
    assert P.shape == (3, 8) and np.isfinite(P).all()
    med = est.predict_median(frames, scale_to=1280)
    assert 100 < med["fx"] / 2 < 400 and med["cx"] == pytest.approx(640, abs=20)
