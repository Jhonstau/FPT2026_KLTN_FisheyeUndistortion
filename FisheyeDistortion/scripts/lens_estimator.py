"""
Lens estimator for the v3 models, with the same interface as predictor.Predictor (predict_median), so the
Pipeline can use either.

Models (FisheyeDistortion/models/kout/), all trained on the v3 D dataset:
  "polar_run5"       Polar run_5: PolarCurveNet, 0.33M parameters, unwrap around the frame centre (proposed)
  "tinyvit21m_run3"  TinyViT-21M run_3: Kannala-Brandt parameters regressed from a 224 view (earlier proposal)
  "tinyvit5m_run2"   TinyViT-5M run_2: same regression from a 224 view (baseline)
  "tinycnn224_run4"  TinyCNN-224 run_4: convolution-only regressor on a 224 view (baseline)

All predict in the 640 x 640 training frame. predict_median takes the median over frames of the lens CURVE
(radius at 12 fixed ray angles), not of each parameter on its own: individual k1-k4 trade off against each
other (the curve is what is identifiable), so a per-parameter median can mix incompatible terms. The median
curve is turned back into k1-k4 and f by the same least-squares layer the Polar model uses.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import model_polar as mp  # noqa: E402

LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
KOUT = HERE.parent / "models" / "kout"
# label normalisation of the v3 D training split, shared by every regressor trained on it
D_NORM_STATS = KOUT / "fisheye-tinyvit-21m-v3-d" / "norm_stats.json"
MODELS = {
    "polar_run5": ("polar", KOUT / "fisheye-polar-w1-v3d" / "best.pt", None),
    "tinyvit21m_run3": ("regressor", KOUT / "fisheye-tinyvit-21m-v3-d" / "best.pt", D_NORM_STATS),
    "tinyvit5m_run2": ("regressor", KOUT / "fisheye-tinyvit-5m-v3-d" / "best.pt", D_NORM_STATS),
    "tinycnn224_run4": ("regressor", KOUT / "fisheye-tinycnn-224-v3-d" / "best.pt", D_NORM_STATS),
}
SIZE = 640
IMAGENET_MEAN, IMAGENET_STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def curve_radii(params):
    """(N, 8) Kannala-Brandt params -> (N, 12) image radius (pixels) at mp.TH_OUT."""
    th = mp.TH_OUT.double().numpy()[None]
    k = params[:, :4]
    poly = th + k[:, :1] * th ** 3 + k[:, 1:2] * th ** 5 + k[:, 2:3] * th ** 7 + k[:, 3:4] * th ** 9
    return params[:, 4:5] * poly


class LensEstimator:
    def __init__(self, name="polar_run5", device=None):
        self.name = name
        self.kind, ckpt, stats = MODELS[name]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.kind == "polar":
            self.model = mp.load(ckpt, self.device)
        else:
            c = torch.load(ckpt, map_location="cpu", weights_only=False)
            arch = c.get("model_name", "tiny_vit_21m_224.dist_in22k_ft_in1k")
            if arch == "tinycnn":
                from model_tiny import TinyCNN
                self.model = TinyCNN(width=c["config"]["width"], img_size=c["config"]["img_size"])
            else:
                import timm
                self.model = timm.create_model(arch, pretrained=False, num_classes=8)
            self.model.load_state_dict(c["model"])
            self.model = self.model.to(self.device).eval()
            s = json.loads(Path(stats).read_text())
            self.mean = np.array([s[c]["mean"] for c in LABEL_COLS])
            self.std = np.array([s[c]["std"] for c in LABEL_COLS])
            self.std[self.std < 1e-8] = 1.0

    @torch.no_grad()
    def predict_params(self, imgs, bgr=True):
        """Square frames (any side) -> (N, 8) params in the 640 training frame."""
        frames = [cv2.resize(im if bgr else cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (SIZE, SIZE),
                             interpolation=cv2.INTER_AREA) for im in imgs]
        if self.kind == "polar":
            x = mp.normalise(np.stack([mp.to_polar(f) for f in frames])).to(self.device)
            coef = mp.predict_coef(self.model, x).double().cpu()
            return mp.coef_to_params(coef).numpy()
        x = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
                      for f in frames]).astype(np.float32) / 255.0
        x = torch.from_numpy(((x - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)).permute(0, 3, 1, 2)
        return self.model(x.to(self.device)).double().cpu().numpy() * self.std + self.mean

    def predict_median(self, imgs, scale_to=None, bgr=True, chunk=32):
        """Median lens over frames of one fixed camera, as a dict like Predictor.predict_median (plus std).
        scale_to: side of the real square frame; fx, fy, cx, cy are scaled from 640 to it."""
        P = np.concatenate([self.predict_params(imgs[i:i + chunk], bgr) for i in range(0, len(imgs), chunk)])
        r = np.median(curve_radii(P), 0)
        coef = torch.tensor(r, dtype=torch.float64) @ mp.PINV.double().T
        p = mp.coef_to_params(coef[None], (float(np.median(P[:, 6])), float(np.median(P[:, 7]))))[0].numpy()
        s = (scale_to / SIZE) if scale_to else 1.0
        p[4:] *= s
        out = {c: float(v) for c, v in zip(LABEL_COLS, p)}
        out["std"] = {c: float(P[:, i].std() * (s if i >= 4 else 1.0)) for i, c in enumerate(LABEL_COLS)}
        return out
