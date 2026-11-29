"""
Lens estimation: predicts the Kannala-Brandt parameters [k1, k2, k3, k4, fx, fy, cx, cy] of a fisheye camera
from its frames, with one of the three models of the report (checkpoints in models/<name>/<name>.pt):

  "MobileViTv2"   proposed: MobileViTv2-0.75 (timm, ImageNet-1k), 2.48M parameters, 5 outputs [k1..k4, f],
                  trained with the grid loss; fx = fy = f and the centre is fixed at (320, 320)
  "InceptionV3"   baseline: Inception-V3 (torchvision ImageNet-1k weights), 21.8M parameters, 8 outputs
  "TinyCNN"       baseline: depthwise-separable CNN trained from scratch, 0.29M parameters, 8 outputs

and the ablation model, which is not offered in the dashboard:

  "MobileViTv2_NoAttention"  MobileViTv2 with the self-attention of its 9 transformer blocks removed, 1.84M
                             parameters, trained exactly as "MobileViTv2" otherwise

Every model reads a 224 x 224 RGB view of the 640 x 640 fisheye frame, pre-processed exactly as in its training
notebook, and predicts in that 640 frame.

predict_median takes the median over frames of the lens CURVE (radius at 12 fixed ray angles), not of each
parameter on its own: k1-k4 trade off against each other, so a per-parameter median can mix incompatible terms.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from undistortion.lens_curve import curve_radii, radii_to_params

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
LABEL_STATS = ROOT / "configs" / "label_stats.json"     # label mean / std of the Train split (8-output models)
LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
SIZE = 640

# name -> role shown in the dashboard; dict order = menu order (proposed first)
MODELS = {"MobileViTv2": "proposed", "InceptionV3": "baseline", "TinyCNN": "baseline"}
DEFAULT_MODEL = "MobileViTv2"
ABLATION_MODELS = {"MobileViTv2_NoAttention": "ablation"}
ALL_MODELS = {**MODELS, **ABLATION_MODELS}
LIGHT_MODELS = ("MobileViTv2", "MobileViTv2_NoAttention")      # train_MobileViTv2*.py: 5 outputs, own label stats


def checkpoint_path(name: str) -> Path:
    return MODEL_DIR / name / f"{name}.pt"


class MlpOnlyBlock(torch.nn.Module):
    """MobileViTv2 transformer block without its self-attention part: x + MLP(norm(x)), as in
    train_MobileViTv2_NoAttention.py."""
    def __init__(self, blk):
        super().__init__()
        self.norm2, self.mlp, self.drop_path2 = blk.norm2, blk.mlp, blk.drop_path2

    def forward(self, x, x_prev=None):
        return x + self.drop_path2(self.mlp(self.norm2(x)))


def remove_attention(m):
    """Replace every timm LinearTransformerBlock of a MobileViTv2 by an MlpOnlyBlock; returns the count."""
    blocks = [(n, b) for n, b in m.named_modules() if type(b).__name__ == "LinearTransformerBlock"]
    for n, b in blocks:
        parent, _, child = n.rpartition(".")
        setattr(m.get_submodule(parent) if parent else m, child, MlpOnlyBlock(b))
    return len(blocks)


class LensEstimator:
    def __init__(self, name: str = DEFAULT_MODEL, device=None, checkpoint: Path | None = None):
        if name not in ALL_MODELS:
            raise ValueError(f"unknown lens model {name!r}, expected one of {list(ALL_MODELS)}")
        self.name = name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        c = torch.load(checkpoint or checkpoint_path(name), map_location="cpu", weights_only=False)
        self.img_size = c["config"]["img_size"]
        if name in LIGHT_MODELS:                        # train_MobileViTv2*.py checkpoint: own label stats
            import timm
            self.model = timm.create_model(c["model_name"], pretrained=False, num_classes=5)
            if c["config"].get("no_attention"):
                remove_attention(self.model)
            self.mean5, self.std5 = c["mean5"].double().numpy(), c["std5"].double().numpy()
            im_mean, im_std = c["pretrained_cfg"]["mean"], c["pretrained_cfg"]["std"]
        else:                                           # train_TinyCNN / train_InceptionV3 notebooks
            if name == "TinyCNN":
                from undistortion.tinycnn import TinyCNN
                self.model = TinyCNN(width=c["config"]["width"], img_size=self.img_size)
            else:
                import timm
                self.model = timm.create_model(c["model_name"], pretrained=False, num_classes=8)
            s = json.loads(LABEL_STATS.read_text())
            self.mean = np.array([s[k]["mean"] for k in LABEL_COLS])
            self.std = np.array([s[k]["std"] for k in LABEL_COLS])
            self.std[self.std < 1e-8] = 1.0
            im_mean, im_std = c["data_cfg"]["mean"], c["data_cfg"]["std"]
        self.model.load_state_dict(c["model"])
        self.model = self.model.to(self.device).eval()
        self.im_mean, self.im_std = np.array(im_mean), np.array(im_std)

    def _input(self, frames_bgr):
        """640 x 640 BGR frames -> normalised (N, 3, s, s) tensor, resized as in training."""
        s = self.img_size
        if self.name in LIGHT_MODELS:                   # cv2 INTER_AREA (train_MobileViTv2.py)
            x = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (s, s), interpolation=cv2.INTER_AREA)
                 for f in frames_bgr]
        else:                                           # torchvision Resize on PIL images = PIL bilinear
            x = [np.asarray(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((s, s), Image.BILINEAR))
                 for f in frames_bgr]
        x = np.stack(x).astype(np.float32) / 255.0
        x = (x - self.im_mean) / self.im_std
        return torch.from_numpy(x.astype(np.float32)).permute(0, 3, 1, 2).to(self.device)

    @torch.no_grad()
    def predict_params(self, imgs, bgr=True):
        """Square frames (any side) -> (N, 8) parameters in the 640 training frame."""
        frames = [cv2.resize(im if bgr else cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (SIZE, SIZE),
                             interpolation=cv2.INTER_AREA) if im.shape[:2] != (SIZE, SIZE) else
                  (im if bgr else cv2.cvtColor(im, cv2.COLOR_RGB2BGR)) for im in imgs]
        z = self.model(self._input(frames)).double().cpu().numpy()
        if self.name in LIGHT_MODELS:
            p5 = z * self.std5 + self.mean5
            c = np.full(len(p5), SIZE / 2.0)
            return np.column_stack([p5[:, :4], p5[:, 4], p5[:, 4], c, c])     # fx = fy = f, centre (320, 320)
        return z * self.std + self.mean

    def predict_median(self, imgs, scale_to=None, bgr=True, chunk=32):
        """Median lens over frames of one fixed camera, as a dict {k1..k4, fx, fy, cx, cy, std}.
        scale_to: side of the real square frame; fx, fy, cx, cy are scaled from 640 to it."""
        P = np.concatenate([self.predict_params(imgs[i:i + chunk], bgr) for i in range(0, len(imgs), chunk)])
        p = radii_to_params(np.median(curve_radii(P), 0), (float(np.median(P[:, 6])), float(np.median(P[:, 7]))))
        s = (scale_to / SIZE) if scale_to else 1.0
        p[4:] *= s
        out = {c: float(v) for c, v in zip(LABEL_COLS, p)}
        out["std"] = {c: float(P[:, i].std() * (s if i >= 4 else 1.0)) for i, c in enumerate(LABEL_COLS)}
        return out
