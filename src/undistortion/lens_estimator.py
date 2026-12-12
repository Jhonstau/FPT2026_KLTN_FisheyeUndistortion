"""
Lens estimation: predicts the Kannala-Brandt parameters [k1, k2, k3, k4, fx, fy, cx, cy] of a fisheye camera
from its frames, with one of the lens models of the report. Every model was trained with seeds 1, 2 and 3
(checkpoints models/<name>/<name>_seed<seed>.pt); seed 1 is used unless another seed is given:

  "OurModel"   Our Model: MobileViTv2-0.75 (timm, ImageNet-1k) with coordinate channels, a 1 x 1 convolution and
               attention pooling with 2 queries, one MLP for f and one for k1..k4 (our_model.py); 4.00M parameters,
               256 x 256 input
  "TinyCNN"    baseline: TinyCNN (arXiv:2609.20290) with a regression head, trained from scratch (tinycnn.py);
               0.22M parameters, 224 x 224 input
  "SingleNet"  baseline: SingleNet with classification outputs (singlenet.py); Inception-V3 backbone,
               59.8M parameters, 299 x 299 input

and the three ablation runs of Our Model (everything else unchanged):

  "OurModel_NoAttention"               backbone self-attention removed and attention pooling replaced by the
                                       mean of the tokens; 2.30M parameters
  "OurModel_BaselineLoss"              trained with the baseline models' loss (Smooth L1 on the 5 z-scored
                                       parameters, no grid term) instead of our loss; 4.00M parameters
  "OurModel_NoAttention_BaselineLoss"  both changes; 2.30M parameters

Every model predicts in the 640 x 640 frame of the dataset: fx = fy = f and the centre is fixed at (320, 320).
Each one reads the frame resized exactly as in its training code.

predict_median takes the median over frames of the lens CURVE (radius at 12 fixed ray angles), not of each
parameter on its own: k1-k4 trade off against each other, so a per-parameter median can mix incompatible terms.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from undistortion.lens_curve import curve_radii, radii_to_params

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
SIZE = 640

# name -> role; dict order = menu order (our model first)
MODELS = {"OurModel": "ours", "TinyCNN": "baseline", "SingleNet": "baseline"}
DEFAULT_MODEL = "OurModel"
ABLATION_MODELS = {"OurModel_NoAttention": "ablation", "OurModel_BaselineLoss": "ablation",
                   "OurModel_NoAttention_BaselineLoss": "ablation"}
ALL_MODELS = {**MODELS, **ABLATION_MODELS}
SEEDS = (1, 2, 3)
DEFAULT_SEED = 1
# names shown in the dashboard and in tables
LABELS = {"OurModel": "Our Model", "TinyCNN": "TinyCNN", "SingleNet": "SingleNet",
          "OurModel_NoAttention": "Ablation: No Attention",
          "OurModel_BaselineLoss": "Ablation: Baseline Loss",
          "OurModel_NoAttention_BaselineLoss": "Ablation: No Attention + Baseline Loss"}
OUR_MODELS = ("OurModel", *ABLATION_MODELS)          # same class (our_model.py), same input


def checkpoint_path(name: str, seed: int = DEFAULT_SEED) -> Path:
    return MODEL_DIR / name / f"{name}_seed{seed}.pt"


class LensEstimator:
    def __init__(self, name: str = DEFAULT_MODEL, device=None, checkpoint: Path | None = None, seed: int = DEFAULT_SEED):
        if name not in ALL_MODELS:
            raise ValueError(f"unknown lens model {name!r}, expected one of {list(ALL_MODELS)}")
        self.name = name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed
        path = checkpoint or checkpoint_path(name, seed)
        if name == "SingleNet":
            from undistortion import singlenet
            self._singlenet = singlenet
            self.model = singlenet.load_singlenet(path, self.device)
            self.img_size = singlenet.IMG_SIZE
            self.im_mean, self.im_std = np.array(singlenet.MEAN), np.array(singlenet.STD)
            return
        c = torch.load(path, map_location="cpu", weights_only=False)
        self.img_size = c["config"]["img_size"]
        if name in OUR_MODELS:          # label and image statistics are buffers inside the weights
            from undistortion.our_model import KannalaBrandtMobileViTv2, apply_ablation
            self.model = apply_ablation(
                KannalaBrandtMobileViTv2(backbone_name=c["config"]["model_name"], pretrained=False), c["config"])
            self.model.load_state_dict({k[4:]: v for k, v in c["model"].items() if k.startswith("net.")})
        else:                           # TinyCNN: z-scored outputs, label mean / std in the checkpoint
            from undistortion.tinycnn import TinyCNN
            self.model = TinyCNN()
            self.model.load_state_dict(c["model"])
            self.mean5, self.std5 = np.array(c["label_mean"]), np.array(c["label_std"])
            self.im_mean, self.im_std = np.array(c["data_cfg"]["mean"]), np.array(c["data_cfg"]["std"])
        self.model = self.model.to(self.device).eval()

    def _input(self, frames_bgr):
        """640 x 640 BGR frames -> (N, 3, s, s) tensor, resized and normalised as in training."""
        s = self.img_size
        if self.name in OUR_MODELS:     # cv2 INTER_AREA, RGB in [0, 1] (the model normalises itself)
            x = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (s, s), interpolation=cv2.INTER_AREA)
                          for f in frames_bgr]).astype(np.float32) / 255.0
        else:                           # torchvision Resize on PIL images = PIL bilinear, then mean / std
            x = np.stack([np.asarray(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((s, s), Image.BILINEAR))
                          for f in frames_bgr]).astype(np.float32) / 255.0
            x = (x - self.im_mean) / self.im_std
        return torch.from_numpy(x.astype(np.float32)).permute(0, 3, 1, 2).to(self.device)

    @torch.no_grad()
    def predict_params(self, imgs, bgr=True):
        """Square frames (any side) -> (N, 8) parameters in the 640 training frame."""
        frames = [im if bgr else cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for im in imgs]
        frames = [f if f.shape[:2] == (SIZE, SIZE) else cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                  for f in frames]
        x = self._input(frames)
        if self.name == "SingleNet":
            m = self.model
            return self._singlenet.decode(m, m(x), m.label_min, m.label_max).astype(np.float64)
        if self.name in OUR_MODELS:     # predict() returns f and k1..k4 in real units
            o = self.model.predict(x)
            k, f = o["k"].double().cpu().numpy(), o["f"].double().cpu().numpy()[:, 0]
        else:
            p5 = self.model(x).double().cpu().numpy() * self.std5 + self.mean5
            k, f = p5[:, :4], p5[:, 4]
        c = np.full(len(f), SIZE / 2.0)
        return np.column_stack([k, f, f, c, c])           # fx = fy = f, centre (320, 320)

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
