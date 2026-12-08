# MobileViTv2-0.75 ablation run_3 (no attention, baseline loss) (2026-12-06): ablation of MobileViTv2-0.75 attention pooling run_1 (seed 42) with
# backbone attention + attention pooling removed, baseline loss (run_5); everything else unchanged.
#
# MobileViTv2-0.75 attention pooling run_1 (2026-12-04): the MobileViTv2-1.0 attention pooling run_1 kernel below with
# only the backbone swapped to timm mobilevitv2_075 (teammate's request); head, loss, data, schedule and seed unchanged.
#
# MobileViTv2-1.0 attention pooling run_1 (2026-12-02): teammate's new_undistortion/model1.py + loss/loss.py on the run_5 kernel.
# Model and loss code below is pasted unchanged. Loss image_size = (640, 640): f labels are in 640 px.
# Validation / early stop / test metric: the old ray-grid pixel error (comparable with earlier runs).
#
# MobileViTv2-0.75 run_5 (2026-11-27): run_1 re-run with every loss logged per epoch (training and Dev loss,
# grid and Huber terms, training split scored in eval mode); training unchanged.
#
# Light Kannala-Brandt regressors on the dataset (2026-11-26): MobileNetV4-Conv-Small, EfficientViT-B0 and
# MobileViTv2-0.75, each under 5M parameters, ImageNet-pretrained (timm), one per Kaggle account.
#
# Output: 5 numbers [k1, k2, k3, k4, f] (z-scored with the training split's norm_stats.json). No 12 radii, no
# least-squares layer: the network outputs the Kannala-Brandt parameters directly. In the dataset fx = fy and
# cx = cy = 320 always, so f stands for both focal lengths and the centre is fixed at (320, 320).
#
# Loss: grid reprojection loss after LaRecNet's global curvature constraint (Eq. 8): a 32 x 32 grid of ray
# directions (32 angles from the axis x 32 around it) is projected through the predicted and the true lens with
# the Kannala-Brandt formula; loss = mean pixel distance / 10 + 0.3 x Huber on the z-scored parameters. Same as
# scripts/curv_loss.py and the TinyViT-21M / DINOv2 runs, so the grid pixel error is directly comparable.
#
# Head: each model's standard pretrained head (global average pooling -> linear), no attention pooling.
#
# Data: every image is decoded ONCE from the zips into a 224 x 224 RGB uint8 array in RAM (about 10.5 GB).
# The older notebooks decoded every JPEG on every epoch (6-7 min per epoch), which cannot fit 150 epochs into
# Kaggle's 12 h limit. Photometric augmentation runs on the GPU; no geometric augmentation (it would change
# the lens labels).
#
# Time limits: Kaggle kills a run at 12 h and drops its outputs. An epoch is only started if it is predicted to
# end before CONFIG["train_stop_h"]; a batch loop that still runs past CONFIG["hard_stop_h"] - 0.1 h is cut
# short. Test evaluation and all files are then written before CONFIG["hard_stop_h"] (11.5 h). best.pt,
# last.pt and history.csv are also rewritten after every epoch.
#
# Local smoke test: FISH_INPUT=<dir with D/norm_stats.json and D/{train,val,test}/{labels.csv,images/}>
# FISH_WORK=<out dir> FISH_SMOKE=1 python kernel_light_kb.py
import glob, json, math, os, queue, threading, time, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

T_START = time.time()

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    import timm
except ImportError:
    os.system("pip install -q -U timm")
    import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIG = dict(
    run_name="MobileViTv2-0.75 ablation run_3 (no attention, baseline loss)",
    no_attention=True,       # backbone self-attention removed AND attention pooling -> mean pooling
    baseline_loss=True,      # run_5 loss: grid px / 10 + 0.3 x Smooth L1 on z-scores
    model_name="mobilevitv2_075",
    img_size=256,
    batch=64,
    epochs=150,
    lr=3e-4,              # pretrained backbone
    lr_head=1e-3,         # new head
    wd=0.05,
    warmup_epochs=3,
    patience=30,          # epochs without a better val grid px; cosine LR improves late, so not too short
    seed=42,
    data_subdir="D",
    train_stop_h=11.25,   # do not start an epoch that would end after this
    hard_stop_h=11.5,     # everything (training, test, files) done before this; Kaggle kills at 12 h
)

SMOKE = os.environ.get("FISH_SMOKE") == "1"
if SMOKE:
    CONFIG.update(epochs=3, warmup_epochs=1, patience=2)
    if os.environ.get("FISH_MODEL"):
        CONFIG["model_name"] = os.environ["FISH_MODEL"]
INPUT = Path(os.environ.get("FISH_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("FISH_WORK", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)

LABEL5 = ["k1", "k2", "k3", "k4", "fx"]      # fx = fy = f in the dataset
LABEL8 = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
CENTER = 320.0
torch.manual_seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"])
DEVICE = "cuda"
assert torch.cuda.is_available(), "needs a GPU (Settings -> Accelerator: GPU T4)"
assert torch.cuda.get_device_capability() >= (7, 0), "P100 (sm_60) is not supported by this torch: use T4"
print(CONFIG["run_name"], "| GPU", torch.cuda.get_device_name(0), "| torch", torch.__version__,
      "| timm", timm.__version__, "| cpus", os.cpu_count(), flush=True)


def hours():
    return (time.time() - T_START) / 3600


# ---------------------------------------------------------------- data: decode once into RAM
def data_dir(tag):
    hits = [h for h in glob.glob(str(INPUT / "**" / "norm_stats.json"), recursive=True) if Path(h).parent.name == tag]
    assert hits, glob.glob(str(INPUT / "**" / "norm_stats.json"), recursive=True)
    return Path(hits[0]).parent


def _prep(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (CONFIG["img_size"], CONFIG["img_size"]), interpolation=cv2.INTER_AREA)


def _decode(args):
    src, names = args
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as zf:
            return np.stack([_prep(cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)) for n in names])
    return np.stack([_prep(cv2.imread(str(Path(src) / n), cv2.IMREAD_COLOR)) for n in names])


def split_source(split):
    """(source, labels DataFrame, member names): a <split>.zip, or an extracted <split>/ folder."""
    base = data_dir(CONFIG["data_subdir"])
    z = base / f"{split}.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            lab_name = next(n for n in names if n.endswith("labels.csv") and "/test/test/" not in n)
            lab = pd.read_csv(zf.open(lab_name))
        prefix = lab_name[: -len("labels.csv")] + "images/"
        return str(z), lab, [prefix + f for f in lab["filename"]]
    hits = [h for h in glob.glob(str(base / "**" / "labels.csv"), recursive=True) if Path(h).parent.name == split]
    assert hits, f"no {split}.zip or {split}/labels.csv under {base}"
    d = Path(hits[0]).parent
    lab = pd.read_csv(d / "labels.csv")
    return str(d), lab, ["images/" + f for f in lab["filename"]]


def load_split(split):
    src, lab, files = split_source(split)
    if SMOKE:
        lab, files = lab.iloc[:256].reset_index(drop=True), files[:256]
    chunks = [(src, files[i:i + 256]) for i in range(0, len(files), 256)]
    t0 = time.time()
    pool = ProcessPoolExecutor if os.name != "nt" else ThreadPoolExecutor   # Windows smoke test: no fork
    with pool(os.cpu_count()) as ex:
        X = np.concatenate(list(ex.map(_decode, chunks)))
    assert np.allclose(lab["fx"], lab["fy"]) and np.allclose(lab["cx"], CENTER) and np.allclose(lab["cy"], CENTER)
    print(f"{split}: {len(X)} images {X.shape[1:]} decoded in {time.time() - t0:.0f}s "
          f"({X.nbytes / 1e9:.1f} GB) | {hours():.2f} h", flush=True)
    return X, lab, src, files


DATA = {s: load_split(s) for s in ("train", "val", "test")}
stats = json.load(open(data_dir(CONFIG["data_subdir"]) / "norm_stats.json"))
MEAN5 = torch.tensor([stats[c]["mean"] for c in LABEL5], device=DEVICE)
STD5 = torch.tensor([stats[c]["std"] for c in LABEL5], device=DEVICE)
Y = {s: torch.tensor(DATA[s][1][LABEL5].to_numpy(np.float32)) for s in DATA}      # real units


# ---------------------------------------------------------------- model
# ================= teammate model file (unchanged) =================
"""Kannala-Brandt parameter regression model.

Predicts the focal length f and the distortion coefficients k1..k4 of the
Kannala-Brandt fisheye camera model from a single distorted image.

Architecture
------------
feature map backbone  (B, 512, 8, 8)
  -> concat position embedding   -> (B, 515, 8, 8)
  -> Conv 1x1  515 -> 512                  -> (B, 512, 8, 8)
  -> Flatten                               -> (B, 64, 512)   64 tokens
  -> LayerNorm                             -> (B, 64, 512)
  -> Attention pooling, 2 queries          -> (B, 2, 512)
       |- z[:, 0] -> MLP 512->256->1       -> f
       |- z[:, 1] -> MLP 512->256->4       -> k1, k2, k3, k4

Input image
-----------
RGB tensor in [0, 1], shape (B, 3, 256, 256). The model applies the backbone
normalization itself (stored as buffers). For timm `mobilevitv2_100.cvnets_in1k`
the pretrained config is mean=(0, 0, 0), std=(1, 1, 1), bicubic, crop_pct=0.888,
i.e. the backbone was trained on plain [0, 1] pixels, NOT ImageNet mean/std.
Do not center-crop fisheye images (crop_pct is for ImageNet classification):
cropping cuts the image circle and changes f in pixels. Resize the full image.

Label normalization
-------------------
The heads predict z-scores. Label mean/std are stored as buffers, so they are
saved in the checkpoint (state_dict) and inference needs no extra file.
"""

import math

import timm
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Head building blocks
# ---------------------------------------------------------------------------
class CoordPositionEmbedding(nn.Module):
    """Concatenate fixed (x, y, r) coordinate channels to a feature map.

    x, y are normalized cell-center coordinates in [-1, 1] (image center = 0),
    r = sqrt(x^2 + y^2) / sqrt(2) is the normalized radius in [0, 1].
    The radius channel is useful because fisheye distortion is radially symmetric.
    """

    def __init__(self):
        super().__init__()
        self._cache = {}

    def _make_grid(self, h: int, w: int, device, dtype) -> torch.Tensor:
        key = (h, w, device, dtype)
        if key not in self._cache:
            ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h * 2 - 1
            xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w * 2 - 1
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            rr = torch.sqrt(xx ** 2 + yy ** 2) / math.sqrt(2.0)
            self._cache[key] = torch.stack([xx, yy, rr], dim=0)  # (3, H, W)
        return self._cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        grid = self._make_grid(h, w, x.device, x.dtype)
        grid = grid.unsqueeze(0).expand(b, -1, -1, -1)
        return torch.cat([x, grid], dim=1)  # (B, C + 3, H, W)


class AttentionPooling(nn.Module):
    """Pool a token sequence into `num_queries` vectors with learned queries."""

    def __init__(self, dim: int = 512, num_queries: int = 2,
                 num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout,
                                          batch_first=True)

    def forward(self, tokens: torch.Tensor, return_attn: bool = False):
        q = self.queries.expand(tokens.shape[0], -1, -1)  # (B, Q, D)
        z, attn = self.attn(q, tokens, tokens, need_weights=return_attn,
                            average_attn_weights=True)
        return (z, attn) if return_attn else z  # z: (B, Q, D)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int = 512, hidden_dim: int = 256,
                 out_dim: int = 1, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class KannalaBrandtHead(nn.Module):
    """Head: coord embedding -> 1x1 conv -> tokens -> LayerNorm -> attention pooling -> 2 MLPs."""

    def __init__(self, in_channels: int = 512, dim: int = 512,
                 hidden_dim: int = 256, num_heads: int = 8,
                 attn_dropout: float = 0.0, mlp_dropout: float = 0.1):
        super().__init__()
        self.pos_embed = CoordPositionEmbedding()
        self.mix = nn.Conv2d(in_channels + 3, dim, kernel_size=1)
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentionPooling(dim, num_queries=2, num_heads=num_heads,
                                     dropout=attn_dropout)
        self.head_f = MLPHead(dim, hidden_dim, 1, mlp_dropout)
        self.head_k = MLPHead(dim, hidden_dim, 4, mlp_dropout)

    def forward(self, feat: torch.Tensor, return_attn: bool = False) -> dict:
        x = self.pos_embed(feat)                # (B, 515, H, W)
        x = self.mix(x)                         # (B, 512, H, W)
        x = x.flatten(2).transpose(1, 2)        # (B, H*W, 512)
        x = self.norm(x)                        # (B, H*W, 512)

        if return_attn:
            z, attn = self.pool(x, return_attn=True)
        else:
            z = self.pool(x)                    # (B, 2, 512)

        f = self.head_f(z[:, 0])                # (B, 1)
        k = self.head_k(z[:, 1])                # (B, 4)

        out = {"f": f, "k": k, "params": torch.cat([f, k], dim=1)}  # params: (B, 5)
        if return_attn:
            out["attn"] = attn                  # (B, 2, H*W)
        return out


# ---------------------------------------------------------------------------
# Model 1: MobileViTv2-1.0 backbone + Kannala-Brandt head
# ---------------------------------------------------------------------------
class KannalaBrandtMobileViTv2(nn.Module):
    """MobileViTv2-1.0 (ImageNet-1k pretrained, classifier removed) + KannalaBrandtHead.

    Input: RGB in [0, 1], (B, 3, 256, 256). With a 256x256 input the backbone
    outputs (B, 512, 8, 8).
    forward() returns z-scores (for the loss); predict() returns f and k1..k4
    in their real units, using the label statistics stored in the buffers.
    """

    def __init__(self, backbone_name: str = "mobilevitv2_100",
                 pretrained: bool = True, **head_kwargs):
        super().__init__()
        # num_classes=0 and global_pool='' drop the classifier and pooling.
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                          num_classes=0, global_pool="")
        feat_channels = self.backbone.num_features  # 512 for mobilevitv2_100
        self.head = KannalaBrandtHead(in_channels=feat_channels, **head_kwargs)

        # Image normalization taken from the timm pretrained config.
        # mobilevitv2_100.cvnets_in1k: mean=(0, 0, 0), std=(1, 1, 1).
        pretrained_cfg = getattr(self.backbone, "pretrained_cfg", {}) or {}
        image_mean = pretrained_cfg.get("mean", (0.0, 0.0, 0.0))
        image_std = pretrained_cfg.get("std", (1.0, 1.0, 1.0))
        self.register_buffer("image_mean", torch.tensor(image_mean).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(image_std).view(1, 3, 1, 1))

        # Label normalization statistics, filled by set_label_stats().
        self.register_buffer("focal_mean", torch.zeros(1))
        self.register_buffer("focal_std", torch.ones(1))
        self.register_buffer("distortion_mean", torch.zeros(4))
        self.register_buffer("distortion_std", torch.ones(4))
        self.register_buffer("label_stats_ready", torch.tensor(False))

    # ------------------------------------------------------------------
    # Forward / inference
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, return_attn: bool = False) -> dict:
        """x: RGB in [0, 1]. Returns z-scores {"f", "k", "params"}."""
        x = (x - self.image_mean) / self.image_std
        feat = self.backbone.forward_features(x)  # (B, 512, 8, 8)
        return self.head(feat, return_attn=return_attn)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict:
        """Inference in real units: {"f": (B, 1), "k": (B, 4), "params": (B, 5)}."""
        if not bool(self.label_stats_ready):
            raise RuntimeError("Label statistics are not set. Call set_label_stats() "
                               "before training, or load a trained checkpoint.")
        out = self(x)
        f, k = self.denormalize_labels(out["f"], out["k"])
        return {"f": f, "k": k, "params": torch.cat([f, k], dim=1)}

    # ------------------------------------------------------------------
    # Label normalization
    # ------------------------------------------------------------------
    @torch.no_grad()
    def set_label_stats(self, focal_mean, focal_std, distortion_mean, distortion_std):
        """Store label mean/std (computed on the TRAIN split only)."""
        def to_buffer(value, like):
            return torch.as_tensor(value, dtype=like.dtype, device=like.device).reshape(like.shape)

        self.focal_mean.copy_(to_buffer(focal_mean, self.focal_mean))
        self.focal_std.copy_(to_buffer(focal_std, self.focal_std).clamp_min(1e-8))
        self.distortion_mean.copy_(to_buffer(distortion_mean, self.distortion_mean))
        self.distortion_std.copy_(to_buffer(distortion_std, self.distortion_std).clamp_min(1e-8))
        self.label_stats_ready.fill_(True)

    @torch.no_grad()
    def fit_label_stats(self, focal_labels, distortion_labels):
        """Compute and store stats from train labels: f (N,) or (N, 1), k (N, 4)."""
        focal_labels = torch.as_tensor(focal_labels, dtype=torch.float64).reshape(-1)
        distortion_labels = torch.as_tensor(distortion_labels, dtype=torch.float64).reshape(-1, 4)
        self.set_label_stats(focal_labels.mean(), focal_labels.std(),
                             distortion_labels.mean(dim=0), distortion_labels.std(dim=0))

    def normalize_labels(self, f: torch.Tensor, k: torch.Tensor):
        """Real units -> z-scores. Use on the targets before computing the loss."""
        f_z = (f.reshape(-1, 1) - self.focal_mean) / self.focal_std
        k_z = (k - self.distortion_mean) / self.distortion_std
        return f_z, k_z

    def denormalize_labels(self, f_z: torch.Tensor, k_z: torch.Tensor):
        """z-scores -> real units."""
        f = f_z * self.focal_std + self.focal_mean
        k = k_z * self.distortion_std + self.distortion_mean
        return f, k

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------
    def freeze_backbone(self, freeze: bool = True):
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    @staticmethod
    def _split_decay(module: nn.Module):
        """Split parameters into (decay, no_decay).

        No weight decay for 1-D parameters (biases, LayerNorm / BatchNorm weights)
        and for the learned attention pooling queries.
        """
        decay, no_decay = [], []
        for name, p in module.named_parameters():
            if p.ndim <= 1 or name.endswith("queries"):
                no_decay.append(p)
            else:
                decay.append(p)
        return decay, no_decay

    def param_groups(self, lr_backbone: float, lr_head: float, weight_decay: float = 0.05):
        """Separate learning rates for backbone / head, no decay for 1-D params and queries."""
        backbone_decay, backbone_no_decay = self._split_decay(self.backbone)
        head_decay, head_no_decay = self._split_decay(self.head)
        groups = [
            {"params": backbone_decay, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": backbone_no_decay, "lr": lr_backbone, "weight_decay": 0.0},
            {"params": head_decay, "lr": lr_head, "weight_decay": weight_decay},
            {"params": head_no_decay, "lr": lr_head, "weight_decay": 0.0},
        ]
        return [g for g in groups if len(g["params"]) > 0]


def build_model(pretrained: bool = True, **kwargs) -> KannalaBrandtMobileViTv2:
    return KannalaBrandtMobileViTv2(pretrained=pretrained, **kwargs)


# ================= teammate loss file (unchanged) =================
"""Loss for Kannala-Brandt parameter regression.

total = grid_loss + 0.2 * parameter_loss

grid_loss
---------
A 32x32 grid of points is laid over the distorted (fisheye) image. Each grid
point is lifted to a 3D ray with the GROUND TRUTH Kannala-Brandt camera
(no gradient, the ground truth is constant), then projected back into the
image with the PREDICTED camera. If the prediction is perfect, every point
lands exactly where it started. The loss is the L1 distance between the
predicted and the ground truth grid points, with coordinates normalized to
[0, 1] (x / width, y / height). Only the 32x32 grid intersections are used,
not every pixel.

Kannala-Brandt projection of a ray at incident angle theta:
    r(theta) = f * (theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9)
    point    = principal_point + r(theta) * (cos(phi), sin(phi))

parameter_loss
--------------
Smooth L1 between predicted and ground truth (f, k1..k4) in z-score space
(the model output space), so f and k have comparable scales.

Conventions
-----------
- f is in pixels of an image of size `image_size` = (height, width).
  The loss is computed in normalized [0, 1] coordinates, so any resolution
  works as long as f and image_size refer to the same image.
- Continuous pixel coordinates: the image spans [0, width] x [0, height].
- Principal point defaults to the image center (width / 2, height / 2).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Kannala-Brandt camera geometry
# ---------------------------------------------------------------------------
def kannala_brandt_radius(theta: torch.Tensor, f: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Distorted radius in pixels.

    theta: (B, P) incident angles in radians
    f:     (B, 1) focal length in pixels
    k:     (B, 4) distortion coefficients k1..k4
    returns (B, P)
    """
    theta2 = theta * theta
    # Horner form of 1 + k1*t^2 + k2*t^4 + k3*t^6 + k4*t^8
    polynomial = 1 + theta2 * (k[:, 0:1] + theta2 * (k[:, 1:2] + theta2 * (k[:, 2:3] + theta2 * k[:, 3:4])))
    return f * theta * polynomial


@torch.no_grad()
def unproject_points(points: torch.Tensor, f: torch.Tensor, k: torch.Tensor,
                     principal_point: torch.Tensor, max_incident_angle: float,
                     monotonic_samples: int = 512, bisection_steps: int = 40):
    """Lift image points to rays (incident angle + in-plane direction).

    Solves r(theta) = |point - principal_point| for theta by bisection on the
    interval where r(theta) is monotonically increasing.

    points:          (P, 2) pixel coordinates (shared by the whole batch)
    f, k:            (B, 1), (B, 4)
    principal_point: (B, 2) pixels
    returns theta (B, P), direction (B, P, 2) unit vectors, valid (B, P) bool
    """
    offset = points.unsqueeze(0) - principal_point.unsqueeze(1)          # (B, P, 2)
    radius_target = offset.norm(dim=-1)                                  # (B, P)
    direction = offset / radius_target.clamp_min(1e-8).unsqueeze(-1)     # (B, P, 2)

    # Largest theta for which r(theta) is still increasing (inverse is unique).
    theta_samples = torch.linspace(0, max_incident_angle, monotonic_samples,
                                   device=points.device, dtype=points.dtype)
    radius_samples = kannala_brandt_radius(theta_samples.expand(f.shape[0], -1), f, k)  # (B, S)
    increasing = (radius_samples[:, 1:] - radius_samples[:, :-1]) > 0
    monotonic_count = torch.cumprod(increasing.to(torch.int64), dim=1).sum(dim=1, keepdim=True)  # (B, 1)
    theta_limit = theta_samples[monotonic_count.squeeze(1)].unsqueeze(1)                       # (B, 1)
    radius_limit = torch.gather(radius_samples, 1, monotonic_count)                            # (B, 1)

    valid = radius_target <= radius_limit                                # (B, P)

    low = torch.zeros_like(radius_target)
    high = theta_limit.expand_as(radius_target).clone()
    for _ in range(bisection_steps):
        middle = 0.5 * (low + high)
        too_small = kannala_brandt_radius(middle, f, k) < radius_target
        low = torch.where(too_small, middle, low)
        high = torch.where(too_small, high, middle)
    theta = 0.5 * (low + high)
    return theta, direction, valid


def project_rays(theta: torch.Tensor, direction: torch.Tensor, f: torch.Tensor,
                 k: torch.Tensor, principal_point: torch.Tensor) -> torch.Tensor:
    """Project rays into the image with a Kannala-Brandt camera (differentiable).

    returns (B, P, 2) pixel coordinates
    """
    radius = kannala_brandt_radius(theta, f, k)                          # (B, P)
    return principal_point.unsqueeze(1) + radius.unsqueeze(-1) * direction


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
class KannalaBrandtLoss(nn.Module):
    def __init__(self, image_size=(256, 256), grid_size: int = 32,
                 parameter_weight: float = 0.2, smooth_l1_beta: float = 1.0,
                 max_incident_angle: float = math.radians(120),
                 monotonic_samples: int = 512, bisection_steps: int = 40):
        """
        image_size:         (height, width) of the image f is expressed in
        grid_size:          number of grid lines per axis (grid_size x grid_size points)
        parameter_weight:   weight of the smooth L1 parameter loss
        smooth_l1_beta:     beta of smooth L1 (in z-score units)
        max_incident_angle: largest ray angle from the optical axis considered
                            (120 deg covers lenses up to 240 deg field of view)
        """
        super().__init__()
        self.image_height, self.image_width = image_size
        self.parameter_weight = parameter_weight
        self.smooth_l1_beta = smooth_l1_beta
        self.max_incident_angle = max_incident_angle
        self.monotonic_samples = monotonic_samples
        self.bisection_steps = bisection_steps

        # Grid intersections in normalized [0, 1] coordinates, (P, 2) as (x, y).
        lines = torch.linspace(0.0, 1.0, grid_size)
        grid_y, grid_x = torch.meshgrid(lines, lines, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)
        self.register_buffer("grid_normalized", grid, persistent=False)
        self.register_buffer("image_scale", torch.tensor([float(self.image_width), float(self.image_height)]),
                             persistent=False)

    def _default_principal_point(self, batch_size: int, device, dtype) -> torch.Tensor:
        center = torch.tensor([self.image_width / 2.0, self.image_height / 2.0], device=device, dtype=dtype)
        return center.expand(batch_size, 2)

    def grid_loss(self, f_pred: torch.Tensor, k_pred: torch.Tensor,
                  f_true: torch.Tensor, k_true: torch.Tensor,
                  principal_point: torch.Tensor = None) -> torch.Tensor:
        """L1 on the 32x32 grid points in normalized [0, 1] coordinates.

        All inputs in real units: f (B,) or (B, 1) in pixels, k (B, 4).
        """
        # Float32 for the polynomial (theta^9) even under mixed precision.
        f_pred = f_pred.float().reshape(-1, 1)
        k_pred = k_pred.float()
        f_true = f_true.float().reshape(-1, 1)
        k_true = k_true.float()
        batch_size = f_true.shape[0]

        image_scale = self.image_scale.to(f_true.device)
        grid_pixels = self.grid_normalized.to(f_true.device) * image_scale   # (P, 2)
        if principal_point is None:
            principal_point = self._default_principal_point(batch_size, f_true.device, torch.float32)
        principal_point = principal_point.float()

        theta, direction, valid = unproject_points(
            grid_pixels, f_true, k_true, principal_point, self.max_incident_angle,
            self.monotonic_samples, self.bisection_steps)

        projected = project_rays(theta, direction, f_pred, k_pred, principal_point)  # (B, P, 2)

        # Normalize to [0, 1] before the L1.
        projected_normalized = projected / image_scale
        target_normalized = self.grid_normalized.to(f_true.device).unsqueeze(0).expand_as(projected_normalized)

        error = (projected_normalized - target_normalized).abs().mean(dim=-1)  # (B, P)
        valid = valid.to(error.dtype)
        return (error * valid).sum() / valid.sum().clamp_min(1.0)

    def parameter_loss(self, f_pred_z: torch.Tensor, k_pred_z: torch.Tensor,
                       f_true_z: torch.Tensor, k_true_z: torch.Tensor) -> torch.Tensor:
        """Smooth L1 on (f, k1..k4) in z-score space."""
        prediction = torch.cat([f_pred_z.reshape(-1, 1), k_pred_z], dim=1).float()
        target = torch.cat([f_true_z.reshape(-1, 1), k_true_z], dim=1).float()
        return F.smooth_l1_loss(prediction, target, beta=self.smooth_l1_beta)

    def forward(self, output: dict, f_true: torch.Tensor, k_true: torch.Tensor,
                model: nn.Module, principal_point: torch.Tensor = None) -> dict:
        """
        output:  model(images), z-scores {"f": (B, 1), "k": (B, 4)}
        f_true:  (B,) or (B, 1) ground truth focal length in pixels
        k_true:  (B, 4) ground truth k1..k4
        model:   provides normalize_labels / denormalize_labels (label stats buffers)
        returns {"loss", "grid_loss", "parameter_loss"}
        """
        f_true = f_true.reshape(-1, 1)
        f_pred, k_pred = model.denormalize_labels(output["f"], output["k"])
        f_true_z, k_true_z = model.normalize_labels(f_true, k_true)

        grid = self.grid_loss(f_pred, k_pred, f_true, k_true, principal_point)
        parameter = self.parameter_loss(output["f"], output["k"], f_true_z, k_true_z)
        total = grid + self.parameter_weight * parameter
        return {"loss": total, "grid_loss": grid.detach(), "parameter_loss": parameter.detach()}


# ===================================================================
import torch.nn as nn


class Wrapped(nn.Module):
    """Teammate model -> one (B, 5) z-score tensor in this kernel's order [k1, k2, k3, k4, f].
    Input already in [0, 1]: the teammate model applies the backbone normalization itself."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        o = self.net(x)
        return torch.cat([o["k"], o["f"]], dim=1)


net = KannalaBrandtMobileViTv2(backbone_name=CONFIG["model_name"], pretrained=True)   # 0.75 backbone
net.set_label_stats(stats["fx"]["mean"], stats["fx"]["std"],
                    [stats[c]["mean"] for c in ("k1", "k2", "k3", "k4")],
                    [stats[c]["std"] for c in ("k1", "k2", "k3", "k4")])          # train-split statistics
# ---------------------------------------------------------------- ablation switches
class MlpOnlyBlock(nn.Module):
    """MobileViTv2 LinearTransformerBlock without its self-attention branch: x + MLP(norm(x)).
    Keeps the pretrained norm2 / mlp weights under the same names (as MobileViTv2-0.75 run_6)."""
    def __init__(self, blk):
        super().__init__()
        self.norm2, self.mlp, self.drop_path2 = blk.norm2, blk.mlp, blk.drop_path2

    def forward(self, x, x_prev=None):
        return x + self.drop_path2(self.mlp(self.norm2(x)))


def remove_attention(m):
    blocks = [(n, b) for n, b in m.named_modules() if type(b).__name__ == "LinearTransformerBlock"]
    for n, b in blocks:
        parent, _, child = n.rpartition(".")
        setattr(m.get_submodule(parent) if parent else m, child, MlpOnlyBlock(b))
    return len(blocks)


class MeanPooling(nn.Module):
    """Replaces AttentionPooling: the mean of the tokens, the same vector for the f and the k head."""
    def __init__(self, num_queries: int = 2):
        super().__init__()
        self.num_queries = num_queries

    def forward(self, tokens, return_attn: bool = False):
        z = tokens.mean(dim=1, keepdim=True).expand(-1, self.num_queries, -1)    # (B, Q, D)
        return (z, None) if return_attn else z


if CONFIG["no_attention"]:
    n_before = sum(p.numel() for p in net.parameters())
    n_blocks = remove_attention(net.backbone)
    assert n_blocks > 0, "no LinearTransformerBlock found: no_attention only applies to MobileViTv2"
    net.head.pool = MeanPooling(2)
    print(f"no attention: {n_blocks} backbone blocks MLP-only + mean pooling head | "
          f"{n_before / 1e6:.3f}M -> {sum(p.numel() for p in net.parameters()) / 1e6:.3f}M params", flush=True)
print("loss:", "baseline (grid px / 10 + 0.3 x Smooth L1)" if CONFIG["baseline_loss"]
      else "teammate (L1 grid in [0, 1] + 0.2 x Smooth L1)", flush=True)
# zero-start output layers: the model begins by predicting the mean lens (z = 0), as in the earlier runs
for lin in [m for m in net.head.modules() if isinstance(m, nn.Linear) and m.out_features in (1, 4, 5)]:
    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
model = Wrapped(net).to(DEVICE)
cfg = net.backbone.pretrained_cfg
IMG_MEAN = torch.zeros(1, 3, 1, 1, device=DEVICE)      # normalization happens inside the teammate model
IMG_STD = torch.ones(1, 3, 1, 1, device=DEVICE)
N_PARAMS = sum(p.numel() for p in model.parameters())
head_ids = {id(p) for p in net.head.parameters()}
KB_LOSS = KannalaBrandtLoss(image_size=(640, 640)).to(DEVICE)
print(f"model {CONFIG['model_name']}: {N_PARAMS / 1e6:.3f}M params | pretrained mean/std {cfg['mean']} {cfg['std']}",
      flush=True)


def macs(m):
    from torch.utils.flop_counter import FlopCounterMode
    m.eval()
    flags = [q.requires_grad for q in m.parameters()]
    for q in m.parameters():  # module tracker fails on attention-pooling params otherwise
        q.requires_grad_(False)
    try:
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(torch.zeros(1, 3, CONFIG["img_size"], CONFIG["img_size"], device=DEVICE))
        n = fc.get_total_flops() / 2
    except Exception as e:
        print("MAC count failed:", repr(e), flush=True)
        n = float("nan")
    finally:
        for q, f in zip(m.parameters(), flags):
            q.requires_grad_(f)
    return n


GMACS = macs(model) / 1e9
print(f"{GMACS:.3f} GMAC at {CONFIG['img_size']}", flush=True)


# ---------------------------------------------------------------- loss: Kannala-Brandt + 32 x 32 ray grid
N_THETA, N_PHI = 32, 32
R_LIM, THETA_CAP, PIX_SCALE, HUBER_W = 320.0, 1.75, 10.0, 0.3


def kb_radius(theta, k):
    """Kannala-Brandt: theta (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8), t = theta; k (B, 4)."""
    t2 = theta * theta
    k1, k2, k3, k4 = (k[:, i].view(-1, *([1] * (theta.dim() - 1))) for i in range(4))
    return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


@torch.no_grad()
def theta_limit(p, n=256):
    """Per sample: largest theta where the TRUE lens still rises and stays inside R_LIM pixels."""
    t = torch.linspace(0, THETA_CAP, n, device=p.device).expand(p.shape[0], n)
    r = kb_radius(t, p[:, :4]) * p[:, 4:5]
    rising = torch.cat([torch.ones_like(r[:, :1], dtype=torch.bool), r[:, 1:] > r[:, :-1]], 1)
    ok = torch.cumprod(rising.int(), 1).bool() & (r <= R_LIM)
    return t[torch.arange(len(t)), ok.int().cumsum(1).argmax(1)].clamp_min(THETA_CAP / n)


def grid_px(p_pred, p_true):
    """p (B, 5) = [k1..k4, f] real units -> mean pixel distance over the 32 x 32 ray grid, per sample."""
    p_pred, p_true = p_pred.float(), p_true.float()
    i = (torch.arange(N_THETA, device=p_true.device, dtype=torch.float32) + 0.5) / N_THETA
    theta = (theta_limit(p_true).view(-1, 1) * i.view(1, -1)).unsqueeze(-1)            # (B, 32, 1)
    phi = (torch.arange(N_PHI, device=p_true.device, dtype=torch.float32) * (2 * math.pi / N_PHI)).view(1, 1, -1)
    rp = kb_radius(theta, p_pred[:, :4]) * p_pred[:, 4].view(-1, 1, 1)                 # centre is the same for
    rt = kb_radius(theta, p_true[:, :4]) * p_true[:, 4].view(-1, 1, 1)                 # both, so the pixel
    d = (rp - rt).expand(-1, -1, N_PHI)                                                # distance is |rp - rt|
    return torch.sqrt(d * d + 1e-6).mean(dim=(1, 2))


def kb_terms(pred_z, y_real):
    """Teammate loss terms: grid (L1, [0, 1] coordinates) and 0.2 x smooth L1 on z-scores.
    With CONFIG["baseline_loss"]: run_5 terms, grid px / 10 and 0.3 x smooth L1 on the 5 z-scores."""
    pred_z = pred_z.float()
    true_z = (y_real - MEAN5) / STD5
    p = pred_z * STD5 + MEAN5
    if CONFIG["baseline_loss"]:
        return grid_px(p, y_real).mean() / PIX_SCALE, HUBER_W * F.smooth_l1_loss(pred_z, true_z)
    grid = KB_LOSS.grid_loss(p[:, 4], p[:, :4], y_real[:, 4], y_real[:, :4])
    param = KB_LOSS.parameter_loss(pred_z[:, 4], pred_z[:, :4], true_z[:, 4], true_z[:, :4])
    return grid, KB_LOSS.parameter_weight * param


def loss_fn(pred_z, y_real):
    grid, param = kb_terms(pred_z, y_real)
    with torch.no_grad():
        px = grid_px(pred_z.float() * STD5 + MEAN5, y_real).mean()
    return grid + param, px, grid.detach()


# ---------------------------------------------------------------- batches + GPU augmentation
def to_input(xb_u8, train):
    x = xb_u8.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if train:
        B = x.shape[0]
        u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=DEVICE).uniform_(lo, hi)
        x = x * u(0.7, 1.3)                                                            # brightness
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * u(0.7, 1.3) + m                                                  # contrast
        g = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = g + (x - g) * u(0.7, 1.3)                                                  # saturation
        gray = torch.rand(B, 1, 1, 1, device=DEVICE) < 0.05
        x = torch.where(gray, g.expand_as(x), x)                                       # grayscale 5%
        blur = torch.rand(B, device=DEVICE) < 0.3
        if blur.any():                                                                 # Gaussian blur 30%
            s = float(np.random.uniform(0.1, 2.0))
            k = torch.arange(5, device=DEVICE, dtype=torch.float32) - 2
            k = torch.exp(-k * k / (2 * s * s)); k = (k / k.sum())
            kk = (k[:, None] * k[None, :]).expand(3, 1, 5, 5)
            x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="reflect"), kk, groups=3)
        x = x.clamp(0, 1)
    return (x - IMG_MEAN) / IMG_STD


def batches(split, train):
    """Yields (uint8 batch, labels) with one batch prepared ahead in a thread."""
    X, n = DATA[split][0], len(DATA[split][0])
    idx = np.random.permutation(n) if train else np.arange(n)
    stop = n - n % CONFIG["batch"] if train else n
    q = queue.Queue(maxsize=3)

    def work():
        for i in range(0, stop, CONFIG["batch"]):
            j = idx[i:i + CONFIG["batch"]]
            q.put((torch.from_numpy(X[j]).pin_memory(), Y[split][j]))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


@torch.no_grad()
def predict(m, split):
    m.eval(); out = []
    for xb, _ in batches(split, False):
        xin = to_input(xb, False)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(m(xin).float())
    return torch.cat(out) * STD5 + MEAN5                                               # real units (N, 5)


@torch.no_grad()
def split_loss(p, y):
    """Loss of a whole split from its predictions in real units, split into the grid and the Huber term."""
    y = y.to(DEVICE)
    grid, huber = kb_terms((p - MEAN5) / STD5, y)
    return {"loss": float(grid + huber), "grid_term": float(grid), "huber_term": float(huber)}


def score(p, y):
    px = grid_px(p, y.to(DEVICE)).cpu()
    ae = (p.cpu() - y).abs()
    return {"grid_px": float(px.mean()), "grid_px_median": float(px.median()),
            "mae": {c: float(ae[:, i].mean()) for i, c in enumerate(["k1", "k2", "k3", "k4", "f"])}}, px


# ---------------------------------------------------------------- train
groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "base_lr": CONFIG["lr"]},
          {"params": [p for p in model.parameters() if id(p) in head_ids], "base_lr": CONFIG["lr_head"]}]
opt = torch.optim.AdamW(groups, lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
scaler = torch.amp.GradScaler("cuda")
steps_per_epoch = len(DATA["train"][0]) // CONFIG["batch"]
total, warm = steps_per_epoch * CONFIG["epochs"], steps_per_epoch * CONFIG["warmup_epochs"]


def lr_factor(step):
    if step < warm:
        return step / max(1, warm)
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def save(path, epoch, val_px):
    torch.save({"model": model.state_dict(), "epoch": epoch, "val_grid_px": val_px, "config": CONFIG,
                "model_name": CONFIG["model_name"], "model_class": "KannalaBrandtMobileViTv2", "outputs": ["k1", "k2", "k3", "k4", "f"],
                "mean5": MEAN5.cpu(), "std5": STD5.cpu(), "pretrained_cfg": dict(cfg)}, path)


best, best_ep, bad, step, hist, ep_times, stop_reason = float("inf"), 0, 0, 0, [], [], "all epochs"
print(f"training starts at {hours():.2f} h", flush=True)
for epoch in range(1, CONFIG["epochs"] + 1):
    if ep_times and hours() + 1.15 * max(ep_times[-3:]) / 3600 > CONFIG["train_stop_h"]:
        stop_reason = f"time limit before epoch {epoch} ({hours():.2f} h)"; print("   ", stop_reason); break
    model.train(); t0 = time.time(); run, run_px, run_g, nb, cut = 0.0, 0.0, 0.0, 0, False
    for xb, yb in batches("train", True):
        if hours() > CONFIG["hard_stop_h"] - 0.1:
            cut = True; break
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_factor(step)
        xin = to_input(xb, True)                                                       # fp32 augmentation
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(xin)
        loss, px, gterm = loss_fn(out, yb.to(DEVICE))                                         # fp32 loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        run += loss.item(); run_px += px.item(); run_g += gterm.item(); nb += 1; step += 1
    p_val = predict(model, "val")
    vs, _ = score(p_val, Y["val"]); vl = split_loss(p_val, Y["val"])
    p_tr = predict(model, "train")                                                     # eval mode, no augmentation
    tl = split_loss(p_tr, Y["train"]); tr_px = float(grid_px(p_tr, Y["train"].to(DEVICE)).mean())
    del p_tr
    dt = time.time() - t0; ep_times.append(dt)
    hist.append({"epoch": epoch, "train_loss": run / max(nb, 1),
                 "train_grid_term": run_g / max(nb, 1),
                 "train_huber_term": (run - run_g) / max(nb, 1), "train_px": run_px / max(nb, 1),
                 "train_eval_loss": tl["loss"], "train_eval_px": tr_px,
                 "val_loss": vl["loss"], "val_grid_term": vl["grid_term"], "val_huber_term": vl["huber_term"],
                 "val_px": vs["grid_px"], "val_px_median": vs["grid_px_median"], "lr": opt.param_groups[0]["lr"],
                 "seconds": dt, "hours": hours()})
    pd.DataFrame(hist).to_csv(WORK / "history.csv", index=False)
    save(WORK / "last.pt", epoch, vs["grid_px"])
    flag = ""
    if vs["grid_px"] < best:
        best, best_ep, bad = vs["grid_px"], epoch, 0
        save(WORK / "best.pt", epoch, best); flag = " *"
    else:
        bad += 1
    print(f"[{epoch:03d}/{CONFIG['epochs']}] train loss {run / max(nb, 1):.4f} px {run_px / max(nb, 1):.3f} | "
          f"val loss {vl['loss']:.4f} | val px {vs['grid_px']:.3f} "
          f"(median {vs['grid_px_median']:.3f}) | {dt:.0f}s | {hours():.2f} h{flag}", flush=True)
    if cut:
        stop_reason = f"hard time limit inside epoch {epoch} ({hours():.2f} h)"; print("   ", stop_reason); break
    if bad >= CONFIG["patience"]:
        stop_reason = f"early stop at epoch {epoch} ({CONFIG['patience']} epochs without a better val px)"
        print("   ", stop_reason); break
train_h = hours()
print(f"best epoch {best_ep}, val px {best:.3f} | training ended at {train_h:.2f} h", flush=True)


# ---------------------------------------------------------------- test + files
model.load_state_dict(torch.load(WORK / "best.pt", map_location=DEVICE)["model"])
p_test = predict(model, "test")
ts, px_test = score(p_test, Y["test"]); ts["loss"] = split_loss(p_test, Y["test"])
print(f"TEST grid px mean {ts['grid_px']:.3f}, median {ts['grid_px_median']:.3f} | MAE {ts['mae']}", flush=True)

P = p_test.cpu().numpy(); T = Y["test"].numpy()
def eight(a):
    return np.column_stack([a[:, :4], a[:, 4], a[:, 4], np.full(len(a), CENTER), np.full(len(a), CENTER)])
pred_df = pd.DataFrame(np.hstack([eight(P), eight(T)]),
                       columns=[f"pred_{c}" for c in LABEL8] + [f"true_{c}" for c in LABEL8])
pred_df.insert(0, "filename", DATA["test"][1]["filename"].values)
pred_df["grid_px"] = px_test.numpy()
pred_df.to_csv(WORK / "predictions_test.csv", index=False)

# latency, batch 1, T4
model.eval(); x1 = torch.zeros(1, 3, CONFIG["img_size"], CONFIG["img_size"], device=DEVICE)
lat = {}
with torch.no_grad():
    for name, amp in (("fp32", False), ("fp16", True)):
        for _ in range(20):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp): model(x1)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(200):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp): model(x1)
        torch.cuda.synchronize(); lat[f"t4_{name}_ms"] = (time.time() - t0) / 200 * 1000

# figures (skipped if time is short)
if hours() < CONFIG["hard_stop_h"] - 0.1:
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train (running)"); ax[0].plot(h.epoch, h.train_eval_loss, label="train (eval)")
    ax[0].plot(h.epoch, h.val_loss, label="validation"); ax[0].legend()
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss")
    ax[1].plot(h.epoch, h.train_px, label="train"); ax[1].plot(h.epoch, h.val_px, label="validation")
    ax[1].axvline(best_ep, ls=":", c="gray"); ax[1].set(xlabel="epoch", ylabel="grid pixel error",
                                                       title=CONFIG["run_name"]); ax[1].legend()
    fig.tight_layout(); fig.savefig(WORK / "training_curves.png", dpi=120); plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.3))
    for i, c in enumerate(["k1", "k2", "k3", "k4", "f"]):
        axes[i].scatter(T[:, i], P[:, i], s=3, alpha=0.3)
        lo, hi = min(T[:, i].min(), P[:, i].min()), max(T[:, i].max(), P[:, i].max())
        axes[i].plot([lo, hi], [lo, hi], "r--", lw=1); axes[i].set(title=f"{c} (MAE {ts['mae'][c]:.4g})",
                                                                   xlabel="true", ylabel="predicted")
    fig.tight_layout(); fig.savefig(WORK / "pred_vs_true.png", dpi=110); plt.close(fig)

    def straighten(bgr, p5):
        K = np.array([[p5[4], 0, CENTER], [0, p5[4], CENTER], [0, 0, 1]], np.float64)
        D = np.array(p5[:4], np.float64).reshape(4, 1)
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K, (640, 640), cv2.CV_16SC2)  # f_new = f
        return cv2.remap(bgr, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    _, src, files = DATA["test"][1:]
    pick = np.random.default_rng(0).choice(len(files), 4, replace=False)
    fig, axes = plt.subplots(4, 3, figsize=(12, 16))
    for r, i in enumerate(pick):
        if src.endswith(".zip"):
            with zipfile.ZipFile(src) as zf:
                bgr = cv2.imdecode(np.frombuffer(zf.read(files[i]), np.uint8), cv2.IMREAD_COLOR)
        else:
            bgr = cv2.imread(str(Path(src) / files[i]))
        for c, (im, title) in enumerate([(bgr, "input fisheye"), (straighten(bgr, P[i]), "undistorted, predicted"),
                                         (straighten(bgr, T[i]), "undistorted, true")]):
            axes[r, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axes[r, c].axis("off")
            axes[r, c].set_title(f"{title}" + (f" ({px_test[i]:.2f} px)" if c == 1 else ""))
    fig.tight_layout(); fig.savefig(WORK / "undistort_samples.png", dpi=100); plt.close(fig)

json.dump({"run_name": CONFIG["run_name"], "model": CONFIG["model_name"], "params": N_PARAMS,
           "gmac": GMACS, "img_size": CONFIG["img_size"], "outputs": ["k1", "k2", "k3", "k4", "f"],
           "best_epoch": best_ep, "epochs_run": len(hist), "stop_reason": stop_reason,
           "best_val_grid_px": best, "test": ts, "latency": lat, "train_hours": train_h,
           "total_hours": hours(), "smoke": SMOKE, "config": CONFIG}, open(WORK / "metrics.json", "w"), indent=2)
print(f"done at {hours():.2f} h | files: {sorted(p.name for p in WORK.iterdir())}", flush=True)
