# Our Model: MobileViTv2-0.75 with attention pooling (team model file, copied unchanged from the training script
# src/undistortion/train/train_OurModel.py), plus the ablation switches at the end of this file.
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


# ---------------------------------------------------------------- ablation switches
# The ablation runs (src/undistortion/train/train_OurModel_NoAttention*.py) set config["no_attention"]: the
# MobileViTv2 backbone loses the self-attention of its LinearTransformerBlocks (x + MLP(norm(x)) is kept) and the
# attention pooling becomes the mean of the 64 tokens. apply_ablation() rebuilds that shape before loading weights.
class MlpOnlyBlock(nn.Module):
    """MobileViTv2 LinearTransformerBlock without its self-attention branch: x + MLP(norm(x))."""
    def __init__(self, blk):
        super().__init__()
        self.norm2, self.mlp, self.drop_path2 = blk.norm2, blk.mlp, blk.drop_path2

    def forward(self, x, x_prev=None):
        return x + self.drop_path2(self.mlp(self.norm2(x)))


def remove_attention(m):
    """Replace every timm LinearTransformerBlock in m by an MlpOnlyBlock; returns how many were replaced."""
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


def apply_ablation(net, config: dict):
    """Give a freshly built KannalaBrandtMobileViTv2 the shape of an ablation checkpoint (config from the .pt)."""
    if config.get("no_attention"):
        remove_attention(net.backbone)
        net.head.pool = MeanPooling(2)
    return net
