"""
DINOv2 ViT-S/14 (with registers) -> attention pooling -> MLP -> 8 KB parameters.

Why this backbone (from the team's proposal): global self-attention in every block, positional
embeddings (fisheye bending depends on the distance from the centre, so position must survive to
the head), and self-supervised pretraining that keeps geometric structure instead of the
distortion invariance a classification backbone learns. Registers give cleaner attention maps.

Attention pooling instead of global average pooling: N_QUERIES learned queries cross-attend over all
tokens (class, registers, patches), so the head can weight the rim and curved edges; averaging
would throw the position away. Several queries keep it from locking onto a few strong tokens.

n_blocks = 12 is the full backbone (~21M with the head); 8 keeps the earlier, more geometric blocks.
Input side must be a multiple of 14 (224 = 16 x 14 patches).
"""

import timm
import torch
import torch.nn as nn

DINO_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"


class AttnPoolHead(nn.Module):
    def __init__(self, dim, n_out=8, n_queries=4, heads=6):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_queries, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(n_queries * dim, 512), nn.ReLU(inplace=True),
                                 nn.Linear(512, 256), nn.Linear(256, n_out))

    def forward(self, tokens):
        kv = self.norm(tokens)
        pooled, _ = self.attn(self.q.expand(tokens.shape[0], -1, -1), kv, kv, need_weights=False)
        return self.mlp(pooled.flatten(1))


class DinoRegressor(nn.Module):
    def __init__(self, n_blocks=12, img_size=224, pretrained=True, n_out=8, n_queries=4):
        super().__init__()
        self.backbone = timm.create_model(DINO_NAME, pretrained=pretrained, num_classes=0, img_size=img_size)
        self.backbone.blocks = self.backbone.blocks[:n_blocks]
        self.head = AttnPoolHead(self.backbone.embed_dim, n_out, n_queries)

    def forward(self, x):
        return self.head(self.backbone.forward_features(x))     # (B, 1 + 4 + patches, 384), normed


def build_dino(n_blocks=12, img_size=224, pretrained=True):
    """Mirrors model.build_model's (model, data_cfg) contract."""
    m = DinoRegressor(n_blocks, img_size, pretrained)
    cfg = timm.data.resolve_model_data_config(m.backbone)
    cfg["input_size"] = (3, img_size, img_size)
    return m, cfg
