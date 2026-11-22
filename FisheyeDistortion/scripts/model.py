#TinyViT

import os

import timm
import torch.nn as nn

# variant key -> timm model name. All are 224-input, in22k-distilled + in1k-finetuned.
VARIANTS = {
    "5m": "tiny_vit_5m_224.dist_in22k_ft_in1k",
    "11m": "tiny_vit_11m_224.dist_in22k_ft_in1k",
    "21m": "tiny_vit_21m_224.dist_in22k_ft_in1k",
    "resnet18": "resnet18.a1_in1k",
    "resnet18_grid": "resnet18_grid",
}

MODEL_NAME = os.environ.get("FISHEYE_MODEL", VARIANTS["21m"])
NUM_OUTPUTS = 8


def resolve_model_name(name: str) -> str:
    """Accepts a variant key ('5m') or a full timm name; returns the full timm name."""
    return VARIANTS.get(name, name)


def build_model(model_name: str = MODEL_NAME, pretrained: bool = True, **kw):
    """Returns (model, data_cfg). data_cfg holds input_size, mean, std.

    `tinycnn` routes to the ESP32-targeted conv-only net (scripts/model_tiny.py); extra kwargs
    (width, img_size, grid) go to it. Everything else is a timm backbone.
    """
    name = resolve_model_name(model_name)
    if name.startswith("tinycnn"):
        from model_tiny import build_tiny_model
        return build_tiny_model(pretrained=pretrained, **kw)
    if name == "resnet18_grid":
        return build_resnet18_grid(pretrained=pretrained, **kw)
    model = timm.create_model(name, pretrained=pretrained, num_classes=NUM_OUTPUTS)
    data_cfg = timm.data.resolve_model_data_config(model)
    return model, data_cfg


class GridHeadNet(nn.Module):
    """Backbone feature map -> coarse spatial grid -> FC, instead of global average pooling.

    Same reasoning as model_tiny.TinyCNN: GAP is translation-invariant, but `cx, cy` ARE a
    spatial position, so averaging the feature map over space throws away the very signal the
    optical centre needs. Keeping a `grid` x `grid` map lets position reach the FC layer. This
    variant exists to separate "ResNet-18 is a weak backbone here" from "GAP discards position".
    """

    def __init__(self, backbone, num_features, grid=4, num_outputs=NUM_OUTPUTS, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(num_features * grid * grid, num_outputs),
        )

    def forward(self, x):
        return self.head(self.pool(self.backbone(x)))


def build_resnet18_grid(pretrained: bool = True, grid: int = 4, **kw):
    """ResNet-18 with the grid head above. Mirrors build_model's (model, data_cfg) contract."""
    backbone = timm.create_model("resnet18.a1_in1k", pretrained=pretrained,
                                 num_classes=0, global_pool="")
    data_cfg = timm.data.resolve_model_data_config(backbone)
    return GridHeadNet(backbone, backbone.num_features, grid=grid), data_cfg
