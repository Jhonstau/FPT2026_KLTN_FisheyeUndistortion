#TinyCNN

import torch
import torch.nn as nn

NUM_OUTPUTS = 8
# base channel plan; scaled by `width`
BASE_CHANNELS = (24, 48, 96, 160, 256)


def _round8(c: int) -> int:
    """Keep channel counts multiples of 8 — int8 kernels are much happier that way."""
    return max(8, int(round(c / 8)) * 8)


def conv_bn_relu(cin, cout, stride=1, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def dw_sep(cin, cout, stride=1):
    """Depthwise 3x3 + pointwise 1x1, each BN+ReLU. The MobileNet-style workhorse block."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, 1, 0, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class TinyCNN(nn.Module):
    """Conv-only regressor -> 8 KB params. Input img_size x img_size RGB."""

    def __init__(self, num_outputs=NUM_OUTPUTS, width=1.0, img_size=128, grid=4, dropout=0.1):
        super().__init__()
        c1, c2, c3, c4, c5 = (_round8(c * width) for c in BASE_CHANNELS)

        self.features = nn.Sequential(
            conv_bn_relu(3, c1, stride=2),      # /2
            dw_sep(c1, c2, stride=2),           # /4
            dw_sep(c2, c2, stride=1),
            dw_sep(c2, c3, stride=2),           # /8
            dw_sep(c3, c3, stride=1),
            dw_sep(c3, c4, stride=2),           # /16
            dw_sep(c4, c4, stride=1),
            dw_sep(c4, c5, stride=2),           # /32
        )
        # Fix the head's spatial grid so the FC size is independent of img_size. Adaptive avg
        # pool to a >1 grid keeps coarse position (unlike GAP) and exports as a plain average
        # pool once img_size is fixed at build time.
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c5 * grid * grid, num_outputs),
        )
        self.img_size = img_size
        self.grid = grid

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_tiny_model(width=1.0, img_size=128, grid=4, pretrained=False, **kw):
    """Mirrors model.build_model's (model, data_cfg) contract so training code is shared.

    `pretrained` is accepted and ignored — there are no pretrained weights for this net, which is
    the main accuracy cost versus the in22k-distilled TinyViT backbones.
    """
    model = TinyCNN(width=width, img_size=img_size, grid=grid, **kw)
    data_cfg = {
        "input_size": (3, img_size, img_size),
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    }
    return model, data_cfg


if __name__ == "__main__":
    from fvcore.nn import FlopCountAnalysis

    print(f"{'width':>6} {'img':>5} {'params':>10} {'MMACs':>8} {'int8 MB':>9}")
    for width in (0.5, 0.75, 1.0, 1.5):
        for img in (96, 128, 160):
            m, _ = build_tiny_model(width=width, img_size=img)
            m.eval()
            p = sum(t.numel() for t in m.parameters())
            f = FlopCountAnalysis(m, torch.randn(1, 3, img, img))
            f.unsupported_ops_warnings(False); f.uncalled_modules_warnings(False)
            print(f"{width:>6} {img:>5} {p:>10,} {f.total()/1e6:>8.1f} {p/1e6:>9.2f}")
