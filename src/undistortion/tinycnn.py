"""TinyCNN after Ho-Lam and Nguyen, "TinyCNN: A 193K-Parameter Network for On-Device Plant Disease Detection, with a
Cross-Dataset Robustness Diagnosis", arXiv:2609.20290 (2026), Section 3.1 / Eq. 1:

    x -> Conv Stem -> DSConv Blocks -> GAP -> Dropout -> FC

Kept exactly as in the paper:
  stem      3x3 convolution 3 -> 64, stride 2, batch normalization, ReLU6
  block 1   depthwise-separable 64 -> 128, stride 2
  block 2   depthwise-separable 128 -> 256, stride 2
  block 3   depthwise-separable 256 -> 256, stride 2
  block 4   depthwise-separable 256 -> 256, stride 1
            (each block: depthwise 3x3 + batch normalization + ReLU6, pointwise 1x1 + batch normalization + ReLU6)
  adaptive global average pooling -> 256 values, dropout p = 0.2, linear layer
Not written in the paper, chosen so the parameter count matches its 193,190 exactly: convolutions without bias,
padding 1 on the 3x3 convolutions, the stride on the depthwise convolution (MobileNet convention).

Our only change: the classification head (linear 256 -> 38 classes, softmax) becomes a regression head:
after global average pooling, a dense layer 256 -> 128 with ReLU6 (the paper's activation), dropout p = 0.2, then
linear 128 -> num_outputs with no activation, predicting the z-scored lens parameters.
Default num_outputs = 5: k1, k2, k3, k4, f (fx = fy = f and cx = cy = 320 in every label of THE dataset).
Input: 224 x 224 RGB, ImageNet mean / standard deviation, trained from scratch (no pretrained weights).
"""
import torch
import torch.nn as nn

IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
OUT_COLS = ["k1", "k2", "k3", "k4", "f"]


def conv_bn_relu6(cin, cout, k, stride, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


class DSConv(nn.Module):
    """Depthwise-separable convolution: depthwise 3x3 (carries the stride) then pointwise 1x1."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.depthwise = conv_bn_relu6(cin, cin, 3, stride, groups=cin)
        self.pointwise = conv_bn_relu6(cin, cout, 1, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class TinyCNN(nn.Module):
    def __init__(self, num_outputs=len(OUT_COLS), dropout=0.2, hidden=128):
        super().__init__()
        self.stem = conv_bn_relu6(3, 64, 3, 2)          # 64 x 112 x 112
        self.blocks = nn.Sequential(
            DSConv(64, 128, 2),                           # 128 x 56 x 56
            DSConv(128, 256, 2),                          # 256 x 28 x 28
            DSConv(256, 256, 2),                          # 256 x 14 x 14
            DSConv(256, 256, 1),                          # 256 x 14 x 14
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        if hidden:                                        # ours: GAP -> dense -> ReLU6 -> dropout -> 5 outputs
            self.head = nn.Sequential(nn.Linear(256, hidden), nn.ReLU6(inplace=True), nn.Dropout(dropout),
                                      nn.Linear(hidden, num_outputs))
        else:                                             # paper: GAP -> dropout -> linear classifier
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, num_outputs))

    def forward(self, x):
        return self.head(self.pool(self.blocks(self.stem(x))).flatten(1))


if __name__ == "__main__":
    n = lambda m: sum(p.numel() for p in m.parameters())
    paper = TinyCNN(num_outputs=38, hidden=0)
    ours = TinyCNN()
    print(f"paper classifier (38 classes): {n(paper):,} parameters (paper states 193,190)")
    print(f"regression head (dense 128, {len(OUT_COLS)} outputs): {n(ours):,} parameters,",
          "output", tuple(ours(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)).shape))
