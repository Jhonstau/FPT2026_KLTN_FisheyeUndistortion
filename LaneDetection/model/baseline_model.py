import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights

try:
    from .utils.bezier_base import BezierHead
    from .utils.bezier_base import BezierBaseNet as _Base
except ImportError:                      # chạy trực tiếp file này → thêm thư mục gốc project vào path
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.utils.bezier_base import BezierHead
    from model.utils.bezier_base import BezierBaseNet as _Base


class ResNetBackbone(nn.Module):
    """ResNet cắt tại layer3 (stride 16) — đúng như BézierLaneNet (arXiv 2203.02431).

    Paper bỏ stage cuối (layer4) để giữ feature map stride 16 → 18 x 50 với ảnh 288x800,
    tức Q = 50 lane proposal. Không dùng dilation thay stride.

    Args:
        name:           'resnet18' (baseline paper) | 'resnet34'.
        pretrained:     True → weight ImageNet của torchvision.
        frozen_stages:  -1 = không đóng băng; 0 = stem; 1..3 = đến layer{i}.
        freeze_bn:      giữ BN của các stage đã đóng băng ở chế độ eval khi train.

    Attributes:
        out_channels:   256
        output_stride:  16
    """

    _builders = {
        'resnet18': (resnet18, ResNet18_Weights.IMAGENET1K_V1),
        'resnet34': (resnet34, ResNet34_Weights.IMAGENET1K_V1),
    }

    def __init__(self, name='resnet18', pretrained=True, frozen_stages=-1, freeze_bn=False):
        super().__init__()
        builder, weights = self._builders[name]
        net = builder(weights=weights if pretrained else None)

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1 = net.layer1
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        del net

        self.out_channels = 256
        self.output_stride = 16

        self.frozen_stages = frozen_stages
        self.freeze_bn = freeze_bn
        self._freeze()

    def _stages(self):
        return [self.stem, self.layer1, self.layer2, self.layer3]

    def _freeze(self):
        for i, m in enumerate(self._stages()):
            if i <= self.frozen_stages:
                for p in m.parameters():
                    p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_bn:      # BN của stage đóng băng phải ở lại eval
            for i, m in enumerate(self._stages()):
                if i <= self.frozen_stages:
                    m.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)            # B x 256 x H/16 x W/16


class BezierLaneNet(_Base):
    """Baseline BézierLaneNet với backbone ResNet-18 như paper.

    Cấu hình mặc định khớp resnet18_bezierlanenet của pytorch-auto-drive:
        backbone: ResNet-18 đến layer3, ImageNet pretrained
        reducer:  không có (256 → 256)
        dilated blocks: mid 64, dilations (4, 8)
        feature flip fusion: DCNv2
        head: ConvProjection_1D 2 lớp, k=3; aux seg head mid 64
        thresh 0.95, local maximum window 9
    """

    def __init__(self,
                 backbone_name='resnet18',
                 backbone_pretrained=True,
                 frozen_stages=-1,
                 freeze_bn=False,
                 thresh=0.95,
                 local_maximum_window_size=9,
                 **head_kwargs):
        super().__init__(thresh, local_maximum_window_size)
        self.backbone = ResNetBackbone(name=backbone_name,
                                       pretrained=backbone_pretrained,
                                       frozen_stages=frozen_stages,
                                       freeze_bn=freeze_bn)
        head_kwargs.setdefault('dilations', (4, 8))
        head_kwargs.setdefault('flip_fusion', 'dcn')
        self.head = BezierHead(in_channels=self.backbone.out_channels,
                               branch_channels=256, **head_kwargs)

    def forward(self, x):
        return self.head(self.backbone(x))

    def eval(self, profiling=False):
        nn.Module.eval(self)
        if profiling:
            self.head.segmentation_head = None
        return self


if "__main__" == __name__:
    net = BezierLaneNet(backbone_name='resnet18',
                        backbone_pretrained=False).train()   # đổi True để dùng weight ImageNet

    out = net(torch.randn(2, 3, 288, 800))
    print('logits        :', tuple(out['logits'].shape))          # (2, 50)
    print('curves        :', tuple(out['curves'].shape))          # (2, 50, 4, 2)
    print('segmentations :', tuple(out['segmentations'].shape))   # (2, 1, 18, 50)
    out['logits'].sum().backward()
    print('backward      : ok')

    n_bb = sum(p.numel() for p in net.backbone.parameters()) / 1e6
    n_hd = sum(p.numel() for p in net.head.parameters()) / 1e6
    print(f'params        : backbone {n_bb:.2f} M + head {n_hd:.2f} M = {n_bb + n_hd:.2f} M')
