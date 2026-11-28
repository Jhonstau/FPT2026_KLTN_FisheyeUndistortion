import torch
import numpy as np
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d as _tv_deform_conv2d

from .lane_pruning import Lane_Pruning
from .curve_utils import BezierCurve


class BezierBaseNet(torch.nn.Module):
    def __init__(self, thresh=0.5, local_maximum_window_size=9):
        super().__init__()
        self.thresh = thresh
        self.local_maximum_window_size = local_maximum_window_size

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    @staticmethod
    def bezier_to_coordinates(control_points, existence, resize_shape, dataset, bezier_curve, ppl=56, gap=10):
        # control_points: L x N x 2
        H, W = resize_shape
        cps_of_lanes = []
        for flag, cp in zip(existence, control_points):
            if flag:
                cps_of_lanes.append(cp.tolist())
        coordinates = []
        for cps_of_lane in cps_of_lanes:
            bezier_curve.assign_control_points(cps_of_lane)
            if dataset == 'tusimple':
                # Find x for TuSimple's fixed y eval positions (suboptimal)
                bezier_threshold = 5.0 / H
                h_samples = np.array([1.0 - (ppl - i) * gap / H for i in range(ppl)], dtype=np.float32)
                sampled_points = bezier_curve.quick_sample_point(image_size=None)
                temp = []
                dis = np.abs(np.expand_dims(h_samples, -1) - sampled_points[:, 1])
                idx = np.argmin(dis, axis=-1)
                for i in range(ppl):
                    h = H - (ppl - i) * gap
                    if dis[i][idx[i]] > bezier_threshold or sampled_points[idx[i]][0] > 1 or sampled_points[idx[i]][0] < 0:
                        temp.append([-2, h])
                    else:
                        temp.append([sampled_points[idx[i]][0] * W, h])
                coordinates.append(temp)
            elif dataset in ['culane', 'llamas']:
                temp = bezier_curve.quick_sample_point(image_size=None)
                temp[:, 0] = temp[:, 0] * W
                temp[:, 1] = temp[:, 1] * H
                coordinates.append(temp.tolist())
            else:
                raise ValueError

        return coordinates

    @torch.no_grad()
    def inference(self, inputs, input_sizes, gap, ppl, dataset, max_lane=0, forward=True, return_cps=False, n=50):
        outputs = self.forward(inputs) if forward else inputs  # Support no forwarding inside this function
        existence_conf = outputs['logits'].sigmoid()
        existence = existence_conf > self.thresh

        # Test local maxima
        if self.local_maximum_window_size > 0:
            _, max_indices = torch.nn.functional.max_pool1d(existence_conf.unsqueeze(1),
                                                            kernel_size=self.local_maximum_window_size, stride=1,
                                                            padding=(self.local_maximum_window_size - 1) // 2,
                                                            return_indices=True)
            max_indices = max_indices.squeeze(1)  # B x Q
            indices = torch.arange(0, existence_conf.shape[1],
                                   dtype=existence_conf.dtype,
                                   device=existence_conf.device).unsqueeze(0).expand_as(max_indices)
            local_maxima = max_indices == indices
            existence *= local_maxima

        control_points = outputs['curves']
        if max_lane != 0:  # Lane max number prior for testing
            existence, _ = Lane_Pruning(existence, existence_conf, max_lane=max_lane)

        if return_cps:
            image_size = torch.tensor([input_sizes[1][1], input_sizes[1][0]],
                                      dtype=torch.float32, device=control_points.device)
            cps = control_points * image_size
            cps = [cps[i][existence[i]].cpu().numpy() for i in range(existence.shape[0])]

        existence = existence.cpu().numpy()
        control_points = control_points.cpu().numpy()
        H, _ = input_sizes[1]
        b = BezierCurve(order=3, num_sample_points=H if dataset == 'tusimple' else n)

        lane_coordinates = []
        for j in range(existence.shape[0]):
            lane_coordinates.append(self.bezier_to_coordinates(control_points=control_points[j], existence=existence[j],
                                                               resize_shape=input_sizes[1], dataset=dataset,
                                                               bezier_curve=b, gap=gap, ppl=ppl))
        if return_cps:
            return cps, lane_coordinates
        else:
            return lane_coordinates


# ---------------- khối cơ bản
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class ChannelResize(nn.Module):
    """1x1 conv hạ channel về branch_channels (RESAReducer trong repo gốc)."""

    def __init__(self, in_channels, reduce=256, bn_relu=True):
        super().__init__()
        self.bn_relu = bn_relu
        self.conv1 = nn.Conv2d(in_channels, reduce, 1, bias=False)
        if bn_relu:
            self.bn1 = nn.BatchNorm2d(reduce)

    def forward(self, x):
        x = self.conv1(x)
        if self.bn_relu:
            x = F.relu(self.bn1(x), inplace=True)
        return x


class DilatedBottleneck(nn.Module):
    """Bottleneck giãn nở kiểu YOLOF: expansion tuỳ ý, không downsample,
    ReLU ngay sau conv cuối."""

    def __init__(self, in_channels=256, mid_channels=64, dilation=1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1),
            nn.BatchNorm2d(mid_channels))
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm2d(mid_channels))
        self.conv3 = nn.Sequential(
            nn.Conv2d(mid_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.relu(self.conv3(out))
        return out + identity


# ------------------- Feature Flip Fusion
class DCNv2Ref(nn.Module):
    """Modulated deformable conv (DCNv2) với offset dự đoán từ một feature tham chiếu.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, deform_groups=1, bias=False):
        super().__init__()
        if _tv_deform_conv2d is None:
            raise ImportError('DCNv2Ref cần torchvision >= 0.12 (torchvision.ops.deform_conv2d)')
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)

        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size = kernel_size
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding
        self.dilation = (dilation, dilation) if isinstance(dilation, int) else dilation
        self.groups, self.deform_groups = groups, deform_groups

        kh, kw = kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, kh, kw))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

        # x và ref được concat → 2 * in_channels; output = 3 nhóm (offset_y, offset_x, mask)
        self.conv_offset = nn.Conv2d(in_channels * 2, deform_groups * 3 * kh * kw,
                                     kernel_size, stride=self.stride, padding=self.padding,
                                     dilation=self.dilation, bias=True)
        self.init_weights()

    def init_weights(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        # offset = 0, mask = sigmoid(0) = 0.5 → lúc khởi tạo hành xử như conv thường
        nn.init.zeros_(self.conv_offset.weight)
        nn.init.zeros_(self.conv_offset.bias)

    def forward(self, x, ref):
        out = self.conv_offset(torch.cat([x, ref], dim=1))
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset = torch.cat([o1, o2], dim=1)
        mask = torch.sigmoid(mask)
        return _tv_deform_conv2d(x, offset, self.weight, self.bias,
                                 stride=self.stride, padding=self.padding,
                                 dilation=self.dilation, mask=mask)


class FeatureFlipFusion(nn.Module):
    """Feature Flip Fusion (Sec. 3.3 của paper).

    mode:
        'dcn'   — dùng DCNv2Ref (đúng như paper)
        'plain' — Conv2d 3x3 thường, không align (nhẹ hơn, mất ~0.5 F1)
        'auto'  — 'dcn' nếu torchvision có deform_conv2d, không thì 'plain'
    """

    def __init__(self, channels=256, mode='auto'):
        super().__init__()
        if mode == 'auto':
            mode = 'dcn' if _tv_deform_conv2d is not None else 'plain'
        assert mode in ('dcn', 'plain')
        self.mode = mode

        self.proj1 = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels))
        if mode == 'dcn':
            self.proj2_conv = DCNv2Ref(channels, channels, kernel_size=3, padding=1)
        else:
            self.proj2_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.proj2_norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        flipped = x.flip(-1)                        # lật ngang
        x = self.proj1(x)
        if self.mode == 'dcn':
            flipped = self.proj2_conv(flipped, x)   # align theo nhánh gốc
        else:
            flipped = self.proj2_conv(flipped)
        flipped = self.proj2_norm(flipped)
        return F.relu(x + flipped, inplace=True)


# --------- các thành phần head
class SimpleSegHead(nn.Module):
    """Nhánh segmentation nhị phân phụ, dùng để ép backbone học feature làn ở
    giai đoạn train. Bị bỏ trong eval(profiling=True)."""

    def __init__(self, in_channels=256, mid_channels=64, num_classes=1):
        super().__init__()
        self.conv = ConvBNReLU(in_channels, mid_channels, kernel_size=3, padding=1)
        self.conv_out = nn.Conv2d(mid_channels, num_classes, 1, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.conv_out(self.conv(x))

class ColumnPool(nn.Module):
    """Gộp mỗi cột feature theo chiều cao → 1 lane proposal / cột.
    """
    def forward(self, x):
        return x.mean(dim=2)   # B x C x H' x W' → B x C x W'


class ConvProjection1D(nn.Module):
    """Vài lớp Conv1d dùng chung cho cả nhánh cls và reg (giống thân head FCOS)."""

    def __init__(self, num_layers=2, in_channels=256, bias=True, k=3):
        super().__init__()
        self.hidden_layers = nn.ModuleList(
            nn.Conv1d(in_channels, in_channels, k, bias=bias, padding=(k - 1) // 2)
            for _ in range(num_layers))
        self.hidden_norms = nn.ModuleList(
            nn.BatchNorm1d(in_channels) for _ in range(num_layers))

    def forward(self, x):
        for conv, norm in zip(self.hidden_layers, self.hidden_norms):
            x = F.relu(norm(conv(x)), inplace=True)
        return x


class BezierHead(nn.Module):
    """Head hoàn chỉnh của BézierLaneNet: nhận feature map stride-16 từ backbone
    bất kỳ, trả về đủ bộ output của BezierLaneNet.

    Args:
        in_channels:      channel của feature backbone đưa vào.
        branch_channels:  channel làm việc của head (paper dùng 256).
        num_regression_parameters: 8 = 4 control point × 2 (Bézier bậc 3).
        dilations:        dilation của các DilatedBottleneck; None/() = bỏ hẳn.
        dilated_mid_channels: channel thắt cổ chai.
        num_proj_layers / proj_kernel_size: cấu hình ConvProjection1D dùng chung.
        flip_fusion:      'auto' | 'dcn' | 'plain' | None (None = bỏ FFF).
        with_aux_seg:     bật nhánh seg phụ (chỉ ảnh hưởng lúc train).
        cls_prior_prob:   nếu set (vd 0.01) thì init bias cls theo prior kiểu
                          RetinaNet — không phải hành vi gốc, để None cho giống repo.

    Shapes (ảnh 288x800, stride 16 → Q = 50):
        logits         B x Q
        curves         B x Q x 4 x 2      (control point đã chuẩn hoá về [0, 1])
        segmentations  B x 1 x 18 x 50    (None khi tắt aux seg)
    """

    def __init__(self,
                 in_channels: int = 256,
                 branch_channels: int = 256,
                 num_regression_parameters: int = 8,
                 dilations: Optional[Sequence[int]] = (4, 8),
                 dilated_mid_channels: int = 64,
                 num_proj_layers: int = 2,
                 proj_kernel_size: int = 3,
                 proj_bias: bool = True,
                 flip_fusion: Optional[str] = 'auto',
                 with_aux_seg: bool = True,
                 aux_seg_mid_channels: int = 64,
                 aux_seg_classes: int = 1,
                 reducer_bn_relu: bool = True,
                 cls_prior_prob: Optional[float] = None):
        super().__init__()
        assert num_regression_parameters % 2 == 0, 'số tham số reg phải chẵn (x, y)'
        self.branch_channels = branch_channels
        self.num_regression_parameters = num_regression_parameters

        # 1) đưa về branch_channels (bỏ qua nếu đã khớp — tức reducer_cfg=None)
        self.reducer = (None if in_channels == branch_channels
                        else ChannelResize(in_channels, branch_channels, bn_relu=reducer_bn_relu))

        # 2) nhánh seg phụ — rẽ ngay sau reducer, TRƯỚC dilated blocks
        self.segmentation_head = (SimpleSegHead(branch_channels, aux_seg_mid_channels, aux_seg_classes)
                                  if with_aux_seg else None)

        # 3) mở rộng receptive field theo chiều ngang
        self.dilated_blocks = (
            nn.Sequential(*[DilatedBottleneck(branch_channels, dilated_mid_channels, d)
                            for d in dilations])
            if dilations else None)

        # 4) fuse với bản lật ngang  (tên 'simple_flip_2d' giữ theo weight cũ)
        self.simple_flip_2d = (FeatureFlipFusion(branch_channels, mode=flip_fusion)
                               if flip_fusion else None)

        # 5) 2D → 1D: mỗi cột là một lane proposal
        self.aggregator = ColumnPool()

        # 6) thân head dùng chung + 2 nhánh output
        self.regression_head = ConvProjection1D(num_proj_layers, branch_channels,
                                                bias=proj_bias, k=proj_kernel_size)
        self.proj_classification = nn.Conv1d(branch_channels, 1, 1, bias=True)
        self.proj_regression = nn.Conv1d(branch_channels, num_regression_parameters, 1, bias=True)

        if cls_prior_prob is not None:
            nn.init.constant_(self.proj_classification.bias,
                              -math.log((1 - cls_prior_prob) / cls_prior_prob))

    def forward(self, x):
        if isinstance(x, dict):             # backbone kiểu IntermediateLayerGetter
            x = x['out']
        if isinstance(x, (list, tuple)):    # backbone trả nhiều scale → lấy cái cuối
            x = x[-1]

        if self.reducer is not None:
            x = self.reducer(x)

        segmentations = self.segmentation_head(x) if self.segmentation_head is not None else None

        if self.dilated_blocks is not None:
            x = self.dilated_blocks(x)

        if self.simple_flip_2d is not None:
            # DCN không an toàn với fp16 → ép fp32 riêng cho đoạn này
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = self.simple_flip_2d(x.float())

        x = self.aggregator(x)                              # B x C x Q
        x = self.regression_head(x)                         # B x C x Q
        logits = self.proj_classification(x).squeeze(1)     # B x Q
        curves = self.proj_regression(x)                    # B x 8 x Q
        curves = curves.permute(0, 2, 1).reshape(
            curves.shape[0], -1, self.num_regression_parameters // 2, 2).contiguous()

        return {'logits': logits, 'curves': curves, 'segmentations': segmentations}

    def eval(self, profiling: bool = False):
        super().eval()
        if profiling:                       # bỏ nhánh phụ khi đo tốc độ / export
            self.segmentation_head = None
        return self


if "__main__" == __name__:
    head = BezierHead(in_channels=128, branch_channels=256).train()
    feat = torch.randn(2, 128, 18, 50)          # backbone stride-16 trên ảnh 288x800
    out = head(feat)
    print('flip fusion   :', head.simple_flip_2d.mode)
    print('logits        :', tuple(out['logits'].shape))          # (2, 50)
    print('curves        :', tuple(out['curves'].shape))          # (2, 50, 4, 2)
    print('segmentations :', tuple(out['segmentations'].shape))   # (2, 1, 18, 50)
    out['logits'].sum().backward()
    print('backward      : ok')
    print('params        : %.2f M' % (sum(p.numel() for p in head.parameters()) / 1e6))