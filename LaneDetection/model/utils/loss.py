import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.special import comb as n_over_k


def _dist_ready():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _world_size():
    return torch.distributed.get_world_size() if _dist_ready() else 1


class BezierSampler(nn.Module):
    """Lấy N điểm trên đường Bézier bằng ma trận Bernstein cố định.

    control_points ... x 4 x 2  →  ... x N x 2
    """

    def __init__(self, order=3, num_sample_points=100):
        super().__init__()
        self.num_control_points = order + 1
        self.num_sample_points = num_sample_points
        t = torch.linspace(0, 1, num_sample_points, dtype=torch.float64).tolist()
        c = [[t_ ** k * (1 - t_) ** (order - k) * n_over_k(order, k)
              for k in range(self.num_control_points)] for t_ in t]
        self.register_buffer('bernstein_matrix', torch.tensor(c, dtype=torch.float32))

    def get_sample_points(self, control_points):
        if control_points.numel() == 0:
            # giữ đúng shape (0 x N x 2) để torch.cat với ảnh có làn không lỗi
            # — bản upstream trả thẳng control_points nên vỡ khi batch lẫn ảnh 0 làn
            return control_points.new_zeros(
                (*control_points.shape[:-2], self.num_sample_points, 2))
        return self.bernstein_matrix.to(control_points.device).matmul(control_points)


def get_valid_points(points):
    """Mask các điểm nằm hẳn trong khung ảnh (toạ độ đã chuẩn hoá về (0,1))."""
    if points.numel() == 0:
        return torch.tensor([1], dtype=torch.bool, device=points.device)
    return ((points[..., 0] > 0) & (points[..., 0] < 1) &
            (points[..., 1] > 0) & (points[..., 1] < 1))


@torch.no_grad()
def cubic_bezier_curve_segment(control_points, sample_points):
    """Cắt Bézier bậc 3 về đúng đoạn [t0, t1] nằm trong ảnh (De Casteljau).

    control_points: B x 4 x 2, sample_points: B x N x 2
    Trả về control point mới mô tả riêng phần nhìn thấy được.
    """
    if control_points.numel() == 0 or sample_points.numel() == 0:
        return control_points
    B, N = sample_points.shape[:-1]
    valid = get_valid_points(sample_points)                       # B x N
    t = torch.linspace(0.0, 1.0, steps=N, dtype=sample_points.dtype,
                       device=sample_points.device)
    aran = torch.arange(N, device=valid.device)
    t0 = t[(valid + aran.flip([0]) * valid).max(dim=-1).indices]   # điểm valid đầu
    t1 = t[(valid + aran * valid).max(dim=-1).indices]             # điểm valid cuối

    u0, u1 = 1 - t0, 1 - t1
    tm = [torch.stack([u0 ** (3 - i) * u1 ** i for i in range(4)], dim=-1),
          torch.stack([3 * t0 * u0 ** 2,
                       2 * t0 * u0 * u1 + u0 ** 2 * t1,
                       t0 * u1 ** 2 + 2 * u0 * u1 * t1,
                       3 * t1 * u1 ** 2], dim=-1),
          torch.stack([3 * t0 ** 2 * u0,
                       t0 ** 2 * u1 + 2 * t0 * t1 * u0,
                       2 * t0 * t1 * u1 + t1 ** 2 * u0,
                       3 * t1 ** 2 * u1], dim=-1),
          torch.stack([t0 ** (3 - i) * t1 ** i for i in range(4)], dim=-1)]
    transform = torch.stack(tm, dim=-2).transpose(-2, -1)          # B x 4 x 4
    transform = transform.unsqueeze(1).expand(B, 2, 4, 4)
    res = transform.matmul(control_points.permute(0, 2, 1).unsqueeze(-1))
    return res.squeeze(-1).permute(0, 2, 1)


class HungarianMatcher(nn.Module):
    """Ghép 1-1 giữa Q proposal và G ground truth trong cả batch.

    scipy chỉ biết minimize nên ma trận chi phí bị đổi dấu trước khi đưa vào
    linear_sum_assignment.
    """

    def __init__(self, alpha=0.8, bezier_order=3, num_sample_points=100, k=9):
        super().__init__()
        self.k = k
        self.alpha = alpha
        self.num_sample_points = num_sample_points
        self.bezier_sampler = BezierSampler(bezier_order, num_sample_points)

    @torch.no_grad()
    def forward(self, outputs, targets):
        B, Q = outputs['logits'].shape
        tgt_cps = torch.cat([t['keypoints'] for t in targets], dim=0)       # G x 4 x 2
        tgt_pts = torch.cat([t['sample_points'] for t in targets], dim=0)   # G x N x 2

        # cắt GT về đoạn trong ảnh rồi resample
        tgt_cps = cubic_bezier_curve_segment(tgt_cps, tgt_pts)
        tgt_pts = self.bezier_sampler.get_sample_points(tgt_cps)

        G = tgt_cps.shape[0]
        out_prob = outputs['logits'].sigmoid()          # B x Q
        out_lane = outputs['curves']                    # B x Q x 4 x 2
        sizes = [t['keypoints'].shape[0] for t in targets]

        # 1) prior local maxima trên chuỗi Q proposal
        _, max_idx = F.max_pool1d(out_prob.unsqueeze(1), kernel_size=self.k,
                                  stride=1, padding=(self.k - 1) // 2,
                                  return_indices=True)
        max_idx = max_idx.squeeze(1)
        ar = torch.arange(Q, dtype=out_prob.dtype,
                          device=out_prob.device).unsqueeze(0).expand_as(max_idx)
        local_maxima = (max_idx == ar).flatten().unsqueeze(-1).expand(-1, G)  # BQ x G

        out_prob = out_prob.flatten()                   # BQ
        out_lane = out_lane.flatten(end_dim=1)          # BQ x 4 x 2

        # 2) chi phí phân loại ≈ objectness (bỏ hằng số 1 trong 1 - p)
        cost_label = out_prob.unsqueeze(-1).expand(-1, G)

        # 3) chi phí hình dạng: 1 - L1 trung bình trên N điểm sample
        cost_curve = 1 - torch.cdist(
            self.bezier_sampler.get_sample_points(out_lane).flatten(start_dim=-2),
            tgt_pts.flatten(start_dim=-2), p=1) / self.num_sample_points
        cost_curve = cost_curve.clamp(min=0, max=1)

        C = local_maxima * cost_label ** (1 - self.alpha) * cost_curve ** self.alpha
        C = -C.view(B, Q, -1).cpu()

        idx = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [(torch.as_tensor(i, dtype=torch.int64),
                 torch.as_tensor(j, dtype=torch.int64)) for i, j in idx]


class HungarianBezierLoss(nn.Module):
    """Loss đầy đủ của BézierLaneNet.

    Gọi:  loss, log = criterion(outputs, targets)
          outputs — đúng dict mà BezierYOLO26Net.forward trả về
          targets — list dài B, mỗi phần tử là dict của MỘT ảnh:
              'keypoints'         L x 4 x 2  control point Bézier, ĐÃ CHUẨN HOÁ [0,1]
              'sample_points'     L x N x 2  N=100 điểm sample của chính curve đó
              'segmentation_mask' H x W      0/1 float, 255 = void (chỉ cần khi
                                             model bật aux seg)
          L = số làn của ảnh đó, được phép bằng 0.

    Args:
        curve_weight/label_weight/seg_weight: trọng số 3 thành phần.
        alpha:      mũ trong cost matcher, 0.8 = nghiêng về hình dạng.
        k:          cửa sổ local-maxima lúc matching — nên bằng
                    local_maximum_window_size dùng lúc inference.
        weight:     (neg, pos) cho BCE phân loại → pos_weight = pos/neg.
        weight_seg: (neg, pos) cho BCE segmentation.
    """

    def __init__(self,
                 curve_weight=1.0,
                 label_weight=0.1,
                 seg_weight=0.75,
                 alpha=0.8,
                 num_sample_points=100,
                 bezier_order=3,
                 k=9,
                 weight=(0.4, 1.0),
                 weight_seg=(0.4, 1.0),
                 ignore_index=255,
                 reduction='mean'):
        super().__init__()
        assert reduction in ('mean', 'sum')
        self.curve_weight = curve_weight
        self.label_weight = label_weight
        self.seg_weight = seg_weight
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.bezier_sampler = BezierSampler(bezier_order, num_sample_points)
        self.matcher = HungarianMatcher(alpha, bezier_order, num_sample_points, k)
        self.register_buffer('pos_weight', torch.tensor(weight[1] / weight[0]))
        self.register_buffer('pos_weight_seg', torch.tensor(weight_seg[1] / weight_seg[0]))

    @staticmethod
    def _src_idx(indices):
        """[(pred_i, tgt_i), ...] → cặp index (batch, proposal) để slice B x Q."""
        b = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        q = torch.cat([src for (src, _) in indices])
        return b, q

    def forward(self, outputs, targets):
        curves = outputs['curves']
        target_labels = torch.zeros_like(outputs['logits'])
        total = sum(t['keypoints'].numel() for t in targets)

        if total > 0:
            indices = self.matcher(outputs, targets)
            idx = self._src_idx(indices)
            curves = curves[idx]                                   # M x 4 x 2

            tgt_cps = torch.cat([t['keypoints'][i]
                                 for t, (_, i) in zip(targets, indices)], dim=0)
            tgt_pts = torch.cat([t['sample_points'][i]
                                 for t, (_, i) in zip(targets, indices)], dim=0)
            tgt_cps = cubic_bezier_curve_segment(tgt_cps, tgt_pts)
            tgt_pts = self.bezier_sampler.get_sample_points(tgt_cps)
            target_labels[idx] = 1                                 # proposal khớp → nhãn 1
        else:
            # CULane có thể ra nguyên batch không làn nào → chỉ tính loss phân loại
            tgt_pts = torch.zeros(0, dtype=curves.dtype, device=curves.device)

        loss_curve = self.point_loss(self.bezier_sampler.get_sample_points(curves), tgt_pts)
        loss_label = self.classification_loss(outputs['logits'], target_labels)

        loss = self.label_weight * loss_label + self.curve_weight * loss_curve
        log = {'loss curve': loss_curve.detach(),
               'loss label': loss_label.detach(),
               'matched': target_labels.sum().detach(),
               'valid portion': get_valid_points(tgt_pts).float().mean()}

        # nhánh seg là tuỳ chọn — with_aux_seg=False thì outputs['segmentations'] là None
        if outputs.get('segmentations') is not None and self.seg_weight > 0:
            masks = torch.stack([t['segmentation_mask'] for t in targets])
            loss_seg = self.binary_seg_loss(outputs['segmentations'], masks)
            loss = loss + self.seg_weight * loss_seg
            log['loss seg'] = loss_seg.detach()

        log['training loss'] = loss.detach()
        return loss, log

    def point_loss(self, inputs, targets, valid_points=None):
        """L1 trên điểm sample. Mẫu số = tổng số điểm GT, all-reduce qua các
        rank DDP để mọi device chia cùng một số."""
        if targets.numel() == 0:
            targets = inputs.clone().detach()          # loss = 0 nhưng graph không đứt
        loss = F.l1_loss(inputs, targets, reduction='none')
        if valid_points is not None:
            loss = loss * valid_points.unsqueeze(-1)
            normalizer = valid_points.sum().float()
        else:
            normalizer = torch.as_tensor([targets.shape[0] * targets.shape[1]],
                                         dtype=inputs.dtype, device=inputs.device)
        if self.reduction == 'mean':
            if _dist_ready():
                torch.distributed.all_reduce(normalizer)
            normalizer = torch.clamp(normalizer / _world_size(), min=1).item()
            return loss.sum() / normalizer
        return loss.sum()

    def classification_loss(self, inputs, targets):
        # Chia lại cho pos_weight → trọng số hiệu dụng đúng bằng (0.4, 1.0):
        # BCE(pos_weight=w)/w  ≡  -[y·log s + (1/w)·(1-y)·log(1-s)]
        return F.binary_cross_entropy_with_logits(
            inputs, targets, pos_weight=self.pos_weight,
            reduction=self.reduction) / self.pos_weight

    def binary_seg_loss(self, inputs, targets):
        # inputs B x 1 x H/16 x W/16  →  upsample lên đúng cỡ mask
        inputs = F.interpolate(inputs, size=targets.shape[-2:],
                               mode='bilinear', align_corners=True).squeeze(1)
        valid = targets != self.ignore_index
        # torch.where thay cho targets[~valid] = 0 → không ghi đè batch của dataloader
        targets = torch.where(valid, targets, torch.zeros_like(targets)).float()
        loss = F.binary_cross_entropy_with_logits(
            inputs, targets, pos_weight=self.pos_weight_seg,
            reduction='none') / self.pos_weight_seg
        loss = loss * valid
        return loss.mean() if self.reduction == 'mean' else loss.sum()


@torch.no_grad()
def make_target(control_points, image_size, segmentation_mask=None,
                num_sample_points=100, device='cpu', _cache={}):
    """Dựng dict target cho MỘT ảnh từ control point ở TOẠ ĐỘ PIXEL.

    `bezier_fit.pkl` trong Labeling/ đang lưu cps theo pixel (vd 531.98, 289.96
    trên ảnh 1280x720) còn model xuất toạ độ chuẩn hoá [0,1] → phải chia cho
    (W, H) trước khi tính loss. Hàm này lo luôn phần đó và sample sẵn 100 điểm.

    control_points: L x 4 x 2 (numpy/tensor/list), image_size: (H, W)
    """
    H, W = image_size
    cps = torch.as_tensor(control_points, dtype=torch.float32, device=device).reshape(-1, 4, 2)
    cps = cps / torch.tensor([W, H], dtype=torch.float32, device=device)
    if num_sample_points not in _cache:
        _cache[num_sample_points] = BezierSampler(3, num_sample_points)
    sampler = _cache[num_sample_points].to(device)
    t = {'keypoints': cps, 'sample_points': sampler.get_sample_points(cps)}
    if segmentation_mask is not None:
        t['segmentation_mask'] = torch.as_tensor(segmentation_mask,
                                                 dtype=torch.float32, device=device)
    return t