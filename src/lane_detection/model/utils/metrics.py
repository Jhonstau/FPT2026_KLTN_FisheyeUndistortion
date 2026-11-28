import numpy as np
import cv2
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import splprep, splev
from .loss import BezierSampler

# --------------------------------- raster hoá làn
def interp_lane(points, n=5):
    """Nội suy spline để polyline dày điểm trước khi raster hoá.

    GT cho điểm thưa (CULane ~10px một điểm theo trục y); nối thẳng thì đoạn
    cong bị "gãy" và IoU tụt oan. n=5 là giá trị các bản re-implement chính
    thống (LaneATT / CLRNet) dùng để khớp evaluator C++ gốc.
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return points
    if len(points) < 4:                       # splprep cần đủ điểm cho k=3
        t = np.linspace(0, len(points) - 1, (len(points) - 1) * n + 1)
        return np.stack([np.interp(t, np.arange(len(points)), points[:, i])
                         for i in range(2)], axis=-1)
    tck, u = splprep([points[:, 0], points[:, 1]], s=0, t=n, k=min(3, len(points) - 1))
    u = np.linspace(0.0, 1.0, num=(len(u) - 1) * n + 1)
    return np.array(splev(u, tck)).T


def resolve_canvas(image_size, ref_height=None, lane_width=30):
    """(H, W) của ảnh → (canvas, width trên canvas, hệ số scale toạ độ).

    native     : canvas = chính ảnh, width giữ nguyên → dung sai tuyệt đối.
    normalized : canvas = scale đẳng hướng về ref_height, width GIỮ NGUYÊN trên
                 canvas ⇒ tương đương lane_width/s pixel trên ảnh gốc ⇒ dung sai
                 tỉ lệ thuận với kích thước ảnh.
    """
    H, W = image_size
    if ref_height is None:
        return (int(round(H)), int(round(W))), float(lane_width), 1.0
    s = float(ref_height) / float(H)
    return (int(round(H * s)), int(round(W * s))), float(lane_width), s


def _lane_masks(lanes, shape, width):
    """Raster hoá nhiều làn, nhưng chỉ trên bounding box CHUNG của chúng.

    Mọi pixel của mọi mask đều nằm trong bbox này nên giao/hợp không đổi —
    kết quả IoU bit-identical với việc vẽ trên cả ảnh, mà nhanh hơn 5-7x
    (quan trọng với ảnh 1440x2560 của CurveLanes).
    """
    if len(lanes) == 0:
        return []
    pts = np.concatenate([np.asarray(l, dtype=np.float64).reshape(-1, 2) for l in lanes])
    pad = int(width) // 2 + 2
    x0 = max(0, int(np.floor(pts[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - pad)
    x1 = min(shape[1], int(np.ceil(pts[:, 0].max())) + pad + 1)
    y1 = min(shape[0], int(np.ceil(pts[:, 1].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:                  # tất cả làn nằm ngoài khung ảnh
        return [np.zeros((1, 1), bool) for _ in lanes]

    off = np.array([x0, y0])
    masks = []
    for lane in lanes:
        img = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        # truncate rồi mới trừ offset — giống hệt bản gốc (int32 cắt về 0)
        p = np.asarray(lane, dtype=np.float64).astype(np.int32) - off
        for a, b in zip(p[:-1], p[1:]):
            cv2.line(img, tuple(a), tuple(b), color=255, thickness=int(round(width)))
        masks.append(img > 0)
    return masks


def lane_iou_matrix(preds, gts, shape, width=30):
    """Ma trận IoU |pred| x |gt| trên mask rời rạc."""
    masks = _lane_masks(list(preds) + list(gts), shape, width)
    p, g = masks[:len(preds)], masks[len(preds):]
    ious = np.zeros((len(p), len(g)), dtype=np.float64)
    for i, a in enumerate(p):
        for j, b in enumerate(g):
            u = np.count_nonzero(a | b)
            ious[i, j] = np.count_nonzero(a & b) / u if u else 0.0
    return ious


# --------------------------- TP / FP / FN
def lane_f1_counts(pred, gt, image_size, lane_width=30, iou_threshold=0.5,
                   ref_height=None, interp_n=5, return_iou=False):
    """TP / FP / FN cho MỘT ảnh, ở kích thước bất kỳ.

    pred, gt:    list các mảng K x 2 (toạ độ pixel trên ảnh gốc). K tuỳ ý,
                 không cần bằng nhau giữa các làn.
    image_size:  (H, W) của CHÍNH ảnh này.
    """
    if len(pred) == 0 or len(gt) == 0:
        out = (0, len(pred), len(gt))         # gt rỗng ("cross") → pred đều là FP
        return (out, np.zeros((len(pred), len(gt)))) if return_iou else out

    canvas, width, s = resolve_canvas(image_size, ref_height, lane_width)
    p = [interp_lane(np.asarray(l, dtype=np.float64) * s, interp_n) for l in pred]
    g = [interp_lane(np.asarray(l, dtype=np.float64) * s, interp_n) for l in gt]
    ious = lane_iou_matrix(p, g, canvas, width)
    row, col = linear_sum_assignment(1 - ious)     # Hungarian: minimize 1-IoU
    tp = int((ious[row, col] > iou_threshold).sum())
    out = (tp, len(pred) - tp, len(gt) - tp)
    return (out, ious) if return_iou else out


def culane_metric(pred, gt, width=30, iou_threshold=0.5,
                  img_shape=(590, 1640), interp_n=5):
    """Giữ chữ ký cũ cho tiện — chỉ là lane_f1_counts với preset CULane."""
    return lane_f1_counts(pred, gt, img_shape, width, iou_threshold, None, interp_n)



# -------------------------------- bộ tích luỹ
class LaneF1:
    """Cộng dồn TP/FP/FN qua cả tập test, mỗi ảnh một kích thước riêng.

    F1 tổng là micro-average: cộng TP/FP/FN của tất cả ảnh RỒI mới chia,
    không phải trung bình F1 từng ảnh/category.
    """

    # lane_width / iou_threshold của 'culane' là con số official.
    # Các preset còn lại là mặc định hợp lý, không phải chuẩn chính thức.
    PRESETS = {
        'culane':     dict(lane_width=30, iou_threshold=0.5, ref_height=None,
                           default_image_size=(590, 1640)),
        'tusimple':   dict(lane_width=30, iou_threshold=0.5, ref_height=None,
                           default_image_size=(720, 1280)),
        'curvelanes': dict(lane_width=30, iou_threshold=0.5, ref_height=590,
                           default_image_size=None),
        'normalized': dict(lane_width=30, iou_threshold=0.5, ref_height=590,
                           default_image_size=None),
    }

    def __init__(self, lane_width=30, iou_threshold=0.5, ref_height=None,
                 default_image_size=None, interp_n=5):
        self.lane_width = lane_width
        self.iou_threshold = iou_threshold
        self.ref_height = ref_height
        self.default_image_size = default_image_size    # dùng khi ảnh không kèm size
        self.interp_n = interp_n
        self.reset()

    @classmethod
    def from_dataset(cls, name, **overrides):
        cfg = dict(cls.PRESETS[name.lower()])
        cfg.update(overrides)
        return cls(**cfg)

    def reset(self):
        self.tp = self.fp = self.fn = 0
        self.per_cat = {}

    def update(self, pred, gt, image_size=None, category=None):
        size = image_size if image_size is not None else self.default_image_size
        if size is None:
            raise ValueError('ảnh này chưa có image_size (hoặc set default_image_size)')
        tp, fp, fn = lane_f1_counts(pred, gt, size, self.lane_width,
                                    self.iou_threshold, self.ref_height, self.interp_n)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        if category is not None:
            c = self.per_cat.setdefault(category, [0, 0, 0])
            c[0] += tp; c[1] += fp; c[2] += fn
        return tp, fp, fn

    def update_batch(self, preds, gts, image_sizes=None, categories=None):
        n = len(preds)
        sizes = image_sizes if image_sizes is not None else [None] * n
        cats = categories if categories is not None else [None] * n
        for p, g, s, c in zip(preds, gts, sizes, cats):
            self.update(p, g, s, c)

    @staticmethod
    def _prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    def compute(self):
        p, r, f = self._prf(self.tp, self.fp, self.fn)
        out = {'precision': p, 'recall': r, 'F1': f,
               'TP': self.tp, 'FP': self.fp, 'FN': self.fn}
        for cat, (tp, fp, fn) in sorted(self.per_cat.items()):
            out[f'F1/{cat}'] = self._prf(tp, fp, fn)[2]
        return out

    def __str__(self):
        m = self.compute()
        s = (f"F1 = {m['F1'] * 100:.2f}  |  P = {m['precision'] * 100:.2f}  "
             f"R = {m['recall'] * 100:.2f}  |  TP {m['TP']}  FP {m['FP']}  FN {m['FN']}")
        for k, v in m.items():
            if k.startswith('F1/'):
                s += f"\n    {k[3:]:<14s} {v * 100:6.2f}"
        return s



# --------------------- output của model → toạ độ làn
def lane_pruning(existence, existence_conf, max_lane):
    """Bỏ dần làn confidence thấp nhất cho tới khi mỗi ảnh còn ≤ max_lane.
    (Giống utils/lane_pruning.py — để đây cho cell tự chạy được.)"""
    while (existence.sum(dim=1) > max_lane).sum() > 0:
        idx = ((existence.sum(dim=1, keepdim=True) > max_lane).expand_as(existence) &
               (existence_conf == existence_conf.min(dim=1, keepdim=True).values))
        existence[idx] = 0
        existence_conf[idx] = 1.1        # để lần lặp sau không chọn lại
    return existence, existence_conf


@torch.no_grad()
def decode_lanes(outputs, image_sizes, thresh=0.95, local_maximum_window_size=9,
                 max_lane=4, num_sample_points=50, _cache={}):
    """dict output của model → list (dài B) các mảng L x N x 2 ở toạ độ pixel.

    image_sizes: (H, W) dùng chung, HOẶC list B phần tử (H, W) cho từng ảnh —
    cần thiết khi batch trộn nhiều độ phân giải (CurveLanes).

    Ba bước lọc y hệt BezierBaseNet.inference():
        confidence > thresh  →  giữ local maxima  →  cắt còn max_lane làn
    """
    logits, curves = outputs['logits'], outputs['curves']
    B = logits.shape[0]
    conf = logits.sigmoid()
    exist = conf > thresh

    k = local_maximum_window_size
    if k > 0:
        _, max_idx = F.max_pool1d(conf.unsqueeze(1), kernel_size=k, stride=1,
                                  padding=(k - 1) // 2, return_indices=True)
        max_idx = max_idx.squeeze(1)
        ar = torch.arange(conf.shape[1], device=conf.device).unsqueeze(0).expand_as(max_idx)
        exist = exist & (max_idx == ar)

    if max_lane:
        exist, _ = lane_pruning(exist, conf.clone(), max_lane)   # clone: đừng phá conf

    if num_sample_points not in _cache:
        _cache[num_sample_points] = BezierSampler(3, num_sample_points)
    sampler = _cache[num_sample_points].to(curves.device)
    pts = sampler.get_sample_points(curves).cpu().numpy()        # B x Q x N x 2, [0,1]
    exist = exist.cpu().numpy()

    if len(image_sizes) == 2 and np.isscalar(image_sizes[0]):    # một cỡ dùng chung
        image_sizes = [image_sizes] * B

    out = []
    for b in range(B):
        H, W = image_sizes[b]
        out.append(pts[b][exist[b]] * np.array([W, H], dtype=np.float32))
    return out


@torch.no_grad()
def evaluate(net, loader, metric='culane', image_size=None, thresh=0.95,
             local_maximum_window_size=9, max_lane=4, num_sample_points=50,
             device='cpu', verbose=True, **metric_kwargs):
    """Vòng lặp eval.

    loader yield: (images, gt_lanes[, image_sizes[, categories]])
        gt_lanes    list-of-list các mảng K x 2 ở toạ độ ảnh GỐC
        image_sizes list (H, W) từng ảnh — bỏ qua được nếu cả tập cùng cỡ
    metric: tên preset ('culane' | 'tusimple' | 'curvelanes' | 'normalized')
            hoặc một object LaneF1 dựng sẵn.
    """
    net.eval()
    ev = (LaneF1.from_dataset(metric, **metric_kwargs) if isinstance(metric, str)
          else metric)
    if image_size is not None:
        ev.default_image_size = image_size

    for i, batch in enumerate(loader):
        images, gt_lanes = batch[0], batch[1]
        sizes = batch[2] if len(batch) > 2 else None
        cats = batch[3] if len(batch) > 3 else None
        if sizes is None:
            if ev.default_image_size is None:
                raise ValueError('loader không trả image_sizes và metric không có '
                                 'default_image_size')
            sizes = [ev.default_image_size] * len(gt_lanes)
        preds = decode_lanes(net(images.to(device)), sizes, thresh,
                             local_maximum_window_size, max_lane, num_sample_points)
        ev.update_batch(preds, gt_lanes, sizes, cats)
        if verbose and (i + 1) % 50 == 0:
            print(f'  [{i + 1}] F1 = {ev.compute()["F1"] * 100:.2f}', flush=True)
    return ev