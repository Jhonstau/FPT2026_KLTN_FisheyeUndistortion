"""Data pipeline cho lane detection dạng Bézier: augmentation + Dataset đọc từ zip.

Augmentation theo BézierLaneNet (arXiv 2203.02431, Appendix B.8): random affine
(rotation 10 độ, translation tối đa 50 px X / 20 px Y, scale tối đa 20%),
random horizontal flip và color jitter.

Toàn bộ hình học được áp *cùng một ma trận affine 2x3* cho ảnh (cv2.warpAffine)
và cho control points — vì affine trên control points tương đương affine trên
toàn bộ đường cong Bézier (paper Appendix C).
"""

import math
import zipfile

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ORIGINAL_SIZE = {"TuSimple": (720, 1280), "CULane": (590, 1640)}
LANE_WIDTH_PX = 30  # bề rộng line khi vẽ mask seg / khi tính IoU (paper §4.2)


def zip_member(dataset, raw_file, split):
    """Đường dẫn logic của ảnh -> entry thật bên trong zip."""
    if dataset == "TuSimple":
        sub = "train_set" if split == "train" else "test_set"
        return f"TUSimple/{sub}/{raw_file.lstrip('/')}"
    rel = raw_file.lstrip("/")
    return f"CULane/{rel.split('/')[0]}/{rel}"  # thư mục gốc bị lồng 2 lần


def bernstein_matrix(num_points, order=3):
    """Ma trận Bernstein (num_points, order+1) — sample Bézier bằng 1 phép nhân."""
    t = np.linspace(0.0, 1.0, num_points, dtype=np.float64)
    return np.stack(
        [math.comb(order, i) * t**i * (1 - t) ** (order - i) for i in range(order + 1)],
        axis=-1,
    ).astype(np.float32)


class Resize:
    """Resize ảnh về (H, W) và scale control points tương ứng."""

    def __init__(self, size):
        self.h, self.w = size

    def __call__(self, img, lanes):
        h0, w0 = img.shape[:2]
        img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        if len(lanes):
            lanes = lanes * np.array([self.w / w0, self.h / h0], dtype=np.float32)
        return img, lanes


class RandomAffine:
    """Xoay / dịch / phóng ngẫu nhiên, áp đồng thời cho ảnh và control points.

    degrees: biên độ xoay (độ). translate: (tx, ty) tính bằng pixel.
    scale: biên độ zoom, 0.2 nghĩa là hệ số nằm trong [0.8, 1.2].
    """

    def __init__(self, degrees=10.0, translate=(50, 20), scale=0.2):
        self.degrees = degrees
        self.translate = translate
        self.scale = scale

    def __call__(self, img, lanes):
        h, w = img.shape[:2]
        angle = np.random.uniform(-self.degrees, self.degrees)
        zoom = np.random.uniform(1 - self.scale, 1 + self.scale)
        tx = np.random.uniform(-self.translate[0], self.translate[0])
        ty = np.random.uniform(-self.translate[1], self.translate[1])

        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, zoom)
        M[0, 2] += tx
        M[1, 2] += ty
        M = M.astype(np.float32)

        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if len(lanes):
            lanes = lanes @ M[:, :2].T + M[:, 2]
        return img, lanes


class RandomHorizontalFlip:
    """Lật ngang ảnh; control points đổi x -> W - 1 - x."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, lanes):
        if np.random.rand() >= self.p:
            return img, lanes
        w = img.shape[1]
        img = np.ascontiguousarray(img[:, ::-1])
        if len(lanes):
            lanes = lanes.copy()
            lanes[..., 0] = w - 1 - lanes[..., 0]
        return img, lanes


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, lanes):
        for t in self.transforms:
            img, lanes = t(img, lanes)
        return img, lanes


class BezierLaneDataset(Dataset):
    """Ảnh (đọc từ zip) + target cho HungarianBezierLoss.

    Mỗi item trả về (image, target, index) với target gồm:
      keypoints         : L x 4 x 2   control points, chuẩn hoá [0, 1]
      sample_points     : L x n x 2   điểm sample trên đường cong, chuẩn hoá
      segmentation_mask : H x W       mask nhị phân cho nhánh seg phụ trợ
    """

    def __init__(self, samples, zip_path, dataset, input_size, train,
                 num_sample_points=100, degrees=10.0, translate=(50, 20),
                 scale=0.2, flip_prob=0.5, jitter=(0.3, 0.3, 0.3, 0.1)):
        self.samples = samples
        self.zip_path = str(zip_path)
        self.dataset = dataset
        self.input_size = tuple(input_size)
        self.train = train
        self.bernstein = bernstein_matrix(num_sample_points)
        self._zf = None  # mở lười: ZipFile không pickle được sang worker

        geo = [Resize(input_size)]
        if train:
            geo += [RandomAffine(degrees, translate, scale),
                    RandomHorizontalFlip(flip_prob)]
        self.geometric = Compose(geo)
        self.color_jitter = v2.ColorJitter(brightness=jitter[0], contrast=jitter[1],
                                           saturation=jitter[2], hue=jitter[3]) if train else None

        h0, w0 = ORIGINAL_SIZE[dataset]
        self.seg_width = max(1, round(LANE_WIDTH_PX * input_size[1] / w0))

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_zf"] = None  # handle zip không pickle được sang worker
        return state

    @property
    def zf(self):
        if self._zf is None:  # mỗi worker giữ handle riêng
            self._zf = zipfile.ZipFile(self.zip_path)
        return self._zf

    def read_image(self, sample):
        member = zip_member(self.dataset, sample["raw_file"], sample["split"])
        buf = np.frombuffer(self.zf.read(member), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # BGR
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def draw_segmentation(self, lanes_px):
        """Vẽ mask nhị phân từ các đường cong đã augment (nhãn cho nhánh seg)."""
        h, w = self.input_size
        mask = np.zeros((h, w), dtype=np.float32)
        for cps in lanes_px:
            pts = (self.bernstein @ cps).astype(np.int32)
            cv2.polylines(mask, [pts], isClosed=False, color=1.0,
                          thickness=self.seg_width)
        return mask

    def __getitem__(self, index):
        sample = self.samples[index]
        img = self.read_image(sample)
        lanes = np.asarray(sample["lanes"], dtype=np.float32).reshape(-1, 4, 2)

        img, lanes = self.geometric(img, lanes)
        h, w = self.input_size

        # Chuẩn hoá về [0, 1] rồi loại lane đã bị đẩy gần hết ra ngoài ảnh
        keypoints = lanes / np.array([w, h], dtype=np.float32) if len(lanes) else lanes
        sample_points = (self.bernstein @ keypoints) if len(keypoints) else keypoints.reshape(0, len(self.bernstein), 2)
        if len(keypoints):
            inside = ((sample_points > 0) & (sample_points < 1)).all(axis=-1)
            keep = inside.sum(axis=-1) >= 2
            keypoints, sample_points, lanes = keypoints[keep], sample_points[keep], lanes[keep]

        seg = self.draw_segmentation(lanes)

        img = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)  # uint8 CHW
        if self.color_jitter is not None:
            img = self.color_jitter(img)
        img = img.float().div_(255.0)
        img = (img - torch.from_numpy(IMAGENET_MEAN)[:, None, None]) / torch.from_numpy(IMAGENET_STD)[:, None, None]

        target = {
            "keypoints": torch.from_numpy(np.ascontiguousarray(keypoints, dtype=np.float32)),
            "sample_points": torch.from_numpy(np.ascontiguousarray(sample_points, dtype=np.float32)),
            "segmentation_mask": torch.from_numpy(seg),
        }
        return img, target, index


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch])
    targets = [b[1] for b in batch]
    indices = [b[2] for b in batch]
    return images, targets, indices


def worker_init_fn(worker_id):
    """Mỗi worker một seed numpy khác nhau (nếu không sẽ augment trùng nhau)."""
    np.random.seed(torch.initial_seed() % 2**31)


def denormalize(img):
    """Tensor CHW đã chuẩn hoá -> ảnh uint8 HWC để vẽ."""
    img = img.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
