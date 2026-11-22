import csv
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

try:
    from dataset.utils.bezier_dataset import denormalize
    from dataset.utils.multi_dataset import (
        MultiLaneDataset,
        collate_multi,
        parse_list,
        worker_init_fn,
    )
    from model.utils.loss import BezierSampler
    from model.utils.metrics import LaneF1, decode_lanes, lane_pruning
except ImportError:
    from dataset.utils.bezier_dataset import denormalize
    from dataset.utils.multi_dataset import (
        MultiLaneDataset,
        collate_multi,
        parse_list,
        worker_init_fn,
    )
    from model.utils.loss import BezierSampler
    from model.utils.metrics import LaneF1, decode_lanes, lane_pruning


ROOT = Path(__file__).resolve().parent.parent   # .../Lane Detection
RUN_DIR = ROOT / "runs" / "quick_train"

DATASET_DIR = ROOT / "dataset" if (ROOT / "dataset").exists() else ROOT / "Datasets"
ZIPS = {"TuSimple":   DATASET_DIR / "TuSimple.zip",
        "CULane":     DATASET_DIR / "CULane.zip",
        "CurveLanes": DATASET_DIR / "CurveLanes.zip"}

MAX_LANE = {"TuSimple": 5, "CULane": 4, "CurveLanes": 13}
PRESET = {"TuSimple": "tusimple", "CULane": "culane", "CurveLanes": "curvelanes"}

DATASET_ORDER = ("TuSimple", "CULane", "CurveLanes")
CLASS_COLORS = ["#4361ee", "#e76f51", "#e9c46a"]

try:
    from tqdm.auto import tqdm     
except ImportError:
    tqdm = None
    print("CẢNH BÁO: chưa cài tqdm (pip install tqdm) -> chạy không có thanh tiến trình")


def seed_everything(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def progress(it, desc="", total=None, leave=False, unit="batch"):
    """Bọc iterable bằng tqdm; không có tqdm thì trả lại chính nó, code vẫn chạy."""
    if tqdm is None:
        return it
    return tqdm(it, desc=desc, total=total, leave=leave, unit=unit, dynamic_ncols=True)


def tprint(msg=""):
    """In log mà không làm vỡ thanh tiến trình đang chạy."""
    (tqdm.write if tqdm is not None else print)(str(msg))


def set_bar(bar, **kw):
    """Gắn số liệu vào đuôi thanh tiến trình (bỏ qua nếu không có tqdm)."""
    if hasattr(bar, "set_postfix"):
        bar.set_postfix(kw, refresh=False)


def prepare(cfg, device, run_name="quick_train"):
    """Tạo thư mục run, cố định seed và in tình trạng zip / thiết bị.

    `run_name=None` -> đặt tên theo thời điểm (`run_20260811_0930`) để mỗi lần train
    có thư mục riêng, tiện so sánh nhiều lần bằng `compare_runs`.
    """
    if run_name is None:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M")
    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    for name, p in ZIPS.items():
        print(f"{name:11s}: {'OK' if p.exists() else 'KHÔNG TÌM THẤY'}  {p}")
    print("run dir    :", run_dir)
    print("device     :", device, "| AMP:", cfg["amp"], "| tqdm:", tqdm is not None)
    return run_dir


def _jsonable(o):
    """Đổi Path / tensor / numpy / tuple thành kiểu ghi được ra JSON."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def env_info():
    """Thông tin máy/thư viện — ghi vào meta.json để sau này biết run chạy ở đâu."""
    info = {"time": datetime.now().isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    return info


def make_split(df, ratios=(0.98, 0.01, 0.01), seed=0):
    """Split by whole clips to prevent frames from one clip crossing subsets."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios must contain three non-negative values that sum to 1")
    required = {"dataset", "clip_id"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required split columns: {sorted(missing)}")

    rng = np.random.default_rng(seed)
    out = pd.Series("train", index=df.index, dtype=object)
    names = ("train", "dev", "test")

    for dataset, subset in df.groupby("dataset", observed=True, sort=False):
        grouped = list(subset.groupby("clip_id", observed=True, sort=False).groups.items())
        rng.shuffle(grouped)
        grouped.sort(key=lambda item: len(item[1]), reverse=True)
        target = np.asarray(ratios, dtype=float) * len(subset)
        counts = np.zeros(3, dtype=float)

        for _, indices in grouped:
            size = len(indices)
            deficits = target - counts
            split_index = int(np.argmax(deficits))
            out.loc[indices] = names[split_index]
            counts[split_index] += size

    return out


def split_dataframe(df, cfg):
    """Assign subsets and print image counts by dataset."""
    df["subset"] = make_split(df, cfg["split_ratios"], cfg["seed"]).values
    counts = df["subset"].value_counts()
    print("== images per subset")
    print(counts.to_frame("count").assign(percent=(counts / len(df) * 100).round(2)).to_string())
    print("\n== images by dataset")
    print(pd.crosstab(df["subset"], df["dataset"]).to_string())
    return df


@dataclass
class LaneData:
    """Gói toàn bộ sample / dataset / loader của 3 tập để truyền quanh cho gọn."""
    train_samples: list
    dev_samples: list
    test_samples: list
    train_ds: Any
    dev_ds: Any
    test_ds: Any
    train_loader: DataLoader
    dev_loader: DataLoader
    test_loader: DataLoader
    pos_of: dict = field(default_factory=dict)   # dataset -> vị trí trong tập test


def build_samples(df, subset, with_label):
    """with_label=True: giữ đường dẫn/chuỗi nhãn GT để dataset đọc polyline lúc eval."""
    out = []
    for r in df[df["subset"] == subset].itertuples(index=False):
        out.append({"dataset": r.dataset, "subset": subset, "member": r.image,
                    "lanes": np.asarray(parse_list(r.bezier_label), dtype=np.float32).reshape(-1, 4, 2),
                    "image_size": (int(r.img_h), int(r.img_w)),
                    "category": r.category if isinstance(r.category, str) else None,
                    "label": r.label if with_label else None})
    return out


def make_loader(ds, cfg, shuffle=False, drop_last=False, workers=None, persistent=False):
    """persistent=True chỉ dành cho train: worker sống suốt buổi nên không phải trả lại
    ~35 s spawn mỗi epoch. Dev/test để False, nếu không 3 loader x 4 worker = 12 tiến
    trình cùng nằm trong RAM dù đa số thời gian không chạy."""
    nw = cfg["num_workers"] if workers is None else workers
    kw = dict(batch_size=cfg["batch_size"], shuffle=shuffle, drop_last=drop_last,
              collate_fn=collate_multi, num_workers=nw, pin_memory=True)
    if nw > 0:
        kw.update(worker_init_fn=worker_init_fn,    # seed numpy riêng + ép worker đơn luồng
                  persistent_workers=persistent,
                  prefetch_factor=cfg["prefetch_factor"],
                  timeout=cfg["loader_timeout"])    # kẹt thì báo lỗi, không treo vô hạn
    return DataLoader(ds, **kw)


def build_data(df, cfg):
    """Dựng sample + MultiLaneDataset + DataLoader cho cả train/dev/test."""
    t0 = time.time()
    train_samples = build_samples(df, "train", with_label=False)   # train không cần polyline GT
    dev_samples = build_samples(df, "dev", with_label=True)
    test_samples = build_samples(df, "test", with_label=True)

    if cfg["train_fraction"] < 1.0:          # tuỳ chọn: thử nhanh trên một phần tập train
        keep = np.random.default_rng(cfg["seed"]).choice(
            len(train_samples), int(len(train_samples) * cfg["train_fraction"]), replace=False)
        train_samples = [train_samples[i] for i in sorted(keep)]

    print(f"đọc nhãn {time.time() - t0:.1f}s")
    for name, ss in (("train", train_samples), ("dev", dev_samples), ("test", test_samples)):
        print(f"{name:5s} {len(ss):>7,} ảnh |",
              pd.Series([s["dataset"] for s in ss]).value_counts().to_dict())

    size = cfg["input_size"]
    train_ds = MultiLaneDataset(train_samples, ZIPS, size, train=True)     # có augment
    dev_ds = MultiLaneDataset(dev_samples, ZIPS, size, train=False, with_gt=True)
    test_ds = MultiLaneDataset(test_samples, ZIPS, size, train=False, with_gt=True)

    train_loader = make_loader(train_ds, cfg, shuffle=True, drop_last=True, persistent=True)
    # dev/test chỉ ~1.900 ảnh, 2 worker là đủ và không giữ tiến trình sau khi eval xong
    eval_workers = min(2, cfg["num_workers"])
    dev_loader = make_loader(dev_ds, cfg, workers=eval_workers)
    test_loader = make_loader(test_ds, cfg, workers=eval_workers)

    # vị trí ảnh theo bộ trong tập test — dùng để in 12 mẫu dự đoán ở cuối
    pos_of = {}
    for i, s in enumerate(test_samples):
        pos_of.setdefault(s["dataset"], []).append(i)

    print(f"\n{len(train_loader)} batch/epoch (bs={cfg['batch_size']}, "
          f"num_workers={cfg['num_workers']})")

    return LaneData(train_samples, dev_samples, test_samples,
                    train_ds, dev_ds, test_ds,
                    train_loader, dev_loader, test_loader, pos_of)


def benchmark_loader(loader, cfg, n_batch=6):
    """Kiểm tra worker TRƯỚC khi train: lấy thử vài batch và đo thời gian + RAM.

    Trên Windows, worker được tạo bằng 'spawn' nên batch đầu tiên luôn chậm (mỗi worker
    phải khởi động Python, import torch, mở zip). Từ batch thứ hai trở đi mới là tốc độ
    thật. Nếu hàm này treo quá vài phút -> num_workers là thủ phạm: đặt
    CFG["num_workers"] = 0, chạy lại cell dataset rồi chạy lại cell này.
    """
    t0 = time.time()
    it = iter(loader)
    images, targets, _, _ = next(it)
    t_first = time.time() - t0

    t0 = time.time()
    for _ in range(n_batch - 1):
        next(it)
    t_rest = (time.time() - t0) / (n_batch - 1)
    del it

    print(f"batch đầu (gồm khởi động worker): {t_first:.1f}s")
    print(f"trung bình các batch sau        : {t_rest:.2f}s "
          f"-> {cfg['batch_size'] / t_rest:.0f} ảnh/s")
    print(f"ước tính 1 epoch                : {len(loader) * t_rest / 60:.0f} phút "
          f"-> {cfg['epochs']} epoch ≈ {len(loader) * t_rest * cfg['epochs'] / 3600:.1f} giờ")
    print(f"batch: {tuple(images.shape)} | {sum(len(t['keypoints']) for t in targets)} làn")

    try:
        import psutil
        rss = sum(p.memory_info().rss for p in
                  [psutil.Process()] + psutil.Process().children(recursive=True)) / 1e9
        print(f"RAM tiến trình + worker         : {rss:.1f} GB / "
              f"{psutil.virtual_memory().total / 1e9:.1f} GB")
    except ImportError:
        pass


def plot_lanes(ax, img, lanes, color, lw=2.0, ls="-"):
    """Vẽ các polyline, bỏ phần điểm nằm ngoài khung ảnh."""
    h, w = img.shape[:2]
    for pts in lanes:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        keep = (pts[:, 0] > 0) & (pts[:, 0] < w) & (pts[:, 1] > 0) & (pts[:, 1] < h)
        if keep.sum() >= 2:
            ax.plot(pts[keep, 0], pts[keep, 1], color=color, lw=lw, ls=ls)


def preview_augment(data, cfg):
    """Kiểm tra nhanh mỗi bộ 1 ảnh: augment + Bézier GT + mask cho nhánh seg phụ."""
    H, W = cfg["input_size"]
    train_pos = {}
    for i, s in enumerate(data.train_samples):
        train_pos.setdefault(s["dataset"], []).append(i)

    fig, axes = plt.subplots(3, 2, figsize=(17, 6.4), constrained_layout=True)
    for row, ds in zip(axes, DATASET_ORDER):
        idx = train_pos[ds][len(train_pos[ds]) // 2]
        img, tgt, _, _ = data.train_ds[idx]
        im = denormalize(img)
        row[0].imshow(im)
        plot_lanes(row[0], im,
                   tgt["sample_points"].numpy() * np.array([W, H], dtype=np.float32), "lime")
        row[0].set_title(f"{ds} {data.train_samples[idx]['image_size']} sau augment — "
                         f"{len(tgt['keypoints'])} làn Bézier GT", fontsize=9)
        row[1].imshow(tgt["segmentation_mask"].numpy(), cmap="gray")
        row[1].set_title("segmentation_mask (bề rộng line theo cỡ ảnh gốc)", fontsize=9)
        for a in row:
            a.set_axis_off()
    plt.show()



@dataclass
class Trainer:
    """Gom model + loss + optimizer + scheduler + AMP để không phải dùng biến toàn cục."""
    model: Any
    criterion: Any
    optimizer: Any
    scheduler: Any
    scaler: Any
    params: list
    device: Any
    cfg: dict
    use_amp: bool

    def autocast(self):
        return torch.amp.autocast("cuda", enabled=self.use_amp)

    def to_device(self, targets):
        return [{k: v.to(self.device, non_blocking=True) for k, v in t.items()}
                for t in targets]


def build_trainer(model, criterion, cfg, device, steps_per_epoch):
    """Đưa model lên device, giữ nguyên trạng thái freeze tham số và dựng AdamW + warmup/cosine."""
    model = model.to(device)
    # Đảm bảo các stage freeze của backbone (nếu có) được giữ nguyên
    if hasattr(model, "backbone") and hasattr(model.backbone, "_freeze"):
        model.backbone._freeze()

    criterion = criterion.to(device)                  # curve 1.0 + label 0.1 + seg 0.75
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = min(cfg["warmup_epochs"] * steps_per_epoch, total_steps // 2)

    def lr_lambda(step):
        if step < warmup_steps:                       # warmup tuyến tính
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * p))      # cosine annealing về 0

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = bool(cfg["amp"])                                        # torch >= 2.4
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    n_train = sum(p.numel() for p in params)
    print(f"tham số train được: {n_train / 1e6:.2f} M / "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    print(f"optimizer: AdamW lr={cfg['lr']}  wd={cfg['weight_decay']} | "
          f"{warmup_steps} bước warmup + cosine tới {total_steps} bước")
    print(f"sẵn sàng train: {steps_per_epoch} batch/epoch × {cfg['epochs']} epoch = "
          f"{total_steps} bước")

    return Trainer(model, criterion, optimizer, scheduler, scaler, params,
                   device, cfg, use_amp)


class _CsvAppender:
    """Ghi nối vào 1 file CSV, tự viết header ở dòng đầu và đệm trước khi flush.

    Cột được chốt theo dòng đầu tiên; dòng sau thiếu cột thì để trống, thừa cột thì bỏ —
    nhờ vậy epoch có `loss seg` và epoch không có vẫn nằm chung một file đọc được.
    """

    def __init__(self, path, flush_every=50, append=True):
        self.path = Path(path)
        self.flush_every = flush_every
        self.fields = None
        self.buf = []
        if self.path.exists() and not append:       # bắt đầu lại -> bỏ nội dung cũ
            self.path.unlink()
        elif self.path.exists():                    # train tiếp -> giữ header cũ
            with open(self.path, encoding="utf-8", newline="") as f:
                head = next(csv.reader(f), None)
            self.fields = head or None

    def write(self, row):
        if self.fields is None:
            self.fields = list(row)
            with open(self.path, "w", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, self.fields).writeheader()
        elif not set(row).issubset(self.fields):
            self._expand(row)
        self.buf.append(row)
        if len(self.buf) >= self.flush_every:
            self.flush()

    def _expand(self, row):
        """Dòng mới có cột chưa từng thấy (vd `F1` chỉ xuất hiện ở epoch có eval) ->
        ghi lại cả file với header là hợp của các cột, ô thiếu để trống."""
        self.flush()
        old = []
        if self.path.exists():
            with open(self.path, encoding="utf-8", newline="") as f:
                old = list(csv.DictReader(f))
        self.fields += [k for k in row if k not in self.fields]
        with open(self.path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, self.fields, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(old)

    def flush(self):
        if not self.buf:
            return
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, self.fields, restval="", extrasaction="ignore")
            w.writerows(self.buf)
        self.buf.clear()


def eval_rows(epoch, split, thresh, evs):
    """Trải kết quả các evaluator thành list dòng phẳng để ghi CSV / phân tích sau.

    Mỗi bộ cho 1 dòng `category=""` (tổng của bộ) + 1 dòng cho từng category (CULane),
    và thêm 1 dòng `dataset="TỔNG (micro)"` cộng dồn cả 3 bộ.
    """
    rows, tot = [], [0, 0, 0]
    base = {"epoch": epoch, "split": split, "thresh": thresh}
    for ds, e in evs.items():
        m = e.compute()
        if m["TP"] + m["FP"] + m["FN"] == 0:
            continue
        rows.append({**base, "dataset": ds, "category": "",
                     **{k: m[k] for k in ("precision", "recall", "F1", "TP", "FP", "FN")}})
        tot = [tot[i] + m[k] for i, k in enumerate(("TP", "FP", "FN"))]
        for k, v in m.items():                       # F1/normal, F1/night, ... của CULane
            if k.startswith("F1/"):
                rows.append({**base, "dataset": ds, "category": k[3:], "F1": v})
    p, r, f = LaneF1._prf(*tot)
    rows.append({**base, "dataset": "TỔNG (micro)", "category": "",
                 "precision": p, "recall": r, "F1": f,
                 "TP": tot[0], "FP": tot[1], "FN": tot[2]})
    return rows


class RunLogger:
    """Ghi lại toàn bộ diễn biến của một lần train vào `run_dir`.

    Dùng trực tiếp thì gọn nhất là để `fit()` tự tạo, nhưng cũng có thể tạo tay:

        logger = RunLogger(run_dir, trainer, data)
        logger.log_text("ghi chú gì đó")
        ...
        logger.finish(best_f1=0.72)
    """

    def __init__(self, run_dir, trainer=None, data=None, log_every=None, note="",
                 resume=False):
        """`resume=False` xoá log cũ trong thư mục; muốn giữ lại thì dùng run_name khác."""
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = dict(trainer.cfg) if trainer is not None else {}
        # cứ mỗi N batch ghi 1 dòng vào steps.csv; N=0 thì tắt hẳn log theo batch
        self.log_every = self.cfg.get("log_every_step", 20) if log_every is None else log_every
        self.t_start = time.time()
        self.global_step = 0
        self.history = []
        self.steps = _CsvAppender(self.dir / "steps.csv", append=resume)
        self.epochs = _CsvAppender(self.dir / "history.csv", flush_every=1, append=resume)
        self.evals = _CsvAppender(self.dir / "evals.csv", flush_every=1, append=resume)
        if resume:
            old = self.dir / "history.csv"
            if old.exists():                       # nối tiếp lịch sử cũ để best_f1 đúng
                self.history = pd.read_csv(old).to_dict("records")
                self.global_step = int(pd.read_csv(self.dir / "steps.csv")["step"].max()) \
                    if (self.dir / "steps.csv").exists() else 0
        elif (self.dir / "log.txt").exists():
            (self.dir / "log.txt").unlink()
        self.meta = self._build_meta(trainer, data, note)
        self._save_meta()

    # -- meta ---------------------------------------------------------------
    def _build_meta(self, trainer, data, note):
        meta = {"run_name": self.dir.name, "run_dir": str(self.dir), "note": note,
                "started": datetime.now().isoformat(timespec="seconds"),
                "env": env_info(), "cfg": _jsonable(self.cfg)}
        if trainer is not None:
            m = trainer.model
            meta["model"] = {
                "class": type(m).__name__,
                "params_total": sum(p.numel() for p in m.parameters()),
                "params_trainable": sum(p.numel() for p in m.parameters() if p.requires_grad),
                "criterion": type(trainer.criterion).__name__,
                "optimizer": type(trainer.optimizer).__name__,
                "device": str(trainer.device),
                "amp": trainer.use_amp,
            }
        if data is not None:
            meta["data"] = {
                "steps_per_epoch": len(data.train_loader),
                **{f"n_{s}": len(getattr(data, f"{s}_samples"))
                   for s in ("train", "dev", "test")},
                **{f"{s}_by_dataset": pd.Series(
                    [x["dataset"] for x in getattr(data, f"{s}_samples")]
                ).value_counts().to_dict() for s in ("train", "dev", "test")},
            }
        return meta

    def _save_meta(self):
        with open(self.dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(_jsonable(self.meta), f, ensure_ascii=False, indent=2)

    # -- ghi log ------------------------------------------------------------
    def log_text(self, msg=""):
        """In ra màn hình (không vỡ tqdm) đồng thời nối vào log.txt."""
        tprint(msg)
        stamp = datetime.now().strftime("%H:%M:%S")
        with open(self.dir / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"[{stamp}] {msg}\n")

    def log_step(self, epoch, phase, batch, losses, **extra):
        """1 dòng cho mỗi `log_every` batch: loss tức thời + lr + grad norm + thời gian."""
        if phase == "train":
            self.global_step += 1
        if not self.log_every or batch % self.log_every:
            return
        row = {"epoch": epoch, "phase": phase, "batch": batch, "step": self.global_step,
               **{k: round(float(v), 6) for k, v in losses.items()},
               **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in extra.items()}}
        self.steps.write(row)

    def log_epoch(self, rec):
        self.history.append(rec)
        self.epochs.write({k: (round(v, 6) if isinstance(v, float) else v)
                           for k, v in rec.items()})

    def log_eval(self, epoch, split, thresh, evs):
        for row in eval_rows(epoch, split, thresh, evs):
            self.evals.write(row)

    # -- checkpoint ---------------------------------------------------------
    def save_checkpoint(self, trainer, epoch, name="last.pt", **extra):
        """Lưu đủ để train tiếp: model + optimizer + scheduler + scaler + trạng thái RNG.

        `name` có thể kèm thư mục con, vd `ckpt/epoch_005.pt` (tự tạo thư mục).
        """
        out = self.dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        ckpt = {"model": trainer.model.state_dict(),
                "optimizer": trainer.optimizer.state_dict(),
                "scheduler": trainer.scheduler.state_dict(),
                "scaler": trainer.scaler.state_dict(),
                "epoch": epoch, "cfg": trainer.cfg, "run_dir": str(self.dir),
                "rng": {"python": random.getstate(),
                        "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state()},
                **extra}
        if torch.cuda.is_available():
            ckpt["rng"]["cuda"] = torch.cuda.get_rng_state_all()
        torch.save(ckpt, out)
        return out

    # -- kết thúc -----------------------------------------------------------
    def finish(self, **summary):
        for a in (self.steps, self.epochs, self.evals):
            a.flush()
        self.meta["finished"] = datetime.now().isoformat(timespec="seconds")
        self.meta["duration_hours"] = round((time.time() - self.t_start) / 3600, 4)
        self.meta["epochs_done"] = len(self.history)
        self.meta["summary"] = _jsonable(summary)
        self._save_meta()
        return self.meta


def resume(trainer, ckpt_path, restore_rng=True):
    """Nạp lại checkpoint đầy đủ để train tiếp (model + optimizer + scheduler + scaler)."""
    ckpt = torch.load(ckpt_path, map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(ckpt["model"])
    for key, obj in (("optimizer", trainer.optimizer), ("scheduler", trainer.scheduler),
                     ("scaler", trainer.scaler)):
        if key in ckpt:
            obj.load_state_dict(ckpt[key])
    if restore_rng and "rng" in ckpt:
        random.setstate(ckpt["rng"]["python"])
        np.random.set_state(ckpt["rng"]["numpy"])
        torch.set_rng_state(ckpt["rng"]["torch"].cpu())
        if torch.cuda.is_available() and "cuda" in ckpt["rng"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng"]["cuda"]])
    msg = f"train tiếp từ {Path(ckpt_path).name}: hết epoch {ckpt['epoch']}"
    if "F1" in ckpt:
        msg += f", F1 dev = {ckpt['F1'] * 100:.2f}"
    print(msg)
    return ckpt


def run_epoch(tr, loader, train=True, desc="", logger=None, epoch=0):
    """1 lượt qua loader. Trả về dict trung bình các thành phần loss của HungarianBezierLoss.

    Thanh tqdm hiện loss trung bình từ đầu epoch tới hiện tại + lr, nên nhìn là biết
    có đang hội tụ hay không mà không phải đợi hết epoch.
    """
    cfg = tr.cfg
    tr.model.train(train)
    agg, nb, n_img = {}, 0, 0
    gnorms = []
    t_data = t_compute = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    bar = progress(loader, desc, unit="batch")
    t_epoch = t_mark = time.time()

    for images, targets, _, _ in bar:
        dt_data = time.time() - t_mark   
        t_data += dt_data
        t_batch = time.time()

        images = images.to(tr.device, non_blocking=True)
        targets = tr.to_device(targets)

        with torch.set_grad_enabled(train):
            with tr.autocast():
                outputs = tr.model(images)

            outputs = {k: (v.float() if torch.is_tensor(v) else v) for k, v in outputs.items()}
            total, log_dict = tr.criterion(outputs, targets)

        gnorm = float("nan")
        if train:
            tr.optimizer.zero_grad(set_to_none=True)
            tr.scaler.scale(total).backward()
            tr.scaler.unscale_(tr.optimizer)
            
            gnorm = float(torch.nn.utils.clip_grad_norm_(tr.params, cfg["grad_clip"]))
            tr.scaler.step(tr.optimizer)
            tr.scaler.update()
            tr.scheduler.step()
            gnorms.append(gnorm)

        for k, v in log_dict.items():
            agg[k] = agg.get(k, 0.0) + float(v)
        nb += 1
        n_img += len(images)
        dt_compute = time.time() - t_batch
        t_compute += dt_compute

        if logger is not None:
            logger.log_step(epoch, "train" if train else "dev", nb, log_dict,
                            lr=tr.optimizer.param_groups[0]["lr"], grad_norm=gnorm,
                            batch_time=dt_compute, data_time=dt_data)

        if nb % cfg["bar_every"] == 0 or nb == 1:
            info = {"loss": f"{agg['training loss'] / nb:.4f}",
                    "curve": f"{agg['loss curve'] / nb:.4f}",
                    "lbl": f"{agg['loss label'] / nb:.4f}"}
            if train:
                info["lr"] = f"{tr.optimizer.param_groups[0]['lr']:.2e}"
            set_bar(bar, **info)
        t_mark = time.time()

    elapsed = time.time() - t_epoch
    stats = {"time": elapsed, "data_time": t_data, "compute_time": t_compute,
             "n_batch": nb, "n_images": n_img,
             "imgs_per_sec": n_img / elapsed if elapsed else 0.0,
             "grad_norm": float(np.mean(gnorms)) if gnorms else float("nan"),
             "grad_norm_max": float(np.max(gnorms)) if gnorms else float("nan"),
             "gpu_mem_gb": (torch.cuda.max_memory_allocated() / 1e9
                            if torch.cuda.is_available() else 0.0)}
    return {k: v / max(nb, 1) for k, v in agg.items()}, stats


def new_evaluators():
    return {ds: LaneF1.from_dataset(p) for ds, p in PRESET.items()}


def micro_f1(evs):
    """F1 micro trên các evaluator đang tích luỹ (dùng để hiện lên thanh tqdm)."""
    tp = sum(e.tp for e in evs.values())
    fp = sum(e.fp for e in evs.values())
    fn = sum(e.fn for e in evs.values())
    return LaneF1._prf(tp, fp, fn)[2]


def update_evaluators(evs, outputs, idxs, gts, samples, thresh, lmw=9):
    """Decode + cộng dồn TP/FP/FN. Mỗi bộ có max_lane và dung sai IoU riêng nên
    phải tách batch theo dataset trước khi decode."""
    group = {}
    for k, i in enumerate(idxs):
        group.setdefault(samples[i]["dataset"], []).append(k)
    for ds, pos in group.items():
        sizes = [samples[idxs[k]]["image_size"] for k in pos]
        preds = decode_lanes({"logits": outputs["logits"][pos], "curves": outputs["curves"][pos]},
                             sizes, thresh=thresh, local_maximum_window_size=lmw,
                             max_lane=MAX_LANE[ds], num_sample_points=50)
        evs[ds].update_batch(preds, [gts[k] for k in pos], sizes,
                             [samples[idxs[k]]["category"] for k in pos])
    return evs


def summarize(evs):
    """Bảng F1 từng bộ + dòng micro-average (cộng TP/FP/FN rồi mới chia)."""
    rows, tot = [], [0, 0, 0]
    for ds, e in evs.items():
        m = e.compute()
        if m["TP"] + m["FP"] + m["FN"] == 0:
            continue
        rows.append({"dataset": ds,
                     **{k: m[k] for k in ("precision", "recall", "F1", "TP", "FP", "FN")}})
        tot = [tot[0] + m["TP"], tot[1] + m["FP"], tot[2] + m["FN"]]
    p, r, f = LaneF1._prf(*tot)
    rows.append({"dataset": "TỔNG (micro)", "precision": p, "recall": r, "F1": f,
                 "TP": tot[0], "FP": tot[1], "FN": tot[2]})
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate_f1(tr, loader, samples, thresh=None, desc="F1 dev"):
    """F1 kiểu IoU-mask trên ẢNH GỐC của từng bộ (GT do dataset đọc sẵn trong worker)."""
    cfg = tr.cfg
    tr.model.eval()
    evs = new_evaluators()
    thresh = cfg["thresh"] if thresh is None else thresh
    bar = progress(loader, desc, unit="batch")
    for nb, (images, _, idxs, gts) in enumerate(bar, 1):
        outputs = tr.model(images.to(tr.device, non_blocking=True))
        update_evaluators(evs, outputs, idxs, gts, samples, thresh, cfg["lmw"])
        if nb % cfg["bar_every"] == 0:
            set_bar(bar, F1=f"{micro_f1(evs) * 100:.2f}")
    return evs


def _epoch_log(rec, cfg):
    msg = (f"[{rec['epoch']:>3}/{cfg['epochs']}] lr {rec['lr']:.2e} | "
           f"train {rec['train/training loss']:.4f} "
           f"(curve {rec['train/loss curve']:.4f}  lbl {rec['train/loss label']:.4f}"
           f"{'  seg ' + format(rec.get('train/loss seg', 0), '.4f') if 'train/loss seg' in rec else ''}) | "
           f"dev {rec['dev/training loss']:.4f}"
           )
    if "F1" in rec:
        msg += (f" | F1 {rec['F1'] * 100:5.2f}"
                + "".join(f"  {ds[:4]} {rec[f'F1/{ds}'] * 100:5.2f}" for ds in PRESET
                          if f"F1/{ds}" in rec))
    return msg + (f" | {rec['time'] / 60:.1f} phút ")


def fit(tr, data, run_dir=None, note="", start_epoch=1, logger=None, save_every=None):
    """Vòng lặp train đầy đủ (chỉ trên tập train) + ghi log mọi thứ vào `run_dir`.

    Ba lớp thanh tiến trình: TỔNG (toàn bộ epoch), train/dev trong từng epoch, và F1 dev
    ở các epoch có đo.

    Mỗi epoch ghi 1 dòng vào history.csv, mỗi `CFG["log_every_step"]` batch ghi 1 dòng
    vào steps.csv, mỗi lần đo F1 ghi vào evals.csv, và `last.pt` được lưu sau MỖI epoch
    (không phải chỉ ở cuối) nên mất điện giữa chừng vẫn train tiếp được bằng `resume()`.

    Checkpoint được giữ ở 3 dạng:
      best.pt            epoch có F1 dev cao nhất
      last.pt            epoch vừa xong (ghi đè mỗi epoch)
      ckpt/epoch_NNN.pt  bản chụp mỗi `save_every` epoch (mặc định lấy CFG["save_every"],
                         0 = tắt); epoch cuối luôn được chụp

    Trả về `RunLogger` — `logger.history` là list[dict] như trước, còn `logger.dir` là
    nơi chứa toàn bộ file log để `load_run()` đọc lại sau này.
    """
    cfg = tr.cfg
    save_every = cfg.get("save_every", 0) if save_every is None else save_every
    run_dir = Path(run_dir) if run_dir is not None else RUN_DIR
    log = logger if logger is not None else RunLogger(run_dir, tr, data, note=note,
                                                      resume=start_epoch > 1)
    best_f1 = max([r["F1"] for r in log.history
                   if isinstance(r.get("F1"), float) and r["F1"] == r["F1"]], default=-1.0)
    t_start = time.time()
    log.log_text(f"bắt đầu train: {cfg['epochs']} epoch × "
                 f"{len(data.train_loader)} batch, run_dir = {log.dir}")

    # thanh ngoài: tiến độ toàn bộ quá trình train (leave=True nên giữ lại sau khi xong)
    epoch_bar = progress(range(start_epoch, cfg["epochs"] + 1), desc="TỔNG",
                         total=cfg["epochs"] - start_epoch + 1, leave=True, unit="epoch")

    for epoch in epoch_bar:
        t_epoch = time.time()
        lr_now = tr.optimizer.param_groups[0]["lr"]

        trn, tr_st = run_epoch(tr, data.train_loader, train=True, logger=log, epoch=epoch,
                               desc=f"train {epoch}/{cfg['epochs']}")
        va, va_st = run_epoch(tr, data.dev_loader, train=False, logger=log, epoch=epoch,
                              desc=f"dev   {epoch}/{cfg['epochs']}")

        rec = {"epoch": epoch, "lr": lr_now, "time": time.time() - t_epoch,
               "timestamp": datetime.now().isoformat(timespec="seconds"),
               **{f"train/{k}": v for k, v in {**trn, **tr_st}.items()},
               **{f"dev/{k}": v for k, v in {**va, **va_st}.items()}}

        # F1 tốn thời gian (raster IoU) nên chỉ đo định kỳ, và chỉ trên dev
        if epoch % cfg["eval_every"] == 0 or epoch == cfg["epochs"]:
            evs = evaluate_f1(tr, data.dev_loader, data.dev_samples, cfg["thresh"])
            log.log_eval(epoch, "dev", cfg["thresh"], evs)     # P/R/F1/TP/FP/FN chi tiết
            tab = summarize(evs).set_index("dataset")
            for ds in tab.index:
                rec[f"F1/{ds}"] = float(tab.loc[ds, "F1"])
            for k in ("F1", "precision", "recall"):
                rec[k] = float(tab.loc["TỔNG (micro)", k])
            if rec["F1"] > best_f1:
                best_f1 = rec["F1"]
                log.save_checkpoint(tr, epoch, "best.pt", F1=best_f1)

        log.log_epoch(rec)
        # lưu sau MỖI epoch để mất điện giữa chừng vẫn train tiếp được
        log.save_checkpoint(tr, epoch, "last.pt", F1=rec.get("F1"), best_F1=best_f1)

        # bản chụp định kỳ: giữ lại mốc từng epoch để so sánh / quay lại sau này
        if save_every and (epoch % save_every == 0 or epoch == cfg["epochs"]):
            p = log.save_checkpoint(tr, epoch, f"ckpt/epoch_{epoch:03d}.pt",
                                    F1=rec.get("F1"), best_F1=best_f1)
            log.log_text(f"   -> lưu {p.relative_to(log.dir)} "
                         f"({p.stat().st_size / 1e6:.0f} MB)")

        set_bar(epoch_bar, train=f"{rec['train/training loss']:.4f}",
                dev=f"{rec['dev/training loss']:.4f}",
                F1=(f"{best_f1 * 100:.2f}" if best_f1 >= 0 else "—"))
        log.log_text(_epoch_log(rec, cfg))
        if epoch == start_epoch:
            log.log_text(f"   -> ước tính {cfg['epochs']} epoch ≈ "
                         f"{rec['time'] * cfg['epochs'] / 3600:.1f} giờ")

    if best_f1 < 0:      # chưa lần eval nào tốt hơn -> vẫn phải có best.pt cho cell đánh giá
        log.save_checkpoint(tr, cfg["epochs"], "best.pt", F1=0.0)
    log.log_text(f"Xong {cfg['epochs']} epoch trong {(time.time() - t_start) / 3600:.2f} giờ | "
                 f"F1 dev tốt nhất = {best_f1 * 100:.2f} | log + checkpoint: {log.dir}")
    log.finish(best_f1=best_f1, epochs=cfg["epochs"],
               total_hours=round((time.time() - t_start) / 3600, 4))
    return log


@dataclass
class Run:
    """Toàn bộ log của một lần train, đọc từ đĩa — dùng để vẽ / phân tích lại sau này."""
    dir: Path
    meta: dict                    # cấu hình + môi trường + model + dữ liệu + tổng kết
    history: pd.DataFrame         # 1 dòng / epoch
    steps: pd.DataFrame           # 1 dòng / N batch
    evals: pd.DataFrame           # 1 dòng / (epoch, split, dataset|category)

    @property
    def cfg(self):
        return self.meta.get("cfg", {})

    @property
    def name(self):
        return self.meta.get("run_name", self.dir.name)

    def best(self, col="F1"):
        """Dòng history có `col` cao nhất (mặc định: epoch có F1 dev tốt nhất)."""
        if col not in self.history:
            return None
        h = self.history.dropna(subset=[col])
        return h.loc[h[col].idxmax()] if len(h) else None

    def f1_table(self, split="dev", epoch=None):
        """Bảng P/R/F1 của một lần eval; `epoch=None` -> lần eval cuối cùng của split đó."""
        e = self.evals[self.evals["split"] == split]
        if not len(e):
            return e
        epoch = e["epoch"].max() if epoch is None else epoch
        return e[(e["epoch"] == epoch) & (e["category"].fillna("") == "")]

    def checkpoints(self):
        """Mọi checkpoint của run: {'best': path, 'last': path, 5: path, 10: path, ...}."""
        out = {}
        for name in ("best", "last"):
            if (self.dir / f"{name}.pt").exists():
                out[name] = self.dir / f"{name}.pt"
        for p in sorted((self.dir / "ckpt").glob("epoch_*.pt")):
            out[int(p.stem.split("_")[1])] = p
        return out

    def summary(self):
        """Vài dòng tóm tắt: chạy bao lâu, trên máy gì, kết quả tốt nhất ở epoch nào."""
        m, env = self.meta, self.meta.get("env", {})
        best = self.best()
        lines = [f"run       : {self.name}  ({self.dir})",
                 f"thời điểm : {m.get('started', '?')} -> {m.get('finished', 'chưa xong')}"
                 f"  ({m.get('duration_hours', 0):.2f} giờ)",
                 f"máy       : {env.get('gpu', 'CPU')} | torch {env.get('torch', '?')}",
                 f"model     : {m.get('model', {}).get('class', '?')} — "
                 f"{m.get('model', {}).get('params_trainable', 0) / 1e6:.2f} M tham số train",
                 f"dữ liệu   : {m.get('data', {}).get('n_train', 0):,} train / "
                 f"{m.get('data', {}).get('n_dev', 0):,} dev / "
                 f"{m.get('data', {}).get('n_test', 0):,} test",
                 f"epoch     : {len(self.history)} epoch, {len(self.steps):,} dòng steps.csv",
                 f"checkpoint: {', '.join(str(k) for k in self.checkpoints()) or 'chưa có'}"]
        if best is not None:
            lines.append(f"tốt nhất  : epoch {int(best['epoch'])} — F1 dev "
                         f"{best['F1'] * 100:.2f} (P {best['precision'] * 100:.2f} / "
                         f"R {best['recall'] * 100:.2f})")
        return "\n".join(lines)


def load_run(run_dir=None):
    """Đọc lại meta.json + history.csv + steps.csv + evals.csv của một lần train.

    Nhờ hàm này, mọi biểu đồ/phân tích đều làm được ở phiên notebook khác, không cần
    giữ biến `history` trong RAM hay train lại.
    """
    run_dir = Path(run_dir) if run_dir is not None else RUN_DIR
    meta = {}
    if (run_dir / "meta.json").exists():
        meta = json.load(open(run_dir / "meta.json", encoding="utf-8"))

    def csv_or_empty(name):
        p = run_dir / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    return Run(run_dir, meta, csv_or_empty("history.csv"),
               csv_or_empty("steps.csv"), csv_or_empty("evals.csv"))


def list_runs(runs_dir=None):
    """Bảng tóm tắt mọi lần train trong `runs/` — sắp theo F1 dev tốt nhất."""
    runs_dir = Path(runs_dir) if runs_dir is not None else ROOT / "runs"
    rows = []
    for d in sorted(p for p in runs_dir.glob("*") if p.is_dir()):
        r = load_run(d)
        if not len(r.history):
            continue
        best = r.best()
        rows.append({"run": r.name, "epochs": len(r.history),
                     "giờ": r.meta.get("duration_hours"),
                     "F1_dev": None if best is None else round(best["F1"] * 100, 2),
                     "epoch_tốt_nhất": None if best is None else int(best["epoch"]),
                     "train_loss_cuối": round(r.history["train/training loss"].iloc[-1], 4),
                     "lr": r.cfg.get("lr"), "bs": r.cfg.get("batch_size"),
                     "n_train": r.meta.get("data", {}).get("n_train")})
    df = pd.DataFrame(rows)
    return df.sort_values("F1_dev", ascending=False, na_position="last") if len(df) else df


def _as_history(run_or_hist):
    """Nhận Run, DataFrame hay list[dict] đều được -> trả về (DataFrame, cfg, meta)."""
    if isinstance(run_or_hist, Run):
        return run_or_hist.history, run_or_hist.cfg, run_or_hist.meta
    return pd.DataFrame(run_or_hist), {}, {}


def plot_history(run, run_dir=None, save=True):
    """6 biểu đồ: loss tổng / curve / (label + seg) / lr / Hungarian matching / F1 dev.

    Nhận `Run` (từ `load_run`) hoặc thẳng list[dict] `logger.history`.
    """
    hist, cfg, meta = _as_history(run)
    if not len(hist):
        print("history rỗng — chưa train epoch nào?")
        return hist
    run_dir = Path(run_dir) if run_dir is not None else (
        run.dir if isinstance(run, Run) else RUN_DIR)
    n_train = meta.get("data", {}).get("n_train", 0)
    n_dev = meta.get("data", {}).get("n_dev", 0)
    ep = hist["epoch"]

    fig, ax = plt.subplots(2, 3, figsize=(19, 9), constrained_layout=True)

    ax[0, 0].plot(ep, hist["train/training loss"], label="train")
    ax[0, 0].plot(ep, hist["dev/training loss"], label="dev")
    ax[0, 0].set_title("Total loss"); ax[0, 0].legend()

    ax[0, 1].plot(ep, hist["train/loss curve"], label="train")
    ax[0, 1].plot(ep, hist["dev/loss curve"], label="dev")
    ax[0, 1].set_title("Curve loss (L1 trên 100 điểm sample)"); ax[0, 1].legend()

    ax[0, 2].plot(ep, hist["train/loss label"], label="label · train")
    ax[0, 2].plot(ep, hist["dev/loss label"], label="label · dev")
    if "train/loss seg" in hist:
        ax[0, 2].plot(ep, hist["train/loss seg"], "--", label="seg · train")
        ax[0, 2].plot(ep, hist["dev/loss seg"], "--", label="seg · dev")
    ax[0, 2].set_title("Classification & segmentation loss"); ax[0, 2].legend(fontsize=8)

    ax[1, 0].plot(ep, hist["lr"], color="#8338ec")
    ax[1, 0].set_title("Learning rate (warmup + cosine)"); ax[1, 0].set_yscale("log")

    ax[1, 1].plot(ep, hist["train/matched"], color="#2a9d8f")
    ax[1, 1].set_ylabel("số proposal khớp GT", color="#2a9d8f")
    twin = ax[1, 1].twinx()
    twin.plot(ep, hist["train/valid portion"], color="#e76f51")
    twin.set_ylabel("tỉ lệ điểm GT trong ảnh", color="#e76f51")
    ax[1, 1].set_title("Hungarian matching (train)")

    f1 = hist.dropna(subset=["F1"]) if "F1" in hist else hist.iloc[0:0]
    if len(f1):
        ax[1, 2].plot(f1["epoch"], f1["F1"] * 100, "o-", lw=3, color="k", label="TỔNG (micro)")
        for ds, c in zip(PRESET, ("#4361ee", "#e76f51", "#2a9d8f")):
            if f"F1/{ds}" in f1:
                ax[1, 2].plot(f1["epoch"], f1[f"F1/{ds}"] * 100, "s--", color=c, label=ds)
        ax[1, 2].scatter([f1.loc[f1["F1"].idxmax(), "epoch"]], [f1["F1"].max() * 100],
                         s=160, facecolors="none", edgecolors="red", zorder=5)
        ax[1, 2].legend(fontsize=8)
    ax[1, 2].set_title(f"F1 trên dev ({n_dev:,} ảnh, mỗi {cfg.get('eval_every', '?')} epoch)")
    ax[1, 2].set_ylabel("%")

    for a in ax.ravel():
        a.grid(alpha=.3); a.set_xlabel("epoch")

    model_name = meta.get("model", {}).get("class", "BezierYOLO26Net")
    fig.suptitle(f"Quá trình train {model_name} — {len(hist)} epoch trên "
                 f"{n_train:,} ảnh train (TuSimple + CULane + CurveLanes)", fontsize=14)
    if save:
        fig.savefig(run_dir / "training_curves.png", dpi=120, bbox_inches="tight")
    plt.show()

    cols = [c for c in hist.columns
            if c in ("epoch", "F1", "precision", "recall")
            or c.startswith(("train/loss", "train/training", "dev/loss", "dev/training", "F1/"))]
    print(hist[cols].tail(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return hist


def plot_diagnostics(run, run_dir=None, smooth=51, save=True):
    """Chẩn đoán chi tiết từ steps.csv + history.csv — thứ history theo epoch không thấy được.

    9 panel: loss theo step (thô + trung bình trượt), 3 thành phần loss, lr theo step,
    grad norm (log) so với ngưỡng clip, phân bố grad norm, thời gian batch vs chờ data,
    throughput, RAM GPU, và tỉ lệ thời gian chờ dữ liệu theo epoch.
    """
    if isinstance(run, (str, Path)):
        run = load_run(run)
    hist, steps, cfg = run.history, run.steps, run.cfg
    run_dir = Path(run_dir) if run_dir is not None else run.dir
    if not len(steps):
        print("steps.csv rỗng — đặt CFG['log_every_step'] > 0 để bật log theo batch")
        return

    trs = steps[steps["phase"] == "train"].reset_index(drop=True)
    dvs = steps[steps["phase"] == "dev"].reset_index(drop=True)
    x = trs["step"]

    def roll(s):
        return s.rolling(max(1, min(smooth, max(1, len(s) // 5))), min_periods=1).mean()

    fig, ax = plt.subplots(3, 3, figsize=(19, 12), constrained_layout=True)

    ax[0, 0].plot(x, trs["training loss"], lw=.5, alpha=.25, color="#4361ee")
    ax[0, 0].plot(x, roll(trs["training loss"]), lw=2, color="#4361ee", label="train (trượt)")
    if len(dvs):
        ax[0, 0].plot(dvs["step"], dvs["training loss"], ".", ms=3, alpha=.4,
                      color="#e76f51", label="dev")
    ax[0, 0].set_title("Total loss theo step"); ax[0, 0].legend(fontsize=8)

    for col, c in (("loss curve", "#4361ee"), ("loss label", "#e76f51"),
                   ("loss seg", "#2a9d8f")):
        if col in trs:
            ax[0, 1].plot(x, roll(trs[col]), lw=1.8, color=c, label=col)
    ax[0, 1].set_title("Thành phần loss (trung bình trượt)"); ax[0, 1].legend(fontsize=8)

    ax[0, 2].plot(x, trs["lr"], color="#8338ec")
    ax[0, 2].set_title("Learning rate theo step"); ax[0, 2].set_yscale("log")

    g = trs["grad_norm"].replace([np.inf, -np.inf], np.nan)
    ax[1, 0].plot(x, g, lw=.5, alpha=.3, color="#2a9d8f")
    ax[1, 0].plot(x, roll(g), lw=2, color="#2a9d8f")
    clip = cfg.get("grad_clip")
    if clip:
        ax[1, 0].axhline(clip, color="r", ls="--", lw=1, label=f"grad_clip = {clip}")
        ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_title("Grad norm trước khi clip")

    gv = g.dropna()
    if len(gv):
        ax[1, 1].hist(gv, bins=60, color="#2a9d8f", alpha=.85)
        if clip:
            ax[1, 1].axvline(clip, color="r", ls="--", lw=1)
        over = 100 * (gv > (clip or np.inf)).mean()
        ax[1, 1].set_title(f"Phân bố grad norm ({over:.1f}% bị clip)")
        ax[1, 1].set_xlabel("‖g‖"); ax[1, 1].set_ylabel("số batch")

    ax[1, 2].plot(x, roll(trs["batch_time"]) * 1000, label="tính toán", color="#4361ee")
    ax[1, 2].plot(x, roll(trs["data_time"]) * 1000, label="chờ data", color="#e76f51")
    ax[1, 2].set_title("Thời gian mỗi batch (ms)"); ax[1, 2].legend(fontsize=8)

    if len(hist):
        he = hist["epoch"]
        ax[2, 0].plot(he, hist["train/imgs_per_sec"], "o-", color="#4361ee", label="train")
        if "dev/imgs_per_sec" in hist:
            ax[2, 0].plot(he, hist["dev/imgs_per_sec"], "s--", color="#e76f51", label="dev")
        ax[2, 0].set_title("Throughput (ảnh/s)"); ax[2, 0].legend(fontsize=8)
        ax[2, 0].set_xlabel("epoch")

        if "train/gpu_mem_gb" in hist and hist["train/gpu_mem_gb"].max() > 0:
            ax[2, 1].plot(he, hist["train/gpu_mem_gb"], "o-", color="#8338ec")
            ax[2, 1].set_ylabel("GB")
            ax[2, 1].set_title("RAM GPU đỉnh mỗi epoch")
        else:
            ax[2, 1].plot(he, hist["time"] / 60, "o-", color="#8338ec")
            ax[2, 1].set_ylabel("phút")
            ax[2, 1].set_title("Thời gian mỗi epoch")
        ax[2, 1].set_xlabel("epoch")

        waste = 100 * hist["train/data_time"] / hist["train/time"].clip(lower=1e-9)
        ax[2, 2].bar(he, waste, color="#e76f51")
        ax[2, 2].set_ylabel("%"); ax[2, 2].set_xlabel("epoch")
        ax[2, 2].set_title("Tỉ lệ thời gian ngồi chờ DataLoader\n(cao => tăng num_workers)")

    for a in ax.ravel():
        a.grid(alpha=.3)
    for a in ax[:2].ravel():
        if a is not ax[1, 1]:
            a.set_xlabel("step")

    fig.suptitle(f"Chẩn đoán quá trình train — {run.name} "
                 f"({len(trs):,} điểm log / {len(hist)} epoch)", fontsize=14)
    if save:
        fig.savefig(run_dir / "training_diagnostics.png", dpi=120, bbox_inches="tight")
    plt.show()


def plot_f1_breakdown(run, split="dev", run_dir=None, save=True):
    """F1 theo từng bộ và từng category CULane, biến thiên qua các epoch (từ evals.csv)."""
    if isinstance(run, (str, Path)):
        run = load_run(run)
    ev = run.evals
    run_dir = Path(run_dir) if run_dir is not None else run.dir
    if not len(ev):
        print("evals.csv rỗng — chưa có lần đo F1 nào")
        return
    ev = ev[ev["split"] == split]
    cat_col = ev["category"].fillna("") if "category" in ev else ""
    per_ds, per_cat = ev[cat_col == ""], ev[cat_col != ""]

    fig, ax = plt.subplots(1, 3, figsize=(19, 4.6), constrained_layout=True)

    for ds, g in per_ds.groupby("dataset"):
        style = "o-" if ds.startswith("TỔNG") else "s--"
        ax[0].plot(g["epoch"], g["F1"] * 100, style,
                   lw=3 if ds.startswith("TỔNG") else 1.5, label=ds)
    ax[0].set_title(f"F1 trên {split} qua các epoch"); ax[0].legend(fontsize=8)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("F1 (%)")

    micro = per_ds[per_ds["dataset"].str.startswith("TỔNG")]
    if len(micro):
        ax[1].plot(micro["epoch"], micro["precision"] * 100, "o-", label="precision")
        ax[1].plot(micro["epoch"], micro["recall"] * 100, "s-", label="recall")
        ax[1].plot(micro["epoch"], micro["F1"] * 100, "^-", lw=3, color="k", label="F1")
        ax[1].set_title("Precision / Recall / F1 (micro)"); ax[1].legend(fontsize=8)
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("%")

    if len(per_cat):
        last = per_cat[per_cat["epoch"] == per_cat["epoch"].max()].sort_values("F1")
        ax[2].barh(last["category"], last["F1"] * 100, color="#e76f51")
        ax[2].set_title(f"CULane theo category (epoch {int(per_cat['epoch'].max())})")
        ax[2].set_xlabel("F1 (%)")

    for a in ax:
        a.grid(alpha=.3)
    fig.suptitle(f"Chi tiết F1 — {run.name}", fontsize=13)
    if save:
        fig.savefig(run_dir / f"f1_breakdown_{split}.png", dpi=120, bbox_inches="tight")
    plt.show()


def compare_runs(run_dirs, metric="F1", runs_dir=None):
    """Vẽ chồng nhiều lần train lên nhau để so sánh (loss train/dev + metric)."""
    runs_dir = Path(runs_dir) if runs_dir is not None else ROOT / "runs"
    runs = [load_run(d if Path(d).is_absolute() else runs_dir / d) for d in run_dirs]
    runs = [r for r in runs if len(r.history)]
    if not runs:
        print("không có run nào có history.csv")
        return

    fig, ax = plt.subplots(1, 3, figsize=(19, 4.6), constrained_layout=True)
    for r in runs:
        h = r.history
        lbl = f"{r.name} (lr={r.cfg.get('lr')}, bs={r.cfg.get('batch_size')})"
        ax[0].plot(h["epoch"], h["train/training loss"], label=lbl)
        ax[1].plot(h["epoch"], h["dev/training loss"], label=lbl)
        if metric in h:
            m = h.dropna(subset=[metric])
            ax[2].plot(m["epoch"], m[metric] * 100, "o-", label=lbl)
    ax[0].set_title("Train loss"); ax[1].set_title("Dev loss")
    ax[2].set_title(f"{metric} trên dev (%)")
    for a in ax:
        a.grid(alpha=.3); a.set_xlabel("epoch"); a.legend(fontsize=7)
    plt.show()
    return pd.DataFrame([{"run": r.name, "epochs": len(r.history),
                          "giờ": r.meta.get("duration_hours"),
                          metric: (None if r.best(metric) is None
                                   else round(r.best(metric)[metric] * 100, 2))}
                         for r in runs])


THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


@dataclass
class EvalResult:
    best_t: float
    sweep: pd.DataFrame
    table: pd.DataFrame
    evs: dict
    n_test: int


def load_best(tr, run_dir=None):
    """Nạp lại checkpoint tốt nhất trước khi đánh giá.

    weights_only=False vì checkpoint có kèm CFG (torch >= 2.6 mặc định True sẽ từ chối).
    """
    run_dir = Path(run_dir) if run_dir is not None else RUN_DIR
    ckpt = torch.load(run_dir / "best.pt", map_location=tr.device, weights_only=False)
    tr.model.load_state_dict(ckpt["model"])
    f1 = ckpt.get("F1")
    print(f"dùng checkpoint epoch {ckpt['epoch']}"
          + (f" (F1 dev = {f1 * 100:.2f})" if f1 is not None else ""))
    return ckpt


@torch.no_grad()
def collect(tr, loader, desc="infer"):
    """Forward 1 lần cho cả tập, giữ output + GT trên CPU để quét threshold khỏi chạy lại."""
    tr.model.eval()
    L, C, I, G = [], [], [], []
    for images, _, idxs, gts in progress(loader, desc, unit="batch"):
        out = tr.model(images.to(tr.device, non_blocking=True))
        L.append(out["logits"].float().cpu())
        C.append(out["curves"].float().cpu())
        I += list(idxs)
        G += list(gts)
    return torch.cat(L), torch.cat(C), I, G


def f1_at(logits, curves, ids, gts, samples, thresh, pos=None, chunk=64, lmw=9):
    pos = list(range(len(ids))) if pos is None else list(pos)
    evs = new_evaluators()
    for s in range(0, len(pos), chunk):
        part = pos[s:s + chunk]
        update_evaluators(evs, {"logits": logits[part], "curves": curves[part]},
                          [ids[p] for p in part], [gts[p] for p in part], samples, thresh, lmw)
    return evs


def evaluate_run(tr, data, run_dir=None, thresholds=THRESHOLDS, epoch=-1):
    """Select a confidence threshold on dev, then report the final metrics on test."""
    lmw = tr.cfg["lmw"]
    run_dir = Path(run_dir) if run_dir is not None else RUN_DIR
    evals_csv = _CsvAppender(run_dir / "evals.csv", flush_every=1)

    logits_dev, curves_dev, ids_dev, gts_dev = collect(tr, data.dev_loader, "inference dev")
    rows = []
    bar = progress(thresholds, "threshold sweep", unit="threshold")
    for threshold in bar:
        evaluators = f1_at(logits_dev, curves_dev, ids_dev, gts_dev,
                           data.dev_samples, threshold, lmw=lmw)
        for row in eval_rows(epoch, "dev_sweep", threshold, evaluators):
            evals_csv.write(row)
        table = summarize(evaluators).set_index("dataset")
        micro_f1 = float(table.iloc[-1]["F1"])
        rows.append({"thresh": threshold,
                     **{dataset: table.iloc[index]["F1"]
                        for index, dataset in enumerate(table.index[:-1])},
                     "F1_micro": micro_f1})
        set_bar(bar, thresh=threshold, F1=f"{micro_f1 * 100:.2f}")

    sweep = pd.DataFrame(rows)
    best_t = float(sweep.loc[sweep["F1_micro"].idxmax(), "thresh"])
    print("--- threshold sweep on dev ---")
    print(sweep.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Selected threshold: {best_t}")

    logits, curves, ids, gts = collect(tr, data.test_loader, "inference test")
    evaluators = f1_at(logits, curves, ids, gts, data.test_samples, best_t, lmw=lmw)
    for row in eval_rows(epoch, "test", best_t, evaluators):
        evals_csv.write(row)
    table = summarize(evaluators)
    print(f"\n===== TEST ({len(ids):,} images), threshold={best_t} =====")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\n--- CULane by category ---")
    print(evaluators["CULane"])

    result = EvalResult(best_t, sweep, table, evaluators, len(ids))
    plot_eval_summary(result, run_dir)
    sweep.to_csv(run_dir / "threshold_sweep_dev.csv", index=False)
    table.to_csv(run_dir / "test_metrics.csv", index=False)
    evals_csv.flush()
    with open(run_dir / "test_summary.json", "w", encoding="utf-8") as file:
        json.dump(_jsonable({
            "best_thresh": best_t,
            "n_test": len(ids),
            "micro": table.iloc[-1].to_dict(),
            "per_dataset": table.iloc[:-1].to_dict("records"),
            "culane_by_category": {
                key[3:]: value for key, value in evaluators["CULane"].compute().items()
                if key.startswith("F1/")
            },
        }), file, ensure_ascii=False, indent=2)
    return result


def plot_eval_summary(result, run_dir=None):
    """Plot dev threshold sweep, test metrics by dataset, and CULane categories."""
    run_dir = Path(run_dir) if run_dir is not None else RUN_DIR
    sweep, table = result.sweep, result.table
    micro, per_dataset = table.iloc[-1], table.iloc[:-1]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)

    for dataset in per_dataset["dataset"]:
        if dataset in sweep.columns:
            axes[0].plot(sweep["thresh"], sweep[dataset] * 100, "s--", label=dataset)
    axes[0].plot(sweep["thresh"], sweep["F1_micro"] * 100, "o-", lw=3,
                 color="black", label="micro")
    axes[0].axvline(result.best_t, color="red", ls=":", lw=1)
    axes[0].set_xlabel("confidence threshold")
    axes[0].set_ylabel("F1 (%)")
    axes[0].set_title("Dev threshold sweep")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.3)

    x = np.arange(len(per_dataset))
    for index, (metric, color) in enumerate(zip(
            ("precision", "recall", "F1"), ("#4361ee", "#e9c46a", "#2a9d8f"))):
        axes[1].bar(x + (index - 1) * 0.26, per_dataset[metric] * 100, 0.26,
                    label=metric, color=color)
    axes[1].axhline(micro["F1"] * 100, color="black", ls="--", lw=1, label="micro F1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(per_dataset["dataset"], fontsize=8)
    axes[1].set_ylabel("%")
    axes[1].set_title("Test metrics by dataset")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=.3, axis="y")

    categories = {key[3:]: value for key, value in
                  result.evs["CULane"].compute().items() if key.startswith("F1/")}
    if categories:
        names = sorted(categories, key=categories.get)
        axes[2].barh(names, [categories[name] * 100 for name in names], color="#e76f51")
        axes[2].set_xlabel("F1 (%)")
    axes[2].set_title("CULane by category")
    axes[2].grid(alpha=.3, axis="x")

    fig.suptitle(
        f"Test results ({result.n_test:,} images) - micro F1 = {micro['F1'] * 100:.2f}% "
        f"(P {micro['precision'] * 100:.2f}% / R {micro['recall'] * 100:.2f}%)",
        fontsize=13,
    )
    fig.savefig(run_dir / "eval_summary.png", dpi=120, bbox_inches="tight")
    plt.show()


@torch.no_grad()
def decode_with_conf(outputs, image_size, thresh, max_lane, k=9, n=100):
    """Như decode_lanes nhưng trả kèm confidence + 4 control point Bézier của từng làn.

    Trả về list dài B, mỗi phần tử là (sample_points L x n x 2, conf L, control_points L x 4 x 2)
    — cả hai loại toạ độ đều đã đổi từ (0,1) sang pixel của ảnh `image_size`.
    """
    conf = outputs["logits"].sigmoid()
    exist = conf > thresh
    if k > 0:
        _, mx = F.max_pool1d(conf.unsqueeze(1), k, 1, (k - 1) // 2, return_indices=True)
        mx = mx.squeeze(1)
        ar = torch.arange(conf.shape[1], device=conf.device).unsqueeze(0).expand_as(mx)
        exist = exist & (mx == ar)
    if max_lane:
        exist, _ = lane_pruning(exist, conf.clone(), max_lane)

    pts = BezierSampler(3, n).to(conf.device).get_sample_points(outputs["curves"]).cpu().numpy()
    ctrl = outputs["curves"].detach().cpu().numpy()            # B x Q x 4 x 2 (chuẩn hoá)
    e, c = exist.cpu().numpy(), conf.cpu().numpy()
    H, W = image_size
    scale = np.array([W, H], dtype=np.float32)
    return [(pts[b][e[b]] * scale, c[b][e[b]], ctrl[b][e[b]] * scale) for b in range(len(e))]


def plot_control_points(ax, ctrl, color="#00e5ff", lw=1.4, ms=5.0):
    """Nối 4 control point của mỗi làn bằng đường ngắt quãng + đánh dấu từng điểm.

    Control point (nhất là P1/P2) hay nằm ngoài khung ảnh nên KHÔNG lọc như `plot_lanes`;
    thay vào đó giữ nguyên giới hạn trục của `imshow` để phần thừa bị cắt khi hiển thị.
    P0/P3 (điểm đầu/cuối, luôn nằm trên đường cong) vẽ hình tròn đặc, P1/P2 (điểm điều
    khiển, thường lệch khỏi đường cong) vẽ hình vuông rỗng.
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    for pts in np.asarray(ctrl, dtype=np.float32).reshape(-1, 4, 2):
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, ls=(0, (4, 3)), alpha=0.95,
                zorder=4)                                          # đường ngắt quãng P0→P3
        ax.plot(pts[[0, 3], 0], pts[[0, 3], 1], ls="none", marker="o", ms=ms,
                mfc=color, mec="black", mew=0.6, zorder=5)         # P0, P3
        ax.plot(pts[[1, 2], 0], pts[[1, 2], 1], ls="none", marker="s", ms=ms,
                mfc="none", mec=color, mew=1.4, zorder=5)          # P1, P2
    ax.set_xlim(xlim); ax.set_ylim(ylim)


def draw_prediction(ax, tr, sample, img, gt, one, best_t, show_ctrl=True):
    """Draw one test image with ground truth, predicted lanes, and confidence scores."""
    height, width = tr.cfg["input_size"]
    dataset = sample["dataset"]
    predicted, confidence, control_points = decode_with_conf(
        one, (height, width), best_t, MAX_LANE[dataset], tr.cfg["lmw"], n=100
    )[0]

    image = denormalize(img)
    ax.imshow(image)
    original_height, original_width = sample["image_size"]
    scale = np.array([width / original_width, height / original_height], dtype=np.float32)
    plot_lanes(ax, image, [lane * scale for lane in gt], "lime", lw=3.0, ls="--")
    plot_lanes(ax, image, predicted, "red", lw=2.0)
    if show_ctrl and len(control_points):
        plot_control_points(ax, control_points)

    for points, score in zip(predicted, confidence):
        visible = points[(points[:, 1] > 0) & (points[:, 1] < height)
                         & (points[:, 0] > 0) & (points[:, 0] < width)]
        if len(visible):
            bottom = visible[:, 1].argmax()
            ax.text(visible[bottom, 0], min(visible[bottom, 1] + 8, height - 4),
                    f"{score:.2f}", color="yellow", fontsize=8, ha="center", va="top",
                    bbox=dict(fc="black", alpha=0.45, pad=1, lw=0))

    category = f" [{sample['category']}]" if sample.get("category") else ""
    name = "/".join(Path(sample["member"]).parts[-2:])
    ax.set_title(f"{dataset}{category} - pred {len(predicted)} lanes | GT {len(gt)} lanes\n"
                 f"{name} ({original_height}x{original_width})", fontsize=8)
    ax.set_axis_off()
    return len(predicted)


def pick_test_samples(data, per_dataset=4, seed=0):
    """Select a reproducible random set of test images for each dataset."""
    rng = np.random.default_rng(seed)
    picks = {}
    for dataset in DATASET_ORDER:
        candidates = np.asarray(data.pos_of.get(dataset, []), dtype=int)
        count = min(max(0, int(per_dataset)), len(candidates))
        selected = rng.choice(candidates, count, replace=False) if count else []
        picks[dataset] = list(map(int, selected))
    return picks


def show_predictions(tr, data, best_t, per_dataset=4, seed=0, run_dir=None, show_ctrl=True):
    """Plot randomly selected test images with ground truth and predicted lanes."""
    run_dir = Path(run_dir) if run_dir is not None else RUN_DIR
    picks = pick_test_samples(data, per_dataset, seed)
    n_row = max((len(indices) for indices in picks.values()), default=0)
    if n_row == 0:
        raise ValueError("The test set is empty")

    flat = [(column, row, index)
            for column, dataset in enumerate(DATASET_ORDER)
            for row, index in enumerate(picks[dataset])]
    images, _, idxs, gt_lanes = collate_multi(
        [data.test_ds[index] for _, _, index in flat]
    )
    tr.model.eval()
    with torch.no_grad():
        outputs = tr.model(images.to(tr.device))

    fig, axes = plt.subplots(n_row, len(DATASET_ORDER),
                             figsize=(21, 2.9 * n_row), constrained_layout=True,
                             squeeze=False)
    for axis in axes.ravel():
        axis.set_axis_off()
    for batch_index, ((column, row, _), image, index, gt) in enumerate(
            zip(flat, images, idxs, gt_lanes)):
        one = {"logits": outputs["logits"][batch_index:batch_index + 1],
               "curves": outputs["curves"][batch_index:batch_index + 1]}
        draw_prediction(axes[row, column], tr, data.test_samples[index], image, gt,
                        one, best_t, show_ctrl=show_ctrl)

    total = len(flat)
    control_note = ("\nCyan dashed lines show Bezier control points: "
                    "filled circles are P0/P3; open squares are P1/P2" if show_ctrl else "")
    fig.suptitle(f"{total} test predictions - threshold={best_t} "
                 f"(ground truth: dashed green; prediction: red; confidence: yellow)"
                 + control_note, fontsize=13)
    output = run_dir / f"predictions_by_dataset_{total}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=110, bbox_inches="tight")
    plt.show()
    print("Saved:", output)
    return picks


