# TinyCNN baseline, training script (Ho-Lam and Nguyen, arXiv:2609.20290).
#
# Model: the paper's TinyCNN (3 x 3 stem 3 -> 64 stride 2; depthwise-separable blocks 64 -> 128, 128 -> 256, 256 -> 256
# with stride 2 and 256 -> 256 with stride 1; batch normalization + ReLU6; global average pooling). Our only change is
# the head: dense 256 -> 128 + ReLU6 + dropout 0.2 -> 5 regression outputs, the z-scores of [k1, k2, k3, k4, f]
# (fx = fy = f, centre fixed at (320, 320)). Trained from scratch, 224 x 224 input.
#
# Recipe (paper): AdamW 1e-3, weight decay 1e-4, cosine annealing, batch 96, 15 epochs, gradient clipping 1.0,
# ImageNet normalization, horizontal flip + rotation 15 degrees + colour jitter 0.2 (the paper's random resized crop is
# left out: it would change the lens). Loss: Smooth L1 on the z-scored parameters.
#
# Validation, early stop and test metric: PSNR and SSIM of the undistorted image (the same protocol as
# src/undistortion/image_metrics.py): the fisheye image is undistorted into one 640 x 640, 90 degree pinhole view with
# the predicted and with the true lens, and only pixels with image content in both are compared. The checkpoint with
# the highest mean Dev PSNR is kept (best.pt) and scored on the test split.
#
# Seeds: the report uses seeds 1, 2 and 3 (models/<name>/<name>_seed<seed>.pt). The seed is read from the FISH_SEED
# environment variable (default 1); nothing else differs between the seeds.
#
# Kaggle: attach the dataset notebook dangnguyenminhduy/fisheye-v3-dataset-d (folder D/). Kaggle stops a run at 12 h
# and drops its outputs, so training ends early after CONFIG["time_budget_h"].
#
# Local smoke test: FISH_INPUT=<dir with D/norm_stats.json and D/{train,val,test}/{labels.csv,images/}>
# FISH_WORK=<out dir> FISH_SMOKE=1 [FISH_SEED=2] python train_TinyCNN.py
import os
if "FISH_SMOKE" not in os.environ: os.system("pip install -q -U timm")

import os, json, math, time, zipfile, shutil, glob
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import queue, threading
from concurrent.futures import ThreadPoolExecutor
import timm

CONFIG = dict(
    run_name   = f"TinyCNN seed {int(os.environ.get('FISH_SEED', 1))}",
    variant    = "tinycnn_paper_v3D",
    model_name = "tinycnn_paper",
    img_size   = 224,
    batch      = 96,
    epochs     = 15,
    lr         = 1e-3,
    wd         = 1e-4,
    warmup_epochs = 0,
    patience   = 15,      # no early stopping in the paper
    num_workers = 2,
    seed       = int(os.environ.get("FISH_SEED", 1)),
    grad_clip  = 1.0,
    loss       = "huber",
    lr_head    = None,
    data_subdir= "D",
    time_budget_h= 10.75,
)
SMOKE = os.environ.get("FISH_SMOKE") == "1"
if SMOKE: CONFIG.update(epochs=2, num_workers=0, batch=8)
T_START = time.time()   # Kaggle stops a run at 12 h and drops its outputs: time_budget_h ends training early
LABEL_COLS = ["k1","k2","k3","k4","fx","fy","cx","cy"]

torch.manual_seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| GPUs:", torch.cuda.device_count(), "| timm:", timm.__version__)

# Fail fast on an unsupported GPU arch. A single Kaggle GPU is a P100 (sm_60), which recent
# torch builds no longer ship kernels for -> 'CUDA error: no kernel image'. Use GPU T4 x2.
if DEVICE == "cuda":
    _cap = torch.cuda.get_device_capability()
    print(f"GPU: {torch.cuda.get_device_name(0)} | sm_{_cap[0]}{_cap[1]} | "
          f"torch {torch.__version__} | cuda {torch.version.cuda}")
    assert _cap >= (7, 0), (
        f"GPU is sm_{_cap[0]}{_cap[1]} (P100=sm_60); installed torch has no kernels for it. "
        "Set Accelerator to 'GPU T4 x2' (sm_75) in Settings and re-run.")



INPUT = os.environ.get("FISH_INPUT", "/kaggle/input")
WORK = Path(os.environ.get("FISH_WORK", "/kaggle/working")); WORK.mkdir(parents=True, exist_ok=True)
TEMP = Path(os.environ.get("FISH_TEMP", "/kaggle/temp")); TEMP.mkdir(parents=True, exist_ok=True)

# --- auto-discover the dataset mount (don't hard-code the path) ---
# Kaggle usually mounts at /kaggle/input/<slug>, but the exact path can vary, and the
# zips may already be auto-extracted into train/ val/ test/ folders. Handle every case.
def find_input_dir():
    hits = glob.glob(f"{INPUT}/**/norm_stats.json", recursive=True)
    if CONFIG["data_subdir"]:            # v3 output holds A/ and B/, each with its own norm_stats.json
        hits = [h for h in hits if Path(h).parent.name == CONFIG["data_subdir"]]
    if hits:
        return Path(hits[0]).parent
    # fall back to wherever a train split lives
    for pat in ["/kaggle/input/**/train.zip", "/kaggle/input/**/train/labels.csv"]:
        h = glob.glob(pat, recursive=True)
        if h:
            return Path(h[0]).parent if h[0].endswith("train.zip") else Path(h[0]).parents[1]
    raise FileNotFoundError("Dataset not found under /kaggle/input — add 'fisheye-camera-intrinsics' "
                            "to this notebook (Input panel).")

INPUT_DIR = find_input_dir()
print("INPUT_DIR =", INPUT_DIR)
print("contents:", sorted(p.name for p in INPUT_DIR.iterdir()))
NORM_STATS = INPUT_DIR / "norm_stats.json"
assert NORM_STATS.exists(), f"norm_stats.json not found in {INPUT_DIR}"

# Resolve each split's directory robustly. Kaggle may keep <split>.zip, OR auto-extract it
# into <split>/  (giving <split>/labels.csv) OR <split>/<split>/  (double-nested). Glob for
# the actual labels.csv whose parent folder is named after the split.
def resolve_split_dir(split):
    for base in (INPUT_DIR, TEMP):
        for c in glob.glob(str(base / "**" / "labels.csv"), recursive=True):
            if Path(c).parent.name == split:
                return Path(c).parent
    z = INPUT_DIR / f"{split}.zip"          # last resort: extract the zip ourselves
    if z.exists():
        print(f"extracting {z.name} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(TEMP / split)
        for c in glob.glob(str((TEMP / split) / "**" / "labels.csv"), recursive=True):
            if (Path(c).parent / "images").exists():
                return Path(c).parent
    raise FileNotFoundError(f"could not locate labels.csv for split '{split}' under {INPUT_DIR}")

SPLIT_DIRS = {s: resolve_split_dir(s) for s in ["train", "val", "test"]}
for s, d in SPLIT_DIRS.items():
    n = len(pd.read_csv(d / "labels.csv"))
    print(f"{s}: {n} rows @ {d}")

# RAM diagnostics + cache control. Prior runs OOM-died ~epoch 3 from steady host-RAM growth
# (compute is the bottleneck, not I/O — local copy gave no speedup — so the growth is OS page
# cache from re-reading 45k imgs each epoch). We log RAM and drop caches between epochs.
import gc, psutil
def ram(tag=""):
    m = psutil.virtual_memory()
    print(f"  [RAM {tag}] avail {m.available/1e9:.1f}GB / {m.total/1e9:.1f}GB ({m.percent:.0f}% used)", flush=True)
def free_mem():
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    try:
        with open("/proc/sys/vm/drop_caches", "w") as f: f.write("1\n")
    except Exception: pass
ram("after data setup")

# ================================================================ scoring: PSNR and SSIM (no grid distance)
# The same protocol as src/undistortion/image_metrics.py of the repo: the fisheye image is undistorted twice into one
# 640 x 640, 90 degree pinhole view, with the predicted and with the true lens; the true one is the reference, and only
# pixels that hold image content in both are scored. A prediction that overlaps the reference on less than 1 % of the
# pixels is a failed image (NaN, left out of the means, counted).
#   official_psnr_ssim()  that file's code on the CPU: the final test scores
#   Scorer                the same arithmetic on a GPU: the Dev scores after every epoch
from skimage.metrics import structural_similarity

SIZE, BLACK_LEVEL, EDGE_ERODE, SSIM_RADIUS, MIN_VALID = 640, 4, 5, 5, 0.01
KNEW = np.array([[320.0, 0, 320.0], [0, 320.0, 320.0], [0, 0, 1.0]])      # 90 degree field of view
P5 = ["k1", "k2", "k3", "k4", "f"]


def content_mask(bgr):
    m = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) > BLACK_LEVEL).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.erode(m, np.ones((2 * EDGE_ERODE + 1,) * 2, np.uint8))


def _maps(p5):
    K = np.array([[p5[4], 0, 320.0], [0, p5[4], 320.0], [0, 0, 1]], np.float64)
    return cv2.fisheye.initUndistortRectifyMap(K, np.array(p5[:4], np.float64).reshape(4, 1), np.eye(3), KNEW,
                                               (SIZE, SIZE), cv2.CV_32FC1)


def _warp(img, maps, nearest=False):
    return cv2.remap(img, maps[0], maps[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def official_psnr_ssim(img, true5, pred5):
    cm, rm = content_mask(img), _maps(true5)
    ref, ref_valid = _warp(img, rm), _warp(cm, rm, True)
    try:
        m = _maps(pred5)
    except cv2.error:
        return np.nan, np.nan
    valid, out = ref_valid & _warp(cm, m, True), _warp(img, m)
    if valid.mean() < MIN_VALID:
        return np.nan, np.nan
    d = out.astype(np.float64) - ref.astype(np.float64)
    psnr = 10.0 * np.log10(255.0 ** 2 / max(float((d[valid.astype(bool)] ** 2).mean()), 1e-10))
    _, smap = structural_similarity(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY),
                                    data_range=255, full=True, gaussian_weights=True, sigma=1.5,
                                    use_sample_covariance=False)
    inner = cv2.erode(valid, np.ones((2 * SSIM_RADIUS + 1,) * 2, np.uint8)).astype(bool)
    return psnr, (float(smap[inner].mean()) if inner.any() else np.nan)


class Scorer:
    """scorer(pred5) -> (psnr, ssim), one value per image of the split. read(i) -> JPEG bytes of image i."""
    def __init__(self, read, n, true5, device, batch=16):
        self.jpeg = [read(i) for i in range(n)]
        self.true5, self.device, self.batch = np.asarray(true5, np.float64), device, batch
        g = torch.exp(-(torch.arange(11, dtype=torch.float32, device=device) - 5) ** 2 / (2 * 1.5 ** 2))
        self.g = g / g.sum()
        ax = (torch.arange(SIZE, dtype=torch.float64, device=device) - 320.0) / 320.0
        y, x = torch.meshgrid(ax, ax, indexing="ij")
        r = torch.sqrt(x * x + y * y)
        self.x, self.y, self.r, self.th = x, y, r, torch.atan(r)
        self.sym = torch.cat([torch.arange(4, -1, -1), torch.arange(SIZE), torch.arange(SIZE - 1, SIZE - 6, -1)]).to(device)

    def image(self, i):
        return cv2.imdecode(np.frombuffer(self.jpeg[i], np.uint8), cv2.IMREAD_COLOR)

    def _load(self, i):
        im = self.image(i)
        return im, content_mask(im)

    def _gpu_maps(self, p5):
        p = torch.as_tensor(p5, dtype=torch.float64, device=self.device).view(-1, 5, 1, 1)
        t2 = self.th ** 2
        rd = self.th * (1 + t2 * (p[:, 0] + t2 * (p[:, 1] + t2 * (p[:, 2] + t2 * p[:, 3]))))
        s = torch.where(self.r > 0, rd / self.r.clamp_min(1e-12), torch.ones_like(rd)) * p[:, 4]
        return (s * self.x + 320.0).float(), (s * self.y + 320.0).float()

    @staticmethod
    def _sample(img, mx, my, mode):
        if mode == "bilinear":                                   # cv2.remap works on 1/32 pixel steps
            mx, my = torch.round(mx * 32) / 32, torch.round(my * 32) / 32
        else:
            mx, my = torch.round(mx), torch.round(my)
        grid = torch.stack([2 * mx / (SIZE - 1) - 1, 2 * my / (SIZE - 1) - 1], -1)
        out = F.grid_sample(img, grid, mode=mode, padding_mode="zeros", align_corners=True)
        return torch.round(out)

    def _blur(self, x):
        b, n = x.shape[0], x.shape[1]
        x = x[:, :, self.sym][:, :, :, self.sym].reshape(b * n, 1, SIZE + 10, SIZE + 10)
        x = F.conv2d(F.conv2d(x, self.g.view(1, 1, 11, 1)), self.g.view(1, 1, 1, 11))
        return x.view(b, n, SIZE, SIZE)

    @torch.no_grad()
    def __call__(self, pred5):
        pred5 = np.asarray(pred5, np.float64)
        psnr, ssim = np.full(len(self.jpeg), np.nan), np.full(len(self.jpeg), np.nan)
        chunks = [range(i, min(i + self.batch, len(self.jpeg))) for i in range(0, len(self.jpeg), self.batch)]
        with ThreadPoolExecutor(max(2, os.cpu_count() or 2)) as ex:
            ahead = queue.Queue(maxsize=4)

            def feed():
                for c in chunks:
                    ahead.put((c, list(ex.map(self._load, c))))
            threading.Thread(target=feed, daemon=True).start()
            for _ in chunks:
                c, loaded = ahead.get()
                lo, hi = c[0], c[-1] + 1
                img = torch.from_numpy(np.stack([a for a, _ in loaded])).to(self.device).permute(0, 3, 1, 2).float()
                cm = torch.from_numpy(np.stack([m for _, m in loaded])).to(self.device)[:, None].float()
                rx, ry = self._gpu_maps(self.true5[lo:hi])
                px, py = self._gpu_maps(pred5[lo:hi])
                ref, out = self._sample(img, rx, ry, "bilinear"), self._sample(img, px, py, "bilinear")
                valid = self._sample(cm, rx, ry, "nearest") * self._sample(cm, px, py, "nearest")      # (b, 1, H, W)
                n = valid.double().sum((1, 2, 3))
                sq = (((out - ref) ** 2) * valid).double().sum((1, 2, 3))
                ps = 10 * torch.log10(255.0 ** 2 / (sq / (3 * n).clamp_min(1)).clamp_min(1e-10))
                w = torch.tensor([3735.0, 19235.0, 9798.0], device=self.device).view(1, 3, 1, 1)       # cv2 BGR -> grey
                a = torch.floor(((out * w).sum(1, keepdim=True) + 16384) / 32768)
                b = torch.floor(((ref * w).sum(1, keepdim=True) + 16384) / 32768)
                m = self._blur(torch.cat([a, b, a * a, b * b, a * b], 1))
                ua, ub = m[:, :1], m[:, 1:2]
                va, vb, vab = m[:, 2:3] - ua * ua, m[:, 3:4] - ub * ub, m[:, 4:5] - ua * ub
                c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
                smap = ((2 * ua * ub + c1) * (2 * vab + c2)) / ((ua * ua + ub * ub + c1) * (va + vb + c2))
                inner = 1 - F.max_pool2d(1 - valid, 2 * SSIM_RADIUS + 1, 1, SSIM_RADIUS)
                k = inner.double().sum((1, 2, 3))
                ss = (smap * inner).double().sum((1, 2, 3)) / k.clamp_min(1)
                bad = n / SIZE ** 2 < MIN_VALID
                ps[bad] = float("nan"); ss[bad | (k == 0)] = float("nan")
                psnr[lo:hi], ssim[lo:hi] = ps.cpu().numpy(), ss.cpu().numpy()
        return psnr, ssim


def summary(psnr, ssim, pred5, true5):
    """The scores logged for one split: mean and median PSNR / SSIM, failed images, mean absolute error per parameter."""
    ok = np.isfinite(psnr)
    d = {"psnr_mean": float(np.mean(psnr[ok])) if ok.any() else float("nan"),
         "psnr_median": float(np.median(psnr[ok])) if ok.any() else float("nan"),
         "ssim_mean": float(np.nanmean(ssim)) if np.isfinite(ssim).any() else float("nan"),
         "ssim_median": float(np.nanmedian(ssim)) if np.isfinite(ssim).any() else float("nan"),
         "failed": int((~ok).sum())}
    d.update({f"mae_{c}": float(v) for c, v in zip(P5, np.abs(np.asarray(pred5) - np.asarray(true5)).mean(0))})
    return d


def check_scorer(scorer, n=24, seed=0):
    """The GPU scores of n images against the official CPU code, with made-up predictions."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(scorer.jpeg), min(n, len(scorer.jpeg)), replace=False)
    sub = object.__new__(Scorer); sub.__dict__.update(scorer.__dict__)
    sub.jpeg, sub.true5 = [scorer.jpeg[i] for i in idx], scorer.true5[idx]
    pred = sub.true5 + rng.normal(size=sub.true5.shape) * np.array([0.008, 0.017, 0.005, 0.0007, 10.0])
    p, s = sub(pred)
    ref = np.array([official_psnr_ssim(sub.image(j), sub.true5[j], pred[j]) for j in range(len(idx))])
    dp, ds = np.abs(p - ref[:, 0]), np.abs(s - ref[:, 1])
    print(f"scorer check on {len(idx)} images: PSNR mean {np.nanmean(p):.3f} (official {np.nanmean(ref[:, 0]):.3f}, largest "
          f"difference {np.nanmax(dp):.4f} dB), SSIM mean {np.nanmean(s):.4f} (official {np.nanmean(ref[:, 1]):.4f}, "
          f"largest difference {np.nanmax(ds):.5f})", flush=True)
    assert np.array_equal(np.isfinite(p), np.isfinite(ref[:, 0])) and np.nanmax(dp) < 0.1 and np.nanmax(ds) < 0.005
    return float(np.nanmax(dp)), float(np.nanmax(ds))


def official_test(scorer, pred5, workers=4):
    """PSNR and SSIM of every image with the official CPU code."""
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(workers) as ex:
        r = np.array(list(ex.map(lambda i: official_psnr_ssim(scorer.image(i), scorer.true5[i], pred5[i]),
                                 range(len(scorer.jpeg)))))
    return r[:, 0], r[:, 1]


def measure_latency(net, img_size, device):
    """Milliseconds of one forward pass, batch 1, 200 runs after 20 warm-up runs, in FP32 and FP16."""
    net.eval(); x = torch.zeros(1, 3, img_size, img_size, device=device); lat = {}
    with torch.no_grad():
        for name, amp in (("fp32", False), ("fp16", True)):
            for _ in range(20):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp): net(x)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(200):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp): net(x)
            torch.cuda.synchronize(); lat[f"t4_{name}_ms"] = (time.time() - t) / 200 * 1000
    return lat


def write_test_files(scorer, labels, pred5, work):
    """predictions_test.csv and image_metrics_test.csv; returns the test scores."""
    t0 = time.time(); psnr, ssim = official_test(scorer, pred5)
    print(f"test PSNR / SSIM of {len(psnr)} images in {time.time() - t0:.0f} s", flush=True)
    true5 = scorer.true5
    eight = lambda a: np.column_stack([a[:, :4], a[:, 4], a[:, 4], np.full(len(a), 320.0), np.full(len(a), 320.0)])
    cols = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
    df = pd.DataFrame(np.hstack([eight(np.asarray(pred5)), eight(true5)]),
                      columns=[f"pred_{c}" for c in cols] + [f"true_{c}" for c in cols])
    df.insert(0, "filename", labels["filename"].values); df.to_csv(Path(work) / "predictions_test.csv", index=False)
    m = pd.DataFrame({"filename": labels["filename"].values, "psnr": psnr, "ssim": ssim})
    if "kind" in labels:
        m.insert(1, "kind", labels["kind"].values)
    m.to_csv(Path(work) / "image_metrics_test.csv", index=False)
    return summary(psnr, ssim, pred5, true5)


def plot_history(hist, best_epoch, title, path):
    h = pd.DataFrame(hist); fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="dev"); ax[0].legend()
    ax[0].set(title="loss"); ax[1].plot(h.epoch, h.val_psnr_mean); ax[1].set(title="dev PSNR (dB)")
    ax[2].plot(h.epoch, h.val_ssim_mean); ax[2].set(title="dev SSIM")
    for a in ax:
        a.axvline(best_epoch, ls=":", c="gray"); a.set_xlabel("epoch")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def zip_or_dir_reader(src, members):
    """read(i) -> JPEG bytes of members[i], from a zip file or a folder."""
    if str(src).endswith(".zip"):
        zf = zipfile.ZipFile(src)
        return lambda i: zf.read(members[i])
    return lambda i: (Path(src) / members[i]).read_bytes()


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# The network predicts 5 numbers [k1,k2,k3,k4,f], each z-scored with the training-set mean / standard deviation.
# fx = fy = f and cx = cy = 320 in every label of the dataset, so the 8 columns are rebuilt from the 5.
OUT_COLS = ["k1","k2","k3","k4","fx"]
OUT_IDX  = [LABEL_COLS.index(c) for c in OUT_COLS]
CENTRE   = 320.0

class LabelNormalizer:
    """normalize: 8 label columns -> 5 z-scores. denormalize: 5 z-scores -> 8 columns in real units."""
    def __init__(self, path):
        s = json.load(open(path))
        self.mean = np.array([s[c]["mean"] for c in OUT_COLS], np.float32)
        self.std  = np.array([s[c]["std"]  for c in OUT_COLS], np.float32)
    def normalize(self, y):   return (y[..., OUT_IDX] - self.mean) / self.std
    def denormalize(self, y):
        if isinstance(y, torch.Tensor):
            v = y * torch.as_tensor(self.std, device=y.device, dtype=y.dtype) \
                + torch.as_tensor(self.mean, device=y.device, dtype=y.dtype)
            c = torch.full_like(v[..., :1], CENTRE)
            return torch.cat([v[..., :4], v[..., 4:5], v[..., 4:5], c, c], -1)
        v = y * self.std + self.mean
        c = np.full_like(v[..., :1], CENTRE)
        return np.concatenate([v[..., :4], v[..., 4:5], v[..., 4:5], c, c], -1)

def build_transforms(img_size, mean, std, train):
    # paper: train = random resized crop + flip + rotation 15 + colour jitter 0.2; val/test = resize + centre crop.
    # The crop is left out (it changes f and the centre); on a square frame resize + centre crop = resize.
    ops = [transforms.Resize((img_size, img_size))]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(ops)

class FisheyeDataset(Dataset):
    def __init__(self, split_dir, normalizer, img_size, mean, std, train):
        split_dir = Path(split_dir)
        self.img_dir = split_dir/"images"
        df = pd.read_csv(split_dir/"labels.csv")
        self.files  = df["filename"].tolist()
        self.labels = df[LABEL_COLS].to_numpy(np.float32)
        self.norm   = normalizer
        self.tf     = build_transforms(img_size, mean, std, train)
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        with Image.open(self.img_dir/self.files[i]) as im:   # close handle to avoid leak
            img = im.convert("RGB")
        x = self.tf(img)
        y = torch.from_numpy(self.norm.normalize(self.labels[i]))
        return x, y

normalizer = LabelNormalizer(NORM_STATS)
print("label mean:", normalizer.mean)
print("label std:", normalizer.std)

# ---- scripts/model_tinycnn_paper.py (unchanged) ----
import torch
import torch.nn as nn

IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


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

model = TinyCNN(num_outputs=len(OUT_COLS))
data_cfg = {"input_size": (3, IMG_SIZE, IMG_SIZE), "mean": MEAN, "std": STD}
IMG = CONFIG["img_size"]
print("input:", data_cfg["input_size"], "| mean/std:", MEAN, STD)
print("params: %d" % sum(p.numel() for p in model.parameters()))


model = model.to(DEVICE)
print("training on a single GPU:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu")

train_ds = FisheyeDataset(SPLIT_DIRS["train"], normalizer, IMG, MEAN, STD, train=True)
val_ds   = FisheyeDataset(SPLIT_DIRS["val"],   normalizer, IMG, MEAN, STD, train=False)
test_ds  = FisheyeDataset(SPLIT_DIRS["test"],  normalizer, IMG, MEAN, STD, train=False)

train_loader = DataLoader(train_ds, batch_size=CONFIG["batch"], shuffle=True,
                          num_workers=CONFIG["num_workers"], pin_memory=False, drop_last=True)
val_loader   = DataLoader(val_ds,  batch_size=CONFIG["batch"], shuffle=False,
                          num_workers=CONFIG["num_workers"], pin_memory=False)
test_loader  = DataLoader(test_ds, batch_size=CONFIG["batch"], shuffle=False,
                          num_workers=CONFIG["num_workers"], pin_memory=False)
print("batches:", len(train_loader), len(val_loader), len(test_loader))

# ---------------------------------------------------------------- evaluation
def lr_factor(step, total, warmup):
    if step < warmup: return step/max(1,warmup)
    p = (step-warmup)/max(1,total-warmup)
    return 0.5*(1+math.cos(math.pi*p))

def compute_loss(out, y):
    return F.smooth_l1_loss(out.float(), y.float())

def to_real(out):
    return normalizer.denormalize(out.numpy())


@torch.no_grad()
def evaluate(model, loader):
    """Loss and predictions [k1..k4, f] in real units, over one split (in file order)."""
    model.eval(); preds, trues = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE=="cuda")):
            out = model(x).float()
        preds.append(out.cpu()); trues.append(y)
    preds, trues = torch.cat(preds), torch.cat(trues)
    return float(compute_loss(preds, trues)), to_real(preds)[:, :5]

def make_scorer(split, ds):
    return Scorer(zip_or_dir_reader(SPLIT_DIRS[split], [f"images/{f}" for f in ds.files]), len(ds.files),
                  ds.labels[:, :5], SCORE_DEVICE)

# ---------------------------------------------------------------- train
SCORE_DEVICE = "cuda:1" if torch.cuda.device_count() > 1 else DEVICE      # the second T4 is free: score there
dev_scorer = make_scorer("val", val_ds)
scorer_check = check_scorer(dev_scorer)
opt    = torch.optim.AdamW([{"params": list(model.parameters()), "base_lr": CONFIG["lr"]}], lr=CONFIG["lr"],
                           weight_decay=CONFIG["wd"])
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE=="cuda"))
steps_per_epoch = len(train_loader)
total_steps = steps_per_epoch*CONFIG["epochs"]
warmup_steps = int(steps_per_epoch*CONFIG["warmup_epochs"])
hours = lambda: (time.time() - T_START) / 3600
(WORK / "dev_predictions").mkdir(exist_ok=True)
best, best_ep, bad, step, hist, stop_reason = -float("inf"), 0, 0, 0, [], "all epochs"
print(f"training starts at {hours():.2f} h | Dev PSNR on {SCORE_DEVICE}", flush=True)
for epoch in range(1, CONFIG["epochs"] + 1):
    model.train(); t0 = time.time(); running = 0.0
    for bi, (x, y) in enumerate(train_loader):
        x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
        for g in opt.param_groups: g["lr"] = g["base_lr"]*lr_factor(step, total_steps, warmup_steps)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE=="cuda")):
            out = model(x)
        loss = compute_loss(out, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)                                       # paper: clip at norm 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        scaler.step(opt); scaler.update()
        running += loss.item(); step += 1
    tr = running/steps_per_epoch
    val_loss, pv = evaluate(model, val_loader)
    t1 = time.time(); np.save(WORK / "dev_predictions" / f"epoch_{epoch:03d}.npy", pv.astype(np.float32))
    vs = summary(*dev_scorer(pv), pv, val_ds.labels[:, :5]); psnr_s = time.time() - t1
    dt = time.time() - t0
    hist.append({"epoch": epoch, "train_loss": tr, "val_loss": val_loss, **{f"val_{k}": v for k, v in vs.items()},
                 "lr": opt.param_groups[0]["lr"], "seconds": dt, "psnr_seconds": psnr_s, "hours": hours()})
    pd.DataFrame(hist).to_csv(WORK / "history.csv", index=False)
    state = {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss, "val_psnr": vs["psnr_mean"],
             "model_name": CONFIG["model_name"], "out_cols": OUT_COLS, "config": CONFIG, "data_cfg": data_cfg,
             "arch": "tinycnn_paper", "label_mean": normalizer.mean.tolist(), "label_std": normalizer.std.tolist(),
             }
    flag = ""
    if vs["psnr_mean"] > best:
        best, best_ep, bad, flag = vs["psnr_mean"], epoch, 0, " *"
        torch.save(state, WORK / "best.pt")
    else:
        bad += 1
    torch.save(state, WORK / "last.pt")
    print(f"[{epoch:03d}/{CONFIG['epochs']}] train loss {tr:.4f} | dev loss {val_loss:.4f} | dev PSNR "
          f"{vs['psnr_mean']:.3f} dB SSIM {vs['ssim_mean']:.4f} failed {vs['failed']} | {dt:.0f}s (PSNR {psnr_s:.0f}s) | "
          f"{hours():.2f} h{flag}", flush=True)
    free_mem(); ram(f"end e{epoch}")
    if bad >= CONFIG["patience"]:
        stop_reason = f"early stop at epoch {epoch} ({CONFIG['patience']} epochs without a better Dev PSNR)"
        print("   ", stop_reason); break
    if hours() + 1.2 * dt / 3600 > CONFIG["time_budget_h"]:
        stop_reason = f"time limit after epoch {epoch} ({hours():.2f} h)"; print("   ", stop_reason); break
train_h = hours()
print(f"best epoch {best_ep}, Dev PSNR {best:.3f} dB | training ended at {train_h:.2f} h", flush=True)

# ---------------------------------------------------------------- test + files
model.load_state_dict(torch.load(WORK / "best.pt", map_location=DEVICE, weights_only=False)["model"])
test_loss, p_test = evaluate(model, test_loader)
test_labels = pd.read_csv(SPLIT_DIRS["test"] / "labels.csv")
ts = {"loss": test_loss, **write_test_files(make_scorer("test", test_ds), test_labels, p_test, WORK)}
print(f"TEST {ts}", flush=True)
lat = measure_latency(model, IMG, DEVICE)
plot_history(hist, best_ep, CONFIG["run_name"], WORK / "training_curves.png")
json.dump({"run_name": CONFIG["run_name"], "model": CONFIG["model_name"], "params": sum(p.numel() for p in model.parameters()),
           "img_size": IMG, "best_epoch": best_ep, "epochs_run": len(hist), "stop_reason": stop_reason,
           "selected_on": "dev PSNR (mean)", "best_dev_psnr": best, "test": ts, "latency": lat,
           "scorer_check_max_diff": scorer_check, "gpu": torch.cuda.get_device_name(0), "train_hours": train_h,
           "total_hours": hours(), "smoke": SMOKE, "config": CONFIG}, open(WORK / "metrics.json", "w"), indent=2)
shutil.rmtree(TEMP, ignore_errors=True)
print(f"done at {hours():.2f} h | files: {sorted(p.name for p in WORK.iterdir())}", flush=True)
