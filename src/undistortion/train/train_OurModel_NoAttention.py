# Ablation of Our Model, No Attention; everything else as train_OurModel.py.
#
# Seeds: the report uses seeds 1, 2 and 3 (models/<name>/<name>_seed<seed>.pt). The seed is read from the FISH_SEED
# environment variable (default 1); nothing else differs between the seeds.
#
# Model: MobileViTv2-0.75 backbone (timm mobilevitv2_075, ImageNet-1k pretrained), feature map 384 x 8 x 8 for a
# 256 x 256 input, plus 3 coordinate channels (x, y, r) -> 1 x 1 convolution 387 -> 512 -> 64 tokens -> LayerNorm ->
# attention pooling with 2 queries -> one MLP for f and one for k1..k4. Output: the z-scores of [k1, k2, k3, k4, f]
# (training-split statistics, norm_stats.json). In the dataset fx = fy = f and the centre is fixed at (320, 320).
#
# Model: Our Model without attention (CONFIG["no_attention"]): the self-attention branch of the 9 MobileViTv2
# transformer blocks is removed (block = x + MLP(norm(x)), pretrained weights kept) and the attention pooling is
# replaced by the mean of the 64 tokens, fed to both MLP heads. Coordinate channels, 1 x 1 convolution, LayerNorm
# and the two MLP heads are kept. 2.30M parameters instead of 4.00M.
#
# Loss (KannalaBrandtLoss below, image_size 640 x 640): grid term + 0.2 x Smooth L1. A regular 32 x 32 grid of
# points over the fisheye image is traced back to rays with the true lens and projected again with the predicted
# lens; the grid term is the L1 distance in coordinates divided by 640, over the points where the true lens curve
# still rises (searched up to 120 degrees). The Smooth L1 term (beta 1) is on the 5 z-scored parameters.
#
# Validation, early stop and test metric: PSNR and SSIM of the undistorted image (scoring section below, the same
# protocol as src/undistortion/image_metrics.py): the fisheye image is undistorted into one 640 x 640, 90 degree
# pinhole view with the predicted and with the true lens, and only pixels with image content in both are compared.
# The mean Dev PSNR is computed on the GPU after every epoch; the test scores use the CPU code of image_metrics.py.
#
# Data: every image is decoded once from the dataset zips into a 256 x 256 RGB array in RAM. Photometric
# augmentation runs on the GPU (brightness, contrast and saturation 0.7-1.3, 5% grayscale, 30% Gaussian blur); there
# is no geometric augmentation, because it would change the lens labels.
#
# Training: AdamW (backbone 3e-4, head 1e-3, weight decay 0.05), batch 64, 3 warm-up epochs then cosine decay, up to
# 150 epochs, early stop after 30 epochs without a better Dev PSNR; the checkpoint with the highest Dev PSNR is kept
# (best.pt) and scored on the test split.
#
# Kaggle time limits: Kaggle stops a run at 12 h and drops its outputs. An epoch is only started if it is predicted
# to end before CONFIG["train_stop_h"]; a batch loop that still runs past CONFIG["hard_stop_h"] - 0.1 h is cut
# short. Test evaluation and all files are then written before CONFIG["hard_stop_h"] (11.5 h). best.pt, last.pt and
# history.csv are also rewritten after every epoch.
#
# Local smoke test: FISH_INPUT=<dir with D/norm_stats.json and D/{train,val,test}/{labels.csv,images/}>
# FISH_WORK=<out dir> FISH_SMOKE=1 [FISH_SEED=2] python train_OurModel_NoAttention.py
import glob, json, math, os, queue, threading, time, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

T_START = time.time()

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

try:
    import timm
except ImportError:
    os.system("pip install -q -U timm")
    import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIG = dict(
    run_name=f"No Attention seed {int(os.environ.get('FISH_SEED', 1))}",
    no_attention=True,       # backbone self-attention removed AND attention pooling -> mean pooling
    param_loss=False,          # baseline models' loss: Smooth L1 on the 5 z-scored parameters only
    model_name="mobilevitv2_075",
    img_size=256,
    batch=64,
    epochs=150,
    lr=3e-4,              # pretrained backbone
    lr_head=1e-3,         # new head
    wd=0.05,
    warmup_epochs=3,
    patience=30,          # epochs without a better Dev PSNR
    seed=int(os.environ.get("FISH_SEED", 1)),
    data_subdir="D",
    train_stop_h=10.75,   # do not start an epoch that would end after this
    hard_stop_h=11.5,     # everything (training, test, files) done before this; Kaggle kills at 12 h
)

SMOKE = os.environ.get("FISH_SMOKE") == "1"
if SMOKE:
    CONFIG.update(epochs=3, warmup_epochs=1, patience=2)
    if os.environ.get("FISH_MODEL"):
        CONFIG["model_name"] = os.environ["FISH_MODEL"]
INPUT = Path(os.environ.get("FISH_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("FISH_WORK", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)

LABEL5 = ["k1", "k2", "k3", "k4", "fx"]      # fx = fy = f in the dataset
LABEL8 = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
CENTER = 320.0
torch.manual_seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"])
DEVICE = "cuda"
assert torch.cuda.is_available(), "needs a GPU (Settings -> Accelerator: GPU T4)"
assert torch.cuda.get_device_capability() >= (7, 0), "P100 (sm_60) is not supported by this torch: use T4"
print(CONFIG["run_name"], "| GPU", torch.cuda.get_device_name(0), "| torch", torch.__version__,
      "| timm", timm.__version__, "| cpus", os.cpu_count(), flush=True)


def hours():
    return (time.time() - T_START) / 3600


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


# ---------------------------------------------------------------- data: decode once into RAM
def data_dir(tag):
    hits = [h for h in glob.glob(str(INPUT / "**" / "norm_stats.json"), recursive=True) if Path(h).parent.name == tag]
    assert hits, glob.glob(str(INPUT / "**" / "norm_stats.json"), recursive=True)
    return Path(hits[0]).parent


def _prep(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (CONFIG["img_size"], CONFIG["img_size"]), interpolation=cv2.INTER_AREA)


def _decode(args):
    src, names = args
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as zf:
            return np.stack([_prep(cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)) for n in names])
    return np.stack([_prep(cv2.imread(str(Path(src) / n), cv2.IMREAD_COLOR)) for n in names])


def split_source(split):
    """(source, labels DataFrame, member names): a <split>.zip, or an extracted <split>/ folder."""
    base = data_dir(CONFIG["data_subdir"])
    z = base / f"{split}.zip"
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            lab_name = next(n for n in names if n.endswith("labels.csv") and "/test/test/" not in n)
            lab = pd.read_csv(zf.open(lab_name))
        prefix = lab_name[: -len("labels.csv")] + "images/"
        return str(z), lab, [prefix + f for f in lab["filename"]]
    hits = [h for h in glob.glob(str(base / "**" / "labels.csv"), recursive=True) if Path(h).parent.name == split]
    assert hits, f"no {split}.zip or {split}/labels.csv under {base}"
    d = Path(hits[0]).parent
    lab = pd.read_csv(d / "labels.csv")
    return str(d), lab, ["images/" + f for f in lab["filename"]]


def load_split(split):
    src, lab, files = split_source(split)
    if SMOKE:
        lab, files = lab.iloc[:256].reset_index(drop=True), files[:256]
    chunks = [(src, files[i:i + 256]) for i in range(0, len(files), 256)]
    t0 = time.time()
    pool = ProcessPoolExecutor if os.name != "nt" else ThreadPoolExecutor   # Windows smoke test: no fork
    with pool(os.cpu_count()) as ex:
        X = np.concatenate(list(ex.map(_decode, chunks)))
    assert np.allclose(lab["fx"], lab["fy"]) and np.allclose(lab["cx"], CENTER) and np.allclose(lab["cy"], CENTER)
    print(f"{split}: {len(X)} images {X.shape[1:]} decoded in {time.time() - t0:.0f}s "
          f"({X.nbytes / 1e9:.1f} GB) | {hours():.2f} h", flush=True)
    return X, lab, src, files


DATA = {s: load_split(s) for s in ("train", "val", "test")}
stats = json.load(open(data_dir(CONFIG["data_subdir"]) / "norm_stats.json"))
MEAN5 = torch.tensor([stats[c]["mean"] for c in LABEL5], device=DEVICE)
STD5 = torch.tensor([stats[c]["std"] for c in LABEL5], device=DEVICE)
Y = {s: torch.tensor(DATA[s][1][LABEL5].to_numpy(np.float32)) for s in DATA}      # real units


# ---------------------------------------------------------------- model
# ================= model =================
"""Kannala-Brandt parameter regression model.

Predicts the focal length f and the distortion coefficients k1..k4 of the
Kannala-Brandt fisheye camera model from a single distorted image.

Architecture
------------
feature map backbone  (B, 384, 8, 8)   (mobilevitv2_075)
  -> concat position embedding   -> (B, 387, 8, 8)
  -> Conv 1x1  387 -> 512                  -> (B, 512, 8, 8)
  -> Flatten                               -> (B, 64, 512)   64 tokens
  -> LayerNorm                             -> (B, 64, 512)
  -> Attention pooling, 2 queries          -> (B, 2, 512)
       |- z[:, 0] -> MLP 512->256->1       -> f
       |- z[:, 1] -> MLP 512->256->4       -> k1, k2, k3, k4

Input image
-----------
RGB tensor in [0, 1], shape (B, 3, 256, 256). The model applies the backbone
normalization itself (stored as buffers). For timm `mobilevitv2_075.cvnets_in1k`
the pretrained config is mean=(0, 0, 0), std=(1, 1, 1), bicubic, crop_pct=0.888,
i.e. the backbone was trained on plain [0, 1] pixels, NOT ImageNet mean/std.
Do not center-crop fisheye images (crop_pct is for ImageNet classification):
cropping cuts the image circle and changes f in pixels. Resize the full image.

Label normalization
-------------------
The heads predict z-scores. Label mean/std are stored as buffers, so they are
saved in the checkpoint (state_dict) and inference needs no extra file.
"""

import math

import timm
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Head building blocks
# ---------------------------------------------------------------------------
class CoordPositionEmbedding(nn.Module):
    """Concatenate fixed (x, y, r) coordinate channels to a feature map.

    x, y are normalized cell-center coordinates in [-1, 1] (image center = 0),
    r = sqrt(x^2 + y^2) / sqrt(2) is the normalized radius in [0, 1].
    The radius channel is useful because fisheye distortion is radially symmetric.
    """

    def __init__(self):
        super().__init__()
        self._cache = {}

    def _make_grid(self, h: int, w: int, device, dtype) -> torch.Tensor:
        key = (h, w, device, dtype)
        if key not in self._cache:
            ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h * 2 - 1
            xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w * 2 - 1
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            rr = torch.sqrt(xx ** 2 + yy ** 2) / math.sqrt(2.0)
            self._cache[key] = torch.stack([xx, yy, rr], dim=0)  # (3, H, W)
        return self._cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        grid = self._make_grid(h, w, x.device, x.dtype)
        grid = grid.unsqueeze(0).expand(b, -1, -1, -1)
        return torch.cat([x, grid], dim=1)  # (B, C + 3, H, W)


class AttentionPooling(nn.Module):
    """Pool a token sequence into `num_queries` vectors with learned queries."""

    def __init__(self, dim: int = 512, num_queries: int = 2,
                 num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, num_queries, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout,
                                          batch_first=True)

    def forward(self, tokens: torch.Tensor, return_attn: bool = False):
        q = self.queries.expand(tokens.shape[0], -1, -1)  # (B, Q, D)
        z, attn = self.attn(q, tokens, tokens, need_weights=return_attn,
                            average_attn_weights=True)
        return (z, attn) if return_attn else z  # z: (B, Q, D)


class MLPHead(nn.Module):
    def __init__(self, in_dim: int = 512, hidden_dim: int = 256,
                 out_dim: int = 1, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class KannalaBrandtHead(nn.Module):
    """Head: coord embedding -> 1x1 conv -> tokens -> LayerNorm -> attention pooling -> 2 MLPs."""

    def __init__(self, in_channels: int = 512, dim: int = 512,
                 hidden_dim: int = 256, num_heads: int = 8,
                 attn_dropout: float = 0.0, mlp_dropout: float = 0.1):
        super().__init__()
        self.pos_embed = CoordPositionEmbedding()
        self.mix = nn.Conv2d(in_channels + 3, dim, kernel_size=1)
        self.norm = nn.LayerNorm(dim)
        self.pool = AttentionPooling(dim, num_queries=2, num_heads=num_heads,
                                     dropout=attn_dropout)
        self.head_f = MLPHead(dim, hidden_dim, 1, mlp_dropout)
        self.head_k = MLPHead(dim, hidden_dim, 4, mlp_dropout)

    def forward(self, feat: torch.Tensor, return_attn: bool = False) -> dict:
        x = self.pos_embed(feat)                # (B, 515, H, W)
        x = self.mix(x)                         # (B, 512, H, W)
        x = x.flatten(2).transpose(1, 2)        # (B, H*W, 512)
        x = self.norm(x)                        # (B, H*W, 512)

        if return_attn:
            z, attn = self.pool(x, return_attn=True)
        else:
            z = self.pool(x)                    # (B, 2, 512)

        f = self.head_f(z[:, 0])                # (B, 1)
        k = self.head_k(z[:, 1])                # (B, 4)

        out = {"f": f, "k": k, "params": torch.cat([f, k], dim=1)}  # params: (B, 5)
        if return_attn:
            out["attn"] = attn                  # (B, 2, H*W)
        return out


# ---------------------------------------------------------------------------
# MobileViTv2-0.75 backbone + Kannala-Brandt head
# ---------------------------------------------------------------------------
class KannalaBrandtMobileViTv2(nn.Module):
    """MobileViTv2-0.75 (ImageNet-1k pretrained, classifier removed) + KannalaBrandtHead.

    Input: RGB in [0, 1], (B, 3, 256, 256). With a 256x256 input the backbone
    outputs (B, 384, 8, 8).
    forward() returns z-scores (for the loss); predict() returns f and k1..k4
    in their real units, using the label statistics stored in the buffers.
    """

    def __init__(self, backbone_name: str = "mobilevitv2_075",
                 pretrained: bool = True, **head_kwargs):
        super().__init__()
        # num_classes=0 and global_pool='' drop the classifier and pooling.
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                          num_classes=0, global_pool="")
        feat_channels = self.backbone.num_features  # 384 for mobilevitv2_075
        self.head = KannalaBrandtHead(in_channels=feat_channels, **head_kwargs)

        # Image normalization taken from the timm pretrained config.
        # mobilevitv2_075.cvnets_in1k: mean=(0, 0, 0), std=(1, 1, 1).
        pretrained_cfg = getattr(self.backbone, "pretrained_cfg", {}) or {}
        image_mean = pretrained_cfg.get("mean", (0.0, 0.0, 0.0))
        image_std = pretrained_cfg.get("std", (1.0, 1.0, 1.0))
        self.register_buffer("image_mean", torch.tensor(image_mean).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(image_std).view(1, 3, 1, 1))

        # Label normalization statistics, filled by set_label_stats().
        self.register_buffer("focal_mean", torch.zeros(1))
        self.register_buffer("focal_std", torch.ones(1))
        self.register_buffer("distortion_mean", torch.zeros(4))
        self.register_buffer("distortion_std", torch.ones(4))
        self.register_buffer("label_stats_ready", torch.tensor(False))

    # ------------------------------------------------------------------
    # Forward / inference
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, return_attn: bool = False) -> dict:
        """x: RGB in [0, 1]. Returns z-scores {"f", "k", "params"}."""
        x = (x - self.image_mean) / self.image_std
        feat = self.backbone.forward_features(x)  # (B, 384, 8, 8)
        return self.head(feat, return_attn=return_attn)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict:
        """Inference in real units: {"f": (B, 1), "k": (B, 4), "params": (B, 5)}."""
        if not bool(self.label_stats_ready):
            raise RuntimeError("Label statistics are not set. Call set_label_stats() "
                               "before training, or load a trained checkpoint.")
        out = self(x)
        f, k = self.denormalize_labels(out["f"], out["k"])
        return {"f": f, "k": k, "params": torch.cat([f, k], dim=1)}

    # ------------------------------------------------------------------
    # Label normalization
    # ------------------------------------------------------------------
    @torch.no_grad()
    def set_label_stats(self, focal_mean, focal_std, distortion_mean, distortion_std):
        """Store label mean/std (computed on the TRAIN split only)."""
        def to_buffer(value, like):
            return torch.as_tensor(value, dtype=like.dtype, device=like.device).reshape(like.shape)

        self.focal_mean.copy_(to_buffer(focal_mean, self.focal_mean))
        self.focal_std.copy_(to_buffer(focal_std, self.focal_std).clamp_min(1e-8))
        self.distortion_mean.copy_(to_buffer(distortion_mean, self.distortion_mean))
        self.distortion_std.copy_(to_buffer(distortion_std, self.distortion_std).clamp_min(1e-8))
        self.label_stats_ready.fill_(True)

    @torch.no_grad()
    def fit_label_stats(self, focal_labels, distortion_labels):
        """Compute and store stats from train labels: f (N,) or (N, 1), k (N, 4)."""
        focal_labels = torch.as_tensor(focal_labels, dtype=torch.float64).reshape(-1)
        distortion_labels = torch.as_tensor(distortion_labels, dtype=torch.float64).reshape(-1, 4)
        self.set_label_stats(focal_labels.mean(), focal_labels.std(),
                             distortion_labels.mean(dim=0), distortion_labels.std(dim=0))

    def normalize_labels(self, f: torch.Tensor, k: torch.Tensor):
        """Real units -> z-scores. Use on the targets before computing the loss."""
        f_z = (f.reshape(-1, 1) - self.focal_mean) / self.focal_std
        k_z = (k - self.distortion_mean) / self.distortion_std
        return f_z, k_z

    def denormalize_labels(self, f_z: torch.Tensor, k_z: torch.Tensor):
        """z-scores -> real units."""
        f = f_z * self.focal_std + self.focal_mean
        k = k_z * self.distortion_std + self.distortion_mean
        return f, k

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------
    def freeze_backbone(self, freeze: bool = True):
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    @staticmethod
    def _split_decay(module: nn.Module):
        """Split parameters into (decay, no_decay).

        No weight decay for 1-D parameters (biases, LayerNorm / BatchNorm weights)
        and for the learned attention pooling queries.
        """
        decay, no_decay = [], []
        for name, p in module.named_parameters():
            if p.ndim <= 1 or name.endswith("queries"):
                no_decay.append(p)
            else:
                decay.append(p)
        return decay, no_decay

    def param_groups(self, lr_backbone: float, lr_head: float, weight_decay: float = 0.05):
        """Separate learning rates for backbone / head, no decay for 1-D params and queries."""
        backbone_decay, backbone_no_decay = self._split_decay(self.backbone)
        head_decay, head_no_decay = self._split_decay(self.head)
        groups = [
            {"params": backbone_decay, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": backbone_no_decay, "lr": lr_backbone, "weight_decay": 0.0},
            {"params": head_decay, "lr": lr_head, "weight_decay": weight_decay},
            {"params": head_no_decay, "lr": lr_head, "weight_decay": 0.0},
        ]
        return [g for g in groups if len(g["params"]) > 0]


def build_model(pretrained: bool = True, **kwargs) -> KannalaBrandtMobileViTv2:
    return KannalaBrandtMobileViTv2(pretrained=pretrained, **kwargs)


# ================= loss =================
"""Loss for Kannala-Brandt parameter regression.

total = grid_loss + 0.2 * parameter_loss

grid_loss
---------
A 32x32 grid of points is laid over the distorted (fisheye) image. Each grid
point is lifted to a 3D ray with the GROUND TRUTH Kannala-Brandt camera
(no gradient, the ground truth is constant), then projected back into the
image with the PREDICTED camera. If the prediction is perfect, every point
lands exactly where it started. The loss is the L1 distance between the
predicted and the ground truth grid points, with coordinates normalized to
[0, 1] (x / width, y / height). Only the 32x32 grid intersections are used,
not every pixel.

Kannala-Brandt projection of a ray at incident angle theta:
    r(theta) = f * (theta + k1*theta^3 + k2*theta^5 + k3*theta^7 + k4*theta^9)
    point    = principal_point + r(theta) * (cos(phi), sin(phi))

parameter_loss
--------------
Smooth L1 between predicted and ground truth (f, k1..k4) in z-score space
(the model output space), so f and k have comparable scales.

Conventions
-----------
- f is in pixels of an image of size `image_size` = (height, width).
  The loss is computed in normalized [0, 1] coordinates, so any resolution
  works as long as f and image_size refer to the same image.
- Continuous pixel coordinates: the image spans [0, width] x [0, height].
- Principal point defaults to the image center (width / 2, height / 2).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Kannala-Brandt camera geometry
# ---------------------------------------------------------------------------
def kannala_brandt_radius(theta: torch.Tensor, f: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Distorted radius in pixels.

    theta: (B, P) incident angles in radians
    f:     (B, 1) focal length in pixels
    k:     (B, 4) distortion coefficients k1..k4
    returns (B, P)
    """
    theta2 = theta * theta
    # Horner form of 1 + k1*t^2 + k2*t^4 + k3*t^6 + k4*t^8
    polynomial = 1 + theta2 * (k[:, 0:1] + theta2 * (k[:, 1:2] + theta2 * (k[:, 2:3] + theta2 * k[:, 3:4])))
    return f * theta * polynomial


@torch.no_grad()
def unproject_points(points: torch.Tensor, f: torch.Tensor, k: torch.Tensor,
                     principal_point: torch.Tensor, max_incident_angle: float,
                     monotonic_samples: int = 512, bisection_steps: int = 40):
    """Lift image points to rays (incident angle + in-plane direction).

    Solves r(theta) = |point - principal_point| for theta by bisection on the
    interval where r(theta) is monotonically increasing.

    points:          (P, 2) pixel coordinates (shared by the whole batch)
    f, k:            (B, 1), (B, 4)
    principal_point: (B, 2) pixels
    returns theta (B, P), direction (B, P, 2) unit vectors, valid (B, P) bool
    """
    offset = points.unsqueeze(0) - principal_point.unsqueeze(1)          # (B, P, 2)
    radius_target = offset.norm(dim=-1)                                  # (B, P)
    direction = offset / radius_target.clamp_min(1e-8).unsqueeze(-1)     # (B, P, 2)

    # Largest theta for which r(theta) is still increasing (inverse is unique).
    theta_samples = torch.linspace(0, max_incident_angle, monotonic_samples,
                                   device=points.device, dtype=points.dtype)
    radius_samples = kannala_brandt_radius(theta_samples.expand(f.shape[0], -1), f, k)  # (B, S)
    increasing = (radius_samples[:, 1:] - radius_samples[:, :-1]) > 0
    monotonic_count = torch.cumprod(increasing.to(torch.int64), dim=1).sum(dim=1, keepdim=True)  # (B, 1)
    theta_limit = theta_samples[monotonic_count.squeeze(1)].unsqueeze(1)                       # (B, 1)
    radius_limit = torch.gather(radius_samples, 1, monotonic_count)                            # (B, 1)

    valid = radius_target <= radius_limit                                # (B, P)

    low = torch.zeros_like(radius_target)
    high = theta_limit.expand_as(radius_target).clone()
    for _ in range(bisection_steps):
        middle = 0.5 * (low + high)
        too_small = kannala_brandt_radius(middle, f, k) < radius_target
        low = torch.where(too_small, middle, low)
        high = torch.where(too_small, high, middle)
    theta = 0.5 * (low + high)
    return theta, direction, valid


def project_rays(theta: torch.Tensor, direction: torch.Tensor, f: torch.Tensor,
                 k: torch.Tensor, principal_point: torch.Tensor) -> torch.Tensor:
    """Project rays into the image with a Kannala-Brandt camera (differentiable).

    returns (B, P, 2) pixel coordinates
    """
    radius = kannala_brandt_radius(theta, f, k)                          # (B, P)
    return principal_point.unsqueeze(1) + radius.unsqueeze(-1) * direction


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
class KannalaBrandtLoss(nn.Module):
    def __init__(self, image_size=(256, 256), grid_size: int = 32,
                 parameter_weight: float = 0.2, smooth_l1_beta: float = 1.0,
                 max_incident_angle: float = math.radians(120),
                 monotonic_samples: int = 512, bisection_steps: int = 40):
        """
        image_size:         (height, width) of the image f is expressed in
        grid_size:          number of grid lines per axis (grid_size x grid_size points)
        parameter_weight:   weight of the smooth L1 parameter loss
        smooth_l1_beta:     beta of smooth L1 (in z-score units)
        max_incident_angle: largest ray angle from the optical axis considered
                            (120 deg covers lenses up to 240 deg field of view)
        """
        super().__init__()
        self.image_height, self.image_width = image_size
        self.parameter_weight = parameter_weight
        self.smooth_l1_beta = smooth_l1_beta
        self.max_incident_angle = max_incident_angle
        self.monotonic_samples = monotonic_samples
        self.bisection_steps = bisection_steps

        # Grid intersections in normalized [0, 1] coordinates, (P, 2) as (x, y).
        lines = torch.linspace(0.0, 1.0, grid_size)
        grid_y, grid_x = torch.meshgrid(lines, lines, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)
        self.register_buffer("grid_normalized", grid, persistent=False)
        self.register_buffer("image_scale", torch.tensor([float(self.image_width), float(self.image_height)]),
                             persistent=False)

    def _default_principal_point(self, batch_size: int, device, dtype) -> torch.Tensor:
        center = torch.tensor([self.image_width / 2.0, self.image_height / 2.0], device=device, dtype=dtype)
        return center.expand(batch_size, 2)

    def grid_loss(self, f_pred: torch.Tensor, k_pred: torch.Tensor,
                  f_true: torch.Tensor, k_true: torch.Tensor,
                  principal_point: torch.Tensor = None) -> torch.Tensor:
        """L1 on the 32x32 grid points in normalized [0, 1] coordinates.

        All inputs in real units: f (B,) or (B, 1) in pixels, k (B, 4).
        """
        # Float32 for the polynomial (theta^9) even under mixed precision.
        f_pred = f_pred.float().reshape(-1, 1)
        k_pred = k_pred.float()
        f_true = f_true.float().reshape(-1, 1)
        k_true = k_true.float()
        batch_size = f_true.shape[0]

        image_scale = self.image_scale.to(f_true.device)
        grid_pixels = self.grid_normalized.to(f_true.device) * image_scale   # (P, 2)
        if principal_point is None:
            principal_point = self._default_principal_point(batch_size, f_true.device, torch.float32)
        principal_point = principal_point.float()

        theta, direction, valid = unproject_points(
            grid_pixels, f_true, k_true, principal_point, self.max_incident_angle,
            self.monotonic_samples, self.bisection_steps)

        projected = project_rays(theta, direction, f_pred, k_pred, principal_point)  # (B, P, 2)

        # Normalize to [0, 1] before the L1.
        projected_normalized = projected / image_scale
        target_normalized = self.grid_normalized.to(f_true.device).unsqueeze(0).expand_as(projected_normalized)

        error = (projected_normalized - target_normalized).abs().mean(dim=-1)  # (B, P)
        valid = valid.to(error.dtype)
        return (error * valid).sum() / valid.sum().clamp_min(1.0)

    def parameter_loss(self, f_pred_z: torch.Tensor, k_pred_z: torch.Tensor,
                       f_true_z: torch.Tensor, k_true_z: torch.Tensor) -> torch.Tensor:
        """Smooth L1 on (f, k1..k4) in z-score space."""
        prediction = torch.cat([f_pred_z.reshape(-1, 1), k_pred_z], dim=1).float()
        target = torch.cat([f_true_z.reshape(-1, 1), k_true_z], dim=1).float()
        return F.smooth_l1_loss(prediction, target, beta=self.smooth_l1_beta)

    def forward(self, output: dict, f_true: torch.Tensor, k_true: torch.Tensor,
                model: nn.Module, principal_point: torch.Tensor = None) -> dict:
        """
        output:  model(images), z-scores {"f": (B, 1), "k": (B, 4)}
        f_true:  (B,) or (B, 1) ground truth focal length in pixels
        k_true:  (B, 4) ground truth k1..k4
        model:   provides normalize_labels / denormalize_labels (label stats buffers)
        returns {"loss", "grid_loss", "parameter_loss"}
        """
        f_true = f_true.reshape(-1, 1)
        f_pred, k_pred = model.denormalize_labels(output["f"], output["k"])
        f_true_z, k_true_z = model.normalize_labels(f_true, k_true)

        grid = self.grid_loss(f_pred, k_pred, f_true, k_true, principal_point)
        parameter = self.parameter_loss(output["f"], output["k"], f_true_z, k_true_z)
        total = grid + self.parameter_weight * parameter
        return {"loss": total, "grid_loss": grid.detach(), "parameter_loss": parameter.detach()}


# ===================================================================
import torch.nn as nn


class Wrapped(nn.Module):
    """Model -> one (B, 5) z-score tensor in this script's order [k1, k2, k3, k4, f].
    Input already in [0, 1]: the model applies the backbone normalization itself."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        o = self.net(x)
        return torch.cat([o["k"], o["f"]], dim=1)


net = KannalaBrandtMobileViTv2(backbone_name=CONFIG["model_name"], pretrained=True)   # 0.75 backbone
net.set_label_stats(stats["fx"]["mean"], stats["fx"]["std"],
                    [stats[c]["mean"] for c in ("k1", "k2", "k3", "k4")],
                    [stats[c]["std"] for c in ("k1", "k2", "k3", "k4")])          # train-split statistics
# ---------------------------------------------------------------- ablation switches
class MlpOnlyBlock(nn.Module):
    """MobileViTv2 LinearTransformerBlock without its self-attention branch: x + MLP(norm(x)).
    Keeps the pretrained norm2 / mlp weights under the same names (as MobileViTv2-0.75 run_6)."""
    def __init__(self, blk):
        super().__init__()
        self.norm2, self.mlp, self.drop_path2 = blk.norm2, blk.mlp, blk.drop_path2

    def forward(self, x, x_prev=None):
        return x + self.drop_path2(self.mlp(self.norm2(x)))


def remove_attention(m):
    blocks = [(n, b) for n, b in m.named_modules() if type(b).__name__ == "LinearTransformerBlock"]
    for n, b in blocks:
        parent, _, child = n.rpartition(".")
        setattr(m.get_submodule(parent) if parent else m, child, MlpOnlyBlock(b))
    return len(blocks)


class MeanPooling(nn.Module):
    """Replaces AttentionPooling: the mean of the tokens, the same vector for the f and the k head."""
    def __init__(self, num_queries: int = 2):
        super().__init__()
        self.num_queries = num_queries

    def forward(self, tokens, return_attn: bool = False):
        z = tokens.mean(dim=1, keepdim=True).expand(-1, self.num_queries, -1)    # (B, Q, D)
        return (z, None) if return_attn else z


if CONFIG["no_attention"]:
    n_before = sum(p.numel() for p in net.parameters())
    n_blocks = remove_attention(net.backbone)
    assert n_blocks > 0, "no LinearTransformerBlock found: no_attention only applies to MobileViTv2"
    net.head.pool = MeanPooling(2)
    print(f"no attention: {n_blocks} backbone blocks MLP-only + mean pooling head | "
          f"{n_before / 1e6:.3f}M -> {sum(p.numel() for p in net.parameters()) / 1e6:.3f}M params", flush=True)
print("loss:", "parameter (Smooth L1 on the 5 z-scored parameters, no grid term)" if CONFIG["param_loss"]
      else "grid L1 in [0, 1] + 0.2 x Smooth L1", flush=True)
# zero-start output layers: the model begins by predicting the mean lens (z = 0)
for lin in [m for m in net.head.modules() if isinstance(m, nn.Linear) and m.out_features in (1, 4, 5)]:
    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
model = Wrapped(net).to(DEVICE)
cfg = net.backbone.pretrained_cfg
IMG_MEAN = torch.zeros(1, 3, 1, 1, device=DEVICE)      # normalization happens inside the model
IMG_STD = torch.ones(1, 3, 1, 1, device=DEVICE)
N_PARAMS = sum(p.numel() for p in model.parameters())
head_ids = {id(p) for p in net.head.parameters()}
KB_LOSS = KannalaBrandtLoss(image_size=(640, 640)).to(DEVICE)
print(f"model {CONFIG['model_name']}: {N_PARAMS / 1e6:.3f}M params | pretrained mean/std {cfg['mean']} {cfg['std']}",
      flush=True)


def macs(m):
    from torch.utils.flop_counter import FlopCounterMode
    m.eval()
    flags = [q.requires_grad for q in m.parameters()]
    for q in m.parameters():  # module tracker fails on attention-pooling params otherwise
        q.requires_grad_(False)
    try:
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(torch.zeros(1, 3, CONFIG["img_size"], CONFIG["img_size"], device=DEVICE))
        n = fc.get_total_flops() / 2
    except Exception as e:
        print("MAC count failed:", repr(e), flush=True)
        n = float("nan")
    finally:
        for q, f in zip(m.parameters(), flags):
            q.requires_grad_(f)
    return n


GMACS = macs(model) / 1e9
print(f"{GMACS:.3f} GMAC at {CONFIG['img_size']}", flush=True)


# ---------------------------------------------------------------- loss
def kb_terms(pred_z, y_real):
    """Loss terms: grid (L1, [0, 1] coordinates) and 0.2 x smooth L1 on z-scores."""
    pred_z = pred_z.float()
    true_z = (y_real - MEAN5) / STD5
    if CONFIG.get("param_loss"):      # baseline models' loss: Smooth L1 on the parameters only, grid term logged as 0
        return pred_z.new_zeros(()), F.smooth_l1_loss(pred_z, true_z)
    p = pred_z * STD5 + MEAN5
    grid = KB_LOSS.grid_loss(p[:, 4], p[:, :4], y_real[:, 4], y_real[:, :4])
    param = KB_LOSS.parameter_loss(pred_z[:, 4], pred_z[:, :4], true_z[:, 4], true_z[:, :4])
    return grid, KB_LOSS.parameter_weight * param


def loss_fn(pred_z, y_real):
    grid, param = kb_terms(pred_z, y_real)
    return grid + param, grid.detach()


# ---------------------------------------------------------------- batches + GPU augmentation
def to_input(xb_u8, train):
    x = xb_u8.to(DEVICE, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if train:
        B = x.shape[0]
        u = lambda lo, hi: torch.empty(B, 1, 1, 1, device=DEVICE).uniform_(lo, hi)
        x = x * u(0.7, 1.3)                                                            # brightness
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * u(0.7, 1.3) + m                                                  # contrast
        g = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = g + (x - g) * u(0.7, 1.3)                                                  # saturation
        gray = torch.rand(B, 1, 1, 1, device=DEVICE) < 0.05
        x = torch.where(gray, g.expand_as(x), x)                                       # grayscale 5%
        blur = torch.rand(B, device=DEVICE) < 0.3
        if blur.any():                                                                 # Gaussian blur 30%
            s = float(np.random.uniform(0.1, 2.0))
            k = torch.arange(5, device=DEVICE, dtype=torch.float32) - 2
            k = torch.exp(-k * k / (2 * s * s)); k = (k / k.sum())
            kk = (k[:, None] * k[None, :]).expand(3, 1, 5, 5)
            x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="reflect"), kk, groups=3)
        x = x.clamp(0, 1)
    return (x - IMG_MEAN) / IMG_STD


def batches(split, train):
    """Yields (uint8 batch, labels) with one batch prepared ahead in a thread."""
    X, n = DATA[split][0], len(DATA[split][0])
    idx = np.random.permutation(n) if train else np.arange(n)
    stop = n - n % CONFIG["batch"] if train else n
    q = queue.Queue(maxsize=3)

    def work():
        for i in range(0, stop, CONFIG["batch"]):
            j = idx[i:i + CONFIG["batch"]]
            q.put((torch.from_numpy(X[j]).pin_memory(), Y[split][j]))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


@torch.no_grad()
def predict(m, split):
    m.eval(); out = []
    for xb, _ in batches(split, False):
        xin = to_input(xb, False)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(m(xin).float())
    return torch.cat(out) * STD5 + MEAN5                                               # real units (N, 5)


@torch.no_grad()
def split_loss(p, y):
    """Loss of a whole split from its predictions in real units, split into its two terms."""
    y = y.to(DEVICE)
    grid, param = kb_terms((p - MEAN5) / STD5, y)
    return {"loss": float(grid + param), "grid_term": float(grid), "param_term": float(param)}


def make_scorer(split):
    _, lab, src, files = DATA[split]
    return Scorer(zip_or_dir_reader(src, files), len(files), Y[split].numpy(), SCORE_DEVICE)


# ---------------------------------------------------------------- train
SCORE_DEVICE = "cuda:1" if torch.cuda.device_count() > 1 else DEVICE      # the second T4 is free: score there
dev_scorer = make_scorer("val")
scorer_check = check_scorer(dev_scorer)
groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "base_lr": CONFIG["lr"]},
          {"params": [p for p in model.parameters() if id(p) in head_ids], "base_lr": CONFIG["lr_head"]}]
opt = torch.optim.AdamW(groups, lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
scaler = torch.amp.GradScaler("cuda")
steps_per_epoch = len(DATA["train"][0]) // CONFIG["batch"]
total, warm = steps_per_epoch * CONFIG["epochs"], steps_per_epoch * CONFIG["warmup_epochs"]


def lr_factor(step):
    if step < warm:
        return step / max(1, warm)
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def save(path, epoch, val_psnr):
    torch.save({"model": model.state_dict(), "epoch": epoch, "val_psnr": val_psnr, "config": CONFIG,
                "model_name": CONFIG["model_name"], "model_class": "KannalaBrandtMobileViTv2", "outputs": ["k1", "k2", "k3", "k4", "f"],
                "mean5": MEAN5.cpu(), "std5": STD5.cpu(), "pretrained_cfg": dict(cfg)}, path)


(WORK / "dev_predictions").mkdir(exist_ok=True)
best, best_ep, bad, step, hist, ep_times, stop_reason = -float("inf"), 0, 0, 0, [], [], "all epochs"
print(f"training starts at {hours():.2f} h | Dev PSNR on {SCORE_DEVICE}", flush=True)
for epoch in range(1, CONFIG["epochs"] + 1):
    if ep_times and hours() + 1.15 * max(ep_times[-3:]) / 3600 > CONFIG["train_stop_h"]:
        stop_reason = f"time limit before epoch {epoch} ({hours():.2f} h)"; print("   ", stop_reason); break
    model.train(); t0 = time.time(); run, run_g, nb, cut = 0.0, 0.0, 0, False
    for xb, yb in batches("train", True):
        if hours() > CONFIG["hard_stop_h"] - 0.4:
            cut = True; break
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_factor(step)
        xin = to_input(xb, True)                                                       # fp32 augmentation
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(xin)
        loss, gterm = loss_fn(out, yb.to(DEVICE))                                      # fp32 loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        run += loss.item(); run_g += gterm.item(); nb += 1; step += 1
    p_val = predict(model, "val"); vl = split_loss(p_val, Y["val"])
    p_tr = predict(model, "train")                                                     # eval mode, no augmentation
    tl = split_loss(p_tr, Y["train"]); del p_tr
    t1 = time.time(); pv = p_val.cpu().numpy()
    np.save(WORK / "dev_predictions" / f"epoch_{epoch:03d}.npy", pv)
    vs = summary(*dev_scorer(pv), pv, Y["val"].numpy()); psnr_s = time.time() - t1
    dt = time.time() - t0; ep_times.append(dt)
    hist.append({"epoch": epoch, "train_loss": run / max(nb, 1), "train_grid_term": run_g / max(nb, 1),
                 "train_param_term": (run - run_g) / max(nb, 1), "train_eval_loss": tl["loss"],
                 "val_loss": vl["loss"], "val_grid_term": vl["grid_term"], "val_param_term": vl["param_term"],
                 **{f"val_{k}": v for k, v in vs.items()}, "lr": opt.param_groups[0]["lr"],
                 "seconds": dt, "psnr_seconds": psnr_s, "hours": hours()})
    pd.DataFrame(hist).to_csv(WORK / "history.csv", index=False)
    save(WORK / "last.pt", epoch, vs["psnr_mean"])
    flag = ""
    if vs["psnr_mean"] > best:
        best, best_ep, bad = vs["psnr_mean"], epoch, 0
        save(WORK / "best.pt", epoch, best); flag = " *"
    else:
        bad += 1
    print(f"[{epoch:03d}/{CONFIG['epochs']}] train loss {run / max(nb, 1):.4f} | dev loss {vl['loss']:.4f} | dev PSNR "
          f"{vs['psnr_mean']:.3f} dB SSIM {vs['ssim_mean']:.4f} failed {vs['failed']} | {dt:.0f}s (PSNR {psnr_s:.0f}s) | "
          f"{hours():.2f} h{flag}", flush=True)
    if cut:
        stop_reason = f"hard time limit inside epoch {epoch} ({hours():.2f} h)"; print("   ", stop_reason); break
    if bad >= CONFIG["patience"]:
        stop_reason = f"early stop at epoch {epoch} ({CONFIG['patience']} epochs without a better Dev PSNR)"
        print("   ", stop_reason); break
train_h = hours()
print(f"best epoch {best_ep}, Dev PSNR {best:.3f} dB | training ended at {train_h:.2f} h", flush=True)


# ---------------------------------------------------------------- test + files
model.load_state_dict(torch.load(WORK / "best.pt", map_location=DEVICE)["model"])
p_test = predict(model, "test")
ts = {"loss": split_loss(p_test, Y["test"])["loss"], **write_test_files(make_scorer("test"), DATA["test"][1],
                                                                        p_test.cpu().numpy(), WORK)}
print(f"TEST {ts}", flush=True)
lat = measure_latency(model, CONFIG["img_size"], DEVICE)
plot_history(hist, best_ep, CONFIG["run_name"], WORK / "training_curves.png")
json.dump({"run_name": CONFIG["run_name"], "model": CONFIG["model_name"], "params": N_PARAMS, "gmac": GMACS,
           "img_size": CONFIG["img_size"], "best_epoch": best_ep, "epochs_run": len(hist), "stop_reason": stop_reason,
           "selected_on": "dev PSNR (mean)", "best_dev_psnr": best, "test": ts, "latency": lat,
           "scorer_check_max_diff": scorer_check, "gpu": torch.cuda.get_device_name(0), "train_hours": train_h,
           "total_hours": hours(), "smoke": SMOKE, "config": CONFIG}, open(WORK / "metrics.json", "w"), indent=2)
print(f"done at {hours():.2f} h | files: {sorted(p.name for p in WORK.iterdir())}", flush=True)
