"""
Generates the Kaggle training notebooks.

Emits one notebook per TinyViT variant for the size-vs-accuracy ablation. Hyperparameters are
IDENTICAL across variants (same batch/lr/epochs/seed) so the only independent variable is model
capacity — that's what makes the comparison publishable.

Usage:
    python scripts/build_notebook.py            # all variants
    python scripts/build_notebook.py 5m 11m     # just these
"""
import sys
from pathlib import Path
import nbformat as nbf

# variant key -> (timm name, human label, param count for the header, output filename)
VARIANTS = {
    "5m":  ("tiny_vit_5m_224.dist_in22k_ft_in1k",  "TinyViT-5M",  "5.1M",  "phase2_tinyvit_5m_train.ipynb"),
    "11m": ("tiny_vit_11m_224.dist_in22k_ft_in1k", "TinyViT-11M", "10.6M", "phase2_tinyvit_11m_train.ipynb"),
    # 21m keeps the original filename — it's the baseline already referenced by the README
    "21m": ("tiny_vit_21m_224.dist_in22k_ft_in1k", "TinyViT-21M", "20.6M", "phase2_tinyvit_train.ipynb"),
    # TinyCNN, the ESP32-deployable arm of the ablation. Two input sizes on purpose:
    #   tinycnn224 = same resolution as TinyViT -> isolates architecture + pretraining
    #   tinycnn160 = the actual deployment config -> the extra delta is resolution alone
    "tinycnn160": ("tinycnn", "TinyCNN-160", "0.29M", "phase2_tinycnn_160_train.ipynb"),
    "tinycnn224": ("tinycnn", "TinyCNN-224", "0.29M", "phase2_tinycnn_224_train.ipynb"),
    # ResNet-18: the stock-CNN reference point. Its 11.2M params sit almost exactly on
    # TinyViT-11M (10.6M), so this arm is architecture-vs-architecture at matched capacity --
    # and it keeps the TinyViT hyperparameters unchanged, since it is pretrained too.
    "resnet18": ("resnet18.a1_in1k", "ResNet-18", "11.2M", "phase2_resnet18_train.ipynb"),
    # Loss study (2026-10-31): same TinyViT-21M and recipe as the baseline, only the loss changes to
    # the grid reprojection loss (scripts/curv_loss.py) -> isolates the loss.
    "21m_curv": ("tiny_vit_21m_224.dist_in22k_ft_in1k", "TinyViT-21M + grid loss", "20.6M",
                 "phase2_tinyvit_21m_curv_train.ipynb"),
    # DINOv2 ViT-S/14 (registers), full 12 blocks, attention pooling head (scripts/model_dino.py),
    # same grid loss. Backbone / head learning rates from the team's proposal.
    "dino_s14": ("dinov2_s14", "DINOv2 ViT-S/14 + grid loss", "23.1M", "phase2_dinov2_s14_train.ipynb"),
    # v3 panorama A/B test (2026-10-31): the same DINOv2 + grid loss on v3 dataset A (15k flat + 35k
    # panorama squares) and B (50k flat), up to 100 epochs with early stopping and a time budget
    "dino_s14_v3A": ("dinov2_s14", "DINOv2 ViT-S/14 + grid loss, v3 A (with panorama)", "23.1M",
                     "phase2_dinov2_s14_v3A_train.ipynb"),
    "dino_s14_v3B": ("dinov2_s14", "DINOv2 ViT-S/14 + grid loss, v3 B (flat only)", "23.1M",
                     "phase2_dinov2_s14_v3B_train.ipynb"),
    # TinyViT-21M + grid loss on v3 C (2026-11-01: every flat image + every panorama square), stopping
    # rule as dino_s14_v3A
    "21m_curv_v3C": ("tiny_vit_21m_224.dist_in22k_ft_in1k", "TinyViT-21M + grid loss, v3 C (all flat + panorama)", "20.6M",
                     "phase2_tinyvit_21m_curv_v3C_train.ipynb"),
}

# per-variant CONFIG overrides. TinyCNN trains from scratch, so it needs far more epochs than the
# pretrained backbones — 15 would stop it well short of convergence and understate the comparison.
OVERRIDES = {
    "tinycnn160": {"img_size": 160, "width": 1.5, "epochs": 60, "lr": "3e-4", "patience": 12},
    "tinycnn224": {"img_size": 224, "width": 1.5, "epochs": 60, "lr": "3e-4", "patience": 12},
    "21m_curv": {"loss": '"curv"'},
    "dino_s14": {"loss": '"curv"', "lr": "3e-5", "lr_head": "6e-4"},
    "dino_s14_v3A": {"loss": '"curv"', "lr": "3e-5", "lr_head": "6e-4", "epochs": 100, "patience": 12,
                     "data_subdir": '"A"', "time_budget_h": "11.0"},
    "dino_s14_v3B": {"loss": '"curv"', "lr": "3e-5", "lr_head": "6e-4", "epochs": 100, "patience": 12,
                     "data_subdir": '"B"', "time_budget_h": "11.0"},
    "21m_curv_v3C": {"loss": '"curv"', "epochs": 100, "patience": 12, "data_subdir": '"C"', "time_budget_h": "11.0"},
}

# the CONFIG values as written in the template cell below — needed verbatim to substitute them
CONFIG_DEFAULTS = {"img_size": 224, "epochs": 15, "lr": "1e-4", "patience": 6,
                   "loss": '"smoothl1"', "lr_head": "None", "data_subdir": "None", "time_budget_h": "None"}


def _config_line(field, value):
    """Reproduce one line of the template's CONFIG dict exactly (keys pad to width 11)."""
    return f"    {field:<11}= {value},"

cells = []
SUBS = {}
MODEL_CELL = ""

# --- the "build the model" cell, one per architecture family --------------------------------
MODEL_CELL_TIMM = r"""
model = timm.create_model(CONFIG["model_name"], pretrained=True, num_classes=8)
data_cfg = timm.data.resolve_model_data_config(model)
MEAN, STD = data_cfg["mean"], data_cfg["std"]
IMG = data_cfg["input_size"][-1]
print("input:", data_cfg["input_size"], "| mean/std:", MEAN, STD)
print("params: %.1fM" % (sum(p.numel() for p in model.parameters())/1e6))
"""

# TinyCNN is defined inline (Kaggle kernels are a single file) — kept byte-identical in intent to
# scripts/model_tiny.py. Conv/BN/ReLU/Linear only, so it converts under ESP-DL for ESP32-S3.
MODEL_CELL_TINYCNN = r"""
# ---- TinyCNN: conv-only regressor sized for ESP32-S3 (see scripts/model_tiny.py) ----
# No attention / LayerNorm / GELU: ESP-DL cannot run those, so no TinyViT converts at any width.
# No global average pooling: GAP is translation-invariant, but cx,cy ARE a position — pooling
# them away makes the optical centre unrecoverable. The head flattens a 4x4 grid instead.
BASE_CHANNELS = (24, 48, 96, 160, 256)

def _round8(c):            # int8 kernels want channel counts that are multiples of 8
    return max(8, int(round(c/8))*8)

def conv_bn_relu(cin, cout, stride=1, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k//2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

def dw_sep(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, 1, 0, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

class TinyCNN(nn.Module):
    def __init__(self, num_outputs=8, width=1.0, grid=4, dropout=0.1):
        super().__init__()
        c1, c2, c3, c4, c5 = (_round8(c*width) for c in BASE_CHANNELS)
        self.features = nn.Sequential(
            conv_bn_relu(3, c1, 2),   # /2
            dw_sep(c1, c2, 2),        # /4
            dw_sep(c2, c2, 1),
            dw_sep(c2, c3, 2),        # /8
            dw_sep(c3, c3, 1),
            dw_sep(c3, c4, 2),        # /16
            dw_sep(c4, c4, 1),
            dw_sep(c4, c5, 2),        # /32
        )
        self.pool = nn.AdaptiveAvgPool2d(grid)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c5*grid*grid, num_outputs))
    def forward(self, x):
        return self.head(self.pool(self.features(x)))

IMG = CONFIG["img_size"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
data_cfg = {"input_size": (3, IMG, IMG), "mean": MEAN, "std": STD}
model = TinyCNN(width=CONFIG["width"])
print("input:", data_cfg["input_size"], "| width:", CONFIG["width"])
print("params: %.3fM  (int8 weights ~%.2f MB)" % (
    sum(p.numel() for p in model.parameters())/1e6,
    sum(p.numel() for p in model.parameters())/1e6))
# NOTE: trained from scratch — there are no pretrained weights for this net. That's the main
# accuracy cost vs the in22k-distilled TinyViT backbones, and why epochs are raised below.
"""


# DINOv2 regressor, inlined from scripts/model_dino.py (Kaggle kernels are a single file)
MODEL_CELL_DINO = (Path(__file__).with_name("model_dino.py").read_text(encoding="utf-8") + r"""

model, data_cfg = build_dino(n_blocks=12, img_size=CONFIG["img_size"], pretrained=True)
MEAN, STD = data_cfg["mean"], data_cfg["std"]
IMG = data_cfg["input_size"][-1]
print("input:", data_cfg["input_size"], "| mean/std:", MEAN, STD)
print("params: %.1fM" % (sum(p.numel() for p in model.parameters())/1e6))
""")

# grid reprojection loss + pixel metric, inlined from scripts/curv_loss.py. The pixel metric is
# reported for every variant (also smoothl1 ones), so all runs compare on the same number.
LOSS_CELL = (Path(__file__).with_name("curv_loss.py").read_text(encoding="utf-8") + r"""

_MEAN_T = torch.tensor(normalizer.mean, device=DEVICE)
_STD_T = torch.tensor(normalizer.std, device=DEVICE)

def compute_loss(out, y):
    if CONFIG["loss"] == "curv":
        return curv_loss(out, y, _MEAN_T, _STD_T)[0]
    return F.smooth_l1_loss(out.float(), y.float())

# checkpoint selection follows the training objective
SELECT = "grid_px" if CONFIG["loss"] == "curv" else "norm_loss"
print("loss:", CONFIG["loss"], "| checkpoint chosen on val", SELECT)
""")


def _sub(s: str) -> str:
    for old, new in SUBS.items():
        s = s.replace(old, new)
    return s


md = lambda s: cells.append(nbf.v4.new_markdown_cell(_sub(s.strip("\n"))))
code = lambda s: cells.append(nbf.v4.new_code_cell(_sub(s.strip("\n"))))


def build(key):
    """Build one notebook for `key`. Cell bodies below are written for 21m and token-substituted."""
    global cells, SUBS, MODEL_CELL
    model_name, label, params, filename = VARIANTS[key]
    ov = OVERRIDES.get(key, {})
    is_tiny = model_name == "tinycnn"
    is_dino = model_name == "dinov2_s14"
    cells = []
    MODEL_CELL = MODEL_CELL_TINYCNN if is_tiny else MODEL_CELL_DINO if is_dino else MODEL_CELL_TIMM
    SUBS = {
        "tiny_vit_21m_224.dist_in22k_ft_in1k": model_name,
        "TinyViT-21M": label,
        "21.2M params": f"{params} params",
        '"__VARIANT__"': f'"{key}"',
    }
    # CONFIG lines are fixed-width in the template; rewrite the ones this variant overrides.
    if is_tiny:
        SUBS['    model_name = "tinycnn",\n'] = (
            '    model_name = "tinycnn",\n'
            f'    width      = {ov["width"]},\n')
        # the header sentence is written for a timm backbone; TinyCNN needs its own
        SUBS["**Model:** `tinycnn` (timm), 0.29M params, 224×224 input, with an\n"
             "8-dim regression head (`num_classes=8`)."] = (
            f"**Model:** TinyCNN — conv-only (depthwise-separable), width {ov['width']}, "
            f"{params} params, {ov['img_size']}×{ov['img_size']} input, 8-dim regression head.\n\n"
            "Trained **from scratch** (no pretrained weights exist for it), hence "
            f"{ov['epochs']} epochs vs 15 for the TinyViT arms. Uses only Conv2d / depthwise "
            "Conv2d / BatchNorm / ReLU / Linear, so it converts under **ESP-DL** for ESP32-S3 — "
            "which no TinyViT does at any width (no attention, LayerNorm or GELU support).")
    if is_dino:
        SUBS["**Model:** `dinov2_s14` (timm), 23.1M params, 224×224 input, with an\n"
             "8-dim regression head (`num_classes=8`)."] = (
            "**Model:** DINOv2 ViT-S/14 with registers (`vit_small_patch14_reg4_dinov2.lvd142m`), all 12 "
            "blocks → attention pooling (4 learned queries over class, register and patch tokens) → "
            "FC 512 → ReLU → FC 256 → FC 8; 23.1M params, 224×224 input (16 × 16 patches of 14). "
            "Backbone learning rate 3e-5, head 6e-4.")
    if ov.get("loss") == '"curv"':
        SUBS["> **Augmentation note:**"] = (
            "> **Loss:** grid reprojection loss (after LaRecNet Eq. 8): a 32 × 32 grid of ray directions "
            "is projected through the predicted and the true lens; loss = mean pixel distance / 10 + "
            "0.3 × Huber on z-scored parameters. The checkpoint is chosen on validation pixel error.\n\n"
            "> **Augmentation note:**")
    for field, default in CONFIG_DEFAULTS.items():
        if field in ov:
            SUBS[_config_line(field, default)] = _config_line(field, ov[field])
    _emit_cells()
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    # Kaggle/papermill require a kernelspec to know which kernel to execute with.
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb["metadata"]["language_info"] = {"name": "python"}
    out = Path(__file__).parent.parent / filename
    nbf.write(nb, out)
    print(f"wrote {out.name:34s} ({label}, {len(cells)} cells)")


def _emit_cells():

    md(r"""
# Phase 2 — Fisheye Parameter Regression with TinyViT-21M

**Goal:** predict the 8 Kannala-Brandt (KB) parameters `[k1,k2,k3,k4,fx,fy,cx,cy]` from a single
640×640 fisheye frame, then **straighten** the frame with `cv2.fisheye` — fast enough for
real-time video (Stage 1 of the pipeline).

**Dataset:** `dangnguyenminhduy/fisheye-camera-intrinsics` (45k train / 2.5k val / 2.5k test,
stored as `train.zip` / `val.zip` / `test.zip` + `norm_stats.json`).

**Model:** `tiny_vit_21m_224.dist_in22k_ft_in1k` (timm), 21.2M params, 224×224 input, with an
8-dim regression head (`num_classes=8`).

### Before running
1. Add the dataset `fisheye-camera-intrinsics` to this notebook (Input panel).
2. **Settings → Accelerator: GPU T4 ×2** (NOT P100 — single P100 is sm_60, which recent torch
   builds can't run → "CUDA error: no kernel image"). The code uses both T4s via DataParallel.
3. **Settings → Internet: ON** (needed for `pip install` and pretrained weights).
4. *(for wandb dashboards)* **Add-ons → Secrets** → add `WANDB_API_KEY` **and tick "Attach to
   notebook"**. If absent, training still runs and just skips wandb logging.

> **Augmentation note:** only *photometric* augmentation is used. Geometric ops
> (flip/crop/rotate) would change the true intrinsics/distortion and corrupt labels.
""")

    code(r"""
!pip install -q -U timm wandb
""")

    code(r"""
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
import matplotlib.pyplot as plt
import timm

CONFIG = dict(
    variant    = "__VARIANT__",
    model_name = "tiny_vit_21m_224.dist_in22k_ft_in1k",
    img_size   = 224,
    batch      = 64,
    epochs     = 15,
    lr         = 1e-4,
    wd         = 0.05,
    warmup_epochs = 2,
    patience   = 6,
    num_workers = 2,
    seed       = 42,
    loss       = "smoothl1",
    lr_head    = None,
    data_subdir= None,
    time_budget_h= None,
)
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

# --- wandb (optional, graceful) -------------------------------------------------
# Provide the key as a Kaggle Secret named WANDB_API_KEY  (Add-ons -> Secrets),
# or as an env var. Never hard-code it here. If absent, logging is skipped.
USE_WANDB = True
WANDB_PROJECT = "kltn-fisheye-tinyvit"
_wkey = None
try:
    from kaggle_secrets import UserSecretsClient
    _wkey = UserSecretsClient().get_secret("WANDB_API_KEY")
except Exception:
    _wkey = os.environ.get("WANDB_API_KEY")

if USE_WANDB and _wkey:
    import wandb
    wandb.login(key=_wkey)
    # name/tag the run by variant so the 5m/11m/21m ablation is comparable in one wandb project
    wandb_run = wandb.init(project=WANDB_PROJECT, config=CONFIG, job_type="train",
                           name=f"tinyvit-{CONFIG['variant']}", tags=[CONFIG["variant"], "ablation"])
    print("wandb run:", wandb_run.url)
else:
    USE_WANDB = False
    print("wandb disabled — add a Kaggle Secret 'WANDB_API_KEY' (Add-ons -> Secrets) to enable.")
""")

    md("## 1. Locate & unzip the dataset")

    code(r"""
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp"); TEMP.mkdir(parents=True, exist_ok=True)

# --- auto-discover the dataset mount (don't hard-code the path) ---
# Kaggle usually mounts at /kaggle/input/<slug>, but the exact path can vary, and the
# zips may already be auto-extracted into train/ val/ test/ folders. Handle every case.
def find_input_dir():
    hits = glob.glob("/kaggle/input/**/norm_stats.json", recursive=True)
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
""")

    md("## 2. Label normalizer, transforms, dataset")

    code(r"""
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

class LabelNormalizer:
    def __init__(self, path):
        s = json.load(open(path))
        self.mean = np.array([s[c]["mean"] for c in LABEL_COLS], np.float32)
        self.std  = np.array([s[c]["std"]  for c in LABEL_COLS], np.float32)
        self.std  = np.where(self.std < 1e-8, 1.0, self.std)
    def normalize(self, y):   return (y - self.mean) / self.std
    def denormalize(self, y):
        if isinstance(y, torch.Tensor):
            m = torch.as_tensor(self.mean, device=y.device, dtype=y.dtype)
            s = torch.as_tensor(self.std,  device=y.device, dtype=y.dtype)
            return y*s + m
        return y*self.std + self.mean

def build_transforms(img_size, mean, std, train):
    ops = [transforms.Resize((img_size, img_size))]
    if train:
        ops += [
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 2.0))], p=0.3),
            transforms.RandomGrayscale(p=0.05),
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
print("label mean:", normalizer.mean.round(3))
print("label std :", normalizer.std.round(3))
""")

    md("## 3. Model (TinyViT-21M → 8 outputs)")

    code(MODEL_CELL + r"""

model = model.to(DEVICE)
# SINGLE GPU ONLY. nn.DataParallel leaked ~one CPU input batch of host RAM per iteration on
# Kaggle's 2xT4 and OOM-killed the kernel mid-epoch-1. A single T4 (16GB) handles batch 64 @224
# fine and matches the clean single-GPU local run. (For multi-GPU you'd need DDP, not worth it here.)
print("training on a single GPU:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu")
""")

    md("## 4. DataLoaders")

    code(r"""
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
""")

    md("## 5. Schedule + evaluation helpers")

    code(r"""
def lr_factor(step, total, warmup):
    if step < warmup: return step/max(1,warmup)
    p = (step-warmup)/max(1,total-warmup)
    return 0.5*(1+math.cos(math.pi*p))

@torch.no_grad()
def evaluate(model, loader):
    model.eval(); preds, trues = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE=="cuda")):
            out = model(x).float()
        preds.append(out.cpu()); trues.append(y)
    preds, trues = torch.cat(preds), torch.cat(trues)
    norm_loss = F.smooth_l1_loss(preds, trues).item()
    p = normalizer.denormalize(preds.numpy()); t = normalizer.denormalize(trues.numpy())
    ae = np.abs(p-t); se = (p-t)**2
    per = {c: {"mae": float(ae[:,i].mean()), "rmse": float(np.sqrt(se[:,i].mean()))}
           for i,c in enumerate(LABEL_COLS)}
    px = grid_px(torch.from_numpy(p), torch.from_numpy(t))
    return {"norm_loss": norm_loss, "per_param": per, "preds": p, "trues": t,
            "grid_px": float(px.mean()), "grid_px_median": float(px.median())}

def mae_row(m):
    return f"px {m['grid_px']:.2f} | " + " ".join(f"{c}:{m['per_param'][c]['mae']:.3f}" for c in LABEL_COLS)
""")

    md("## 5b. Loss (and the pixel metric every variant reports)")

    code(LOSS_CELL)

    md("## 6. Train")

    code(r"""
# lr_head set: the pretrained backbone gets CONFIG["lr"], the new head (everything outside
# model.backbone) gets lr_head; otherwise one learning rate for all
if CONFIG["lr_head"]:
    bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    hd = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    groups = [{"params": bb, "base_lr": CONFIG["lr"]}, {"params": hd, "base_lr": CONFIG["lr_head"]}]
else:
    groups = [{"params": list(model.parameters()), "base_lr": CONFIG["lr"]}]
opt    = torch.optim.AdamW(groups, lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE=="cuda"))

steps_per_epoch = len(train_loader)
total_steps = steps_per_epoch*CONFIG["epochs"]
warmup_steps = int(steps_per_epoch*CONFIG["warmup_epochs"])

best_val, best_epoch, bad = float("inf"), -1, 0
history = []; step = 0
CKPT = WORK/"best.pt"

for epoch in range(CONFIG["epochs"]):
    model.train(); t0 = time.time(); running = 0.0
    for bi, (x, y) in enumerate(train_loader):
        x = x.to(DEVICE, non_blocking=True); y = y.to(DEVICE, non_blocking=True)
        for g in opt.param_groups: g["lr"] = g["base_lr"]*lr_factor(step, total_steps, warmup_steps)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE=="cuda")):
            out = model(x)
        loss = compute_loss(out, y)          # fp32: the pixel term does not fit fp16 well
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        running += loss.item(); step += 1
        if bi % 150 == 0: ram(f"e{epoch+1} b{bi}/{steps_per_epoch}")
    tr = running/steps_per_epoch
    vm = evaluate(model, val_loader); dt = time.time()-t0
    print(f"[{epoch+1:02d}/{CONFIG['epochs']}] train={tr:.4f} val_norm={vm['norm_loss']:.4f} "
          f"| MAE {mae_row(vm)} ({dt:.0f}s)")
    history.append({"epoch": epoch+1, "train_loss": tr, "val_norm_loss": vm["norm_loss"],
                    "val_grid_px": vm["grid_px"], "val_per_param": vm["per_param"]})
    if USE_WANDB:
        _log = {"epoch": epoch+1, "train_loss": tr, "val/norm_loss": vm["norm_loss"],
                "val/grid_px": vm["grid_px"], "lr": opt.param_groups[0]["lr"]}
        _log.update({f"val_mae/{c}": vm["per_param"][c]["mae"] for c in LABEL_COLS})
        wandb.log(_log)
    free_mem(); ram(f"end e{epoch+1}")
    if vm[SELECT] < best_val:
        best_val, best_epoch, bad = vm[SELECT], epoch+1, 0
        sd = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save({"model": sd, "epoch": best_epoch, "val_norm_loss": best_val,
                    "model_name": CONFIG["model_name"],   # so loaders rebuild the right arch
                    "config": CONFIG, "data_cfg": data_cfg}, CKPT)
        print(f"   -> saved best.pt (val_norm={best_val:.4f})")
    else:
        bad += 1
        if bad >= CONFIG["patience"]:
            print(f"   early stop @ epoch {epoch+1}"); break
    if CONFIG["time_budget_h"] and (time.time() - T_START + 1.2 * dt) / 3600 > CONFIG["time_budget_h"]:
        print(f"   time budget reached @ epoch {epoch+1} ({(time.time() - T_START) / 3600:.1f} h)"); break

print("best epoch:", best_epoch, "best val_norm:", round(best_val,4))
""")

    md("## 7. Test evaluation + per-parameter table")

    code(r"""
ckpt = torch.load(CKPT, map_location=DEVICE)
core = model.module if isinstance(model, nn.DataParallel) else model
core.load_state_dict(ckpt["model"])

tm = evaluate(model, test_loader)
print(f"TEST norm_loss = {tm['norm_loss']:.4f} | grid pixel error mean {tm['grid_px']:.2f} px, "
      f"median {tm['grid_px_median']:.2f} px\n")
print(f"{'param':>4} | {'MAE':>10} | {'RMSE':>10}")
print("-"*32)
for c in LABEL_COLS:
    print(f"{c:>4} | {tm['per_param'][c]['mae']:>10.4f} | {tm['per_param'][c]['rmse']:>10.4f}")

# save predictions
cols = ([f"pred_{c}" for c in LABEL_COLS] + [f"true_{c}" for c in LABEL_COLS])
pred_df = pd.DataFrame(np.hstack([tm["preds"], tm["trues"]]), columns=cols)
pred_df.to_csv(WORK/"predictions.csv", index=False)
print("\nsaved predictions.csv")

if USE_WANDB:
    wandb.log({"test/norm_loss": tm["norm_loss"], "test/grid_px": tm["grid_px"],
               **{f"test_mae/{c}":  tm["per_param"][c]["mae"]  for c in LABEL_COLS},
               **{f"test_rmse/{c}": tm["per_param"][c]["rmse"] for c in LABEL_COLS}})
    wandb.summary["test_norm_loss"] = tm["norm_loss"]
""")

    md("## 8. Pred-vs-true scatter plots")

    code(r"""
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for i, c in enumerate(LABEL_COLS):
    ax = axes.flat[i]
    t, p = tm["trues"][:,i], tm["preds"][:,i]
    ax.scatter(t, p, s=4, alpha=0.3)
    lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
    ax.plot([lo,hi],[lo,hi],"r--",lw=1)
    ax.set_title(f"{c}  (MAE={tm['per_param'][c]['mae']:.3f})")
    ax.set_xlabel("true"); ax.set_ylabel("pred")
fig.suptitle("Predicted vs. ground-truth parameters (test)")
fig.tight_layout(); fig.savefig(WORK/"pred_vs_true.png", dpi=120); plt.show()
if USE_WANDB: wandb.log({"pred_vs_true": wandb.Image(str(WORK/"pred_vs_true.png"))})
""")

    md(r"""
## 9. Kannala-Brandt straightening (Stage-1 downstream)

The 8 predicted params map directly onto OpenCV's fisheye (KB) model
(`K=[[fx,0,cx],[0,fy,cy],[0,0,1]]`, `D=[k1,k2,k3,k4]`) — the same convention used to
generate the data in `scripts/distort.py`. We precompute the remap tables once and reuse them.
""")

    code(r"""
def params_to_KD(params):
    k1,k2,k3,k4,fx,fy,cx,cy = [float(v) for v in params]
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], np.float64)
    D = np.array([[k1],[k2],[k3],[k4]], np.float64)
    return K, D

def build_undistort_maps(params, size=640, fov_deg=150.0, f_new=None):
    # Output pinhole Knew with an isotropic focal sized to a FIXED field of view:
    # f_new = (size/2)/tan(fov_deg/2). Every output spans the same angular range -> consistent input
    # for a downstream model, and keeps the left/right periphery instead of cropping it. Avoids
    # estimateNewCameraMatrixForUndistortRectify (unstable). fov_deg: larger=more sides+black corners
    # (content smaller), ~180 deg is degenerate (flat image can't hold it). Camera is fixed in video.
    K, D = params_to_KD(params)
    if f_new is None: f_new = (size/2.0)/np.tan(np.radians(fov_deg/2.0))
    Knew = np.array([[f_new,0,size/2.0],[0,f_new,size/2.0],[0,0,1.0]], np.float64)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Knew, (size,size), cv2.CV_16SC2)
    return m1, m2

def straighten(frame, params, size=640, fov_deg=150.0, f_new=None):
    m1, m2 = build_undistort_maps(params, size, fov_deg, f_new)
    return cv2.remap(frame, m1, m2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

# Triptych: input fisheye | undistorted (pred params) | undistorted (GT params)
test_dir = SPLIT_DIRS["test"]
test_df = pd.read_csv(test_dir/"labels.csv")
idxs = np.random.default_rng(0).choice(len(test_df), 4, replace=False)
fig, axes = plt.subplots(len(idxs), 3, figsize=(12, 4*len(idxs)))
for r, idx in enumerate(idxs):
    fn = test_df.iloc[idx]["filename"]
    bgr = cv2.imread(str(test_dir/"images"/fn))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gt   = test_df.iloc[idx][LABEL_COLS].to_numpy(np.float32)
    pred = tm["preds"][idx]   # test loader is unshuffled -> aligned with test_df row order
    for c, (img, title) in enumerate([
        (rgb, "input fisheye"),
        (cv2.cvtColor(straighten(bgr, pred), cv2.COLOR_BGR2RGB), "undistort (pred)"),
        (cv2.cvtColor(straighten(bgr, gt),   cv2.COLOR_BGR2RGB), "undistort (GT)"),
    ]):
        axes[r,c].imshow(img); axes[r,c].set_title(title); axes[r,c].axis("off")
fig.tight_layout(); fig.savefig(WORK/"undistort_samples.png", dpi=110); plt.show()
if USE_WANDB: wandb.log({"undistort_samples": wandb.Image(str(WORK/"undistort_samples.png"))})
""")

    md("## 10. Real-time / FPS benchmark")

    code(r"""
core.eval()
x = torch.randn(1, 3, IMG, IMG, device=DEVICE)
frame = np.random.randint(0,255,(640,640,3),np.uint8)
m1, m2 = build_undistort_maps([0,0,0,0.005,250,250,320,320])

def sync():
    if DEVICE=="cuda": torch.cuda.synchronize()

with torch.no_grad():
    for _ in range(10):
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE=="cuda")): core(x)
    sync(); t0=time.time()
    for _ in range(100):
        with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE=="cuda")): core(x)
    sync(); model_ms=(time.time()-t0)/100*1000

for _ in range(10): cv2.remap(frame,m1,m2,interpolation=cv2.INTER_LINEAR)
t0=time.time()
for _ in range(100): cv2.remap(frame,m1,m2,interpolation=cv2.INTER_LINEAR)
remap_ms=(time.time()-t0)/100*1000

fps = {
  "model_ms": round(model_ms,2), "model_fps": round(1000/model_ms,1),
  "remap_ms": round(remap_ms,3), "remap_fps": round(1000/remap_ms,1),
  "video_per_frame_fps (maps precomputed)": round(1000/remap_ms,1),
  "predict_every_frame_fps": round(1000/(model_ms+remap_ms),1),
}
print(json.dumps(fps, indent=2))
print("\nVideo path: predict once -> reuse maps -> only remap per frame "
      f"=> ~{fps['remap_fps']:.0f} FPS (model is the bottleneck if predicting per-frame).")
if USE_WANDB: wandb.log({f"fps/{k}": v for k, v in fps.items() if isinstance(v, (int, float))})
""")

    md("## 11. Save metrics summary")

    code(r"""
summary = {
  "best_epoch": best_epoch,
  "selected_on": SELECT,
  "best_val": best_val,
  "test_norm_loss": tm["norm_loss"],
  "test_grid_px": tm["grid_px"],
  "test_grid_px_median": tm["grid_px_median"],
  "test_per_param": tm["per_param"],
  "fps": fps,
  "config": CONFIG,
}
json.dump(summary, open(WORK/"metrics.json","w"), indent=2)
print("artifacts in /kaggle/working:")
for f in ["best.pt","predictions.csv","pred_vs_true.png","undistort_samples.png","metrics.json"]:
    p = WORK/f
    print(f"  {f:24s} {'OK' if p.exists() else 'MISSING':>8}")

if USE_WANDB:
    wandb.save(str(WORK/"metrics.json"))
    wandb.save(str(WORK/"predictions.csv"))
    wandb.finish()
    print("wandb run finished.")
""")



if __name__ == "__main__":
    keys = sys.argv[1:] or list(VARIANTS)
    unknown = [k for k in keys if k not in VARIANTS]
    if unknown:
        sys.exit(f"unknown variant(s) {unknown}; choose from {list(VARIANTS)}")
    for k in keys:
        build(k)
