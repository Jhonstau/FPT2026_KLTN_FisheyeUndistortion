# MobileViTv2-0.75 run_6 (2026-11-29): ablation of run_5 with the self-attention branch of every transformer
# block removed (block = x + MLP(norm(x))); everything else as run_5.
#
# MobileViTv2-0.75 run_5 (2026-11-27): run_1 re-run with every loss logged per epoch (training and Dev loss,
# grid and Huber terms, training split scored in eval mode); training unchanged.
#
# Light Kannala-Brandt regressors on the dataset (2026-11-26): MobileNetV4-Conv-Small, EfficientViT-B0 and
# MobileViTv2-0.75, each under 5M parameters, ImageNet-pretrained (timm), one per Kaggle account.
#
# Output: 5 numbers [k1, k2, k3, k4, f] (z-scored with the training split's norm_stats.json). No 12 radii, no
# least-squares layer: the network outputs the Kannala-Brandt parameters directly. In the dataset fx = fy and
# cx = cy = 320 always, so f stands for both focal lengths and the centre is fixed at (320, 320).
#
# Loss: grid reprojection loss after LaRecNet's global curvature constraint (Eq. 8): a 32 x 32 grid of ray
# directions (32 angles from the axis x 32 around it) is projected through the predicted and the true lens with
# the Kannala-Brandt formula; loss = mean pixel distance / 10 + 0.3 x Huber on the z-scored parameters. Same as
# scripts/curv_loss.py and the TinyViT-21M / DINOv2 runs, so the grid pixel error is directly comparable.
#
# Head: each model's standard pretrained head (global average pooling -> linear), no attention pooling.
#
# Data: every image is decoded ONCE from the zips into a 224 x 224 RGB uint8 array in RAM (about 10.5 GB).
# The older notebooks decoded every JPEG on every epoch (6-7 min per epoch), which cannot fit 150 epochs into
# Kaggle's 12 h limit. Photometric augmentation runs on the GPU; no geometric augmentation (it would change
# the lens labels).
#
# Time limits: Kaggle kills a run at 12 h and drops its outputs. An epoch is only started if it is predicted to
# end before CONFIG["train_stop_h"]; a batch loop that still runs past CONFIG["hard_stop_h"] - 0.1 h is cut
# short. Test evaluation and all files are then written before CONFIG["hard_stop_h"] (11.5 h). best.pt,
# last.pt and history.csv are also rewritten after every epoch.
#
# Local smoke test: FISH_INPUT=<dir with D/norm_stats.json and D/{train,val,test}/{labels.csv,images/}>
# FISH_WORK=<out dir> FISH_SMOKE=1 python kernel_light_kb.py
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
    run_name="MobileViTv2-0.75 run_6",
    no_attention=True,
    model_name="mobilevitv2_075.cvnets_in1k",
    img_size=224,
    batch=64,
    epochs=150,
    lr=3e-4,              # pretrained backbone
    lr_head=3e-3,         # new 5-output linear head (10x)
    wd=0.05,
    warmup_epochs=3,
    patience=30,          # epochs without a better val grid px; cosine LR improves late, so not too short
    seed=42,
    data_subdir="D",
    train_stop_h=11.25,   # do not start an epoch that would end after this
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
model = timm.create_model(CONFIG["model_name"], pretrained=True, num_classes=5).to(DEVICE)


class MlpOnlyBlock(torch.nn.Module):
    """MobileViTv2 LinearTransformerBlock without its self-attention branch: x + MLP(norm(x)).
    Keeps the pretrained norm2 / mlp weights under the same names."""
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


if CONFIG["no_attention"]:
    n_before = sum(p.numel() for p in model.parameters())
    n_blocks = remove_attention(model)
    assert n_blocks > 0, "no LinearTransformerBlock found: no_attention only applies to MobileViTv2"
    print(f"attention removed from {n_blocks} blocks: {n_before / 1e6:.3f}M -> "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.3f}M params", flush=True)
# zero-start output layer: every model begins by predicting the mean lens (z = 0) instead of a random lens
# hundreds of pixels off (MobileNetV4's wide 1280-channel head made the random start ~110 px in the smoke test)
torch.nn.init.zeros_(model.get_classifier().weight); torch.nn.init.zeros_(model.get_classifier().bias)
cfg = model.pretrained_cfg
IMG_MEAN = torch.tensor(cfg["mean"], device=DEVICE).view(1, 3, 1, 1)
IMG_STD = torch.tensor(cfg["std"], device=DEVICE).view(1, 3, 1, 1)
N_PARAMS = sum(p.numel() for p in model.parameters())
head_ids = {id(p) for p in model.get_classifier().parameters()}
print(f"model {CONFIG['model_name']}: {N_PARAMS / 1e6:.3f}M params | pretrained mean/std {cfg['mean']} {cfg['std']}",
      flush=True)


def macs(m):
    from torch.utils.flop_counter import FlopCounterMode
    m.eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(torch.zeros(1, 3, CONFIG["img_size"], CONFIG["img_size"], device=DEVICE))
    return fc.get_total_flops() / 2


GMACS = macs(model) / 1e9
print(f"{GMACS:.3f} GMAC at {CONFIG['img_size']}", flush=True)


# ---------------------------------------------------------------- loss: Kannala-Brandt + 32 x 32 ray grid
N_THETA, N_PHI = 32, 32
R_LIM, THETA_CAP, PIX_SCALE, HUBER_W = 320.0, 1.75, 10.0, 0.3


def kb_radius(theta, k):
    """Kannala-Brandt: theta (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8), t = theta; k (B, 4)."""
    t2 = theta * theta
    k1, k2, k3, k4 = (k[:, i].view(-1, *([1] * (theta.dim() - 1))) for i in range(4))
    return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


@torch.no_grad()
def theta_limit(p, n=256):
    """Per sample: largest theta where the TRUE lens still rises and stays inside R_LIM pixels."""
    t = torch.linspace(0, THETA_CAP, n, device=p.device).expand(p.shape[0], n)
    r = kb_radius(t, p[:, :4]) * p[:, 4:5]
    rising = torch.cat([torch.ones_like(r[:, :1], dtype=torch.bool), r[:, 1:] > r[:, :-1]], 1)
    ok = torch.cumprod(rising.int(), 1).bool() & (r <= R_LIM)
    return t[torch.arange(len(t)), ok.int().cumsum(1).argmax(1)].clamp_min(THETA_CAP / n)


def grid_px(p_pred, p_true):
    """p (B, 5) = [k1..k4, f] real units -> mean pixel distance over the 32 x 32 ray grid, per sample."""
    p_pred, p_true = p_pred.float(), p_true.float()
    i = (torch.arange(N_THETA, device=p_true.device, dtype=torch.float32) + 0.5) / N_THETA
    theta = (theta_limit(p_true).view(-1, 1) * i.view(1, -1)).unsqueeze(-1)            # (B, 32, 1)
    phi = (torch.arange(N_PHI, device=p_true.device, dtype=torch.float32) * (2 * math.pi / N_PHI)).view(1, 1, -1)
    rp = kb_radius(theta, p_pred[:, :4]) * p_pred[:, 4].view(-1, 1, 1)                 # centre is the same for
    rt = kb_radius(theta, p_true[:, :4]) * p_true[:, 4].view(-1, 1, 1)                 # both, so the pixel
    d = (rp - rt).expand(-1, -1, N_PHI)                                                # distance is |rp - rt|
    return torch.sqrt(d * d + 1e-6).mean(dim=(1, 2))


def loss_fn(pred_z, y_real):
    pred_z = pred_z.float()
    true_z = (y_real - MEAN5) / STD5
    px = grid_px(pred_z * STD5 + MEAN5, y_real).mean()
    return px / PIX_SCALE + HUBER_W * F.smooth_l1_loss(pred_z, true_z), px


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
    """Loss of a whole split from its predictions in real units, split into the grid and the Huber term."""
    y = y.to(DEVICE)
    grid = grid_px(p, y).mean() / PIX_SCALE
    huber = HUBER_W * F.smooth_l1_loss((p - MEAN5) / STD5, (y - MEAN5) / STD5)
    return {"loss": float(grid + huber), "grid_term": float(grid), "huber_term": float(huber)}


def score(p, y):
    px = grid_px(p, y.to(DEVICE)).cpu()
    ae = (p.cpu() - y).abs()
    return {"grid_px": float(px.mean()), "grid_px_median": float(px.median()),
            "mae": {c: float(ae[:, i].mean()) for i, c in enumerate(["k1", "k2", "k3", "k4", "f"])}}, px


# ---------------------------------------------------------------- train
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


def save(path, epoch, val_px):
    torch.save({"model": model.state_dict(), "epoch": epoch, "val_grid_px": val_px, "config": CONFIG,
                "model_name": CONFIG["model_name"], "outputs": ["k1", "k2", "k3", "k4", "f"],
                "mean5": MEAN5.cpu(), "std5": STD5.cpu(), "pretrained_cfg": dict(cfg)}, path)


best, best_ep, bad, step, hist, ep_times, stop_reason = float("inf"), 0, 0, 0, [], [], "all epochs"
print(f"training starts at {hours():.2f} h", flush=True)
for epoch in range(1, CONFIG["epochs"] + 1):
    if ep_times and hours() + 1.15 * max(ep_times[-3:]) / 3600 > CONFIG["train_stop_h"]:
        stop_reason = f"time limit before epoch {epoch} ({hours():.2f} h)"; print("   ", stop_reason); break
    model.train(); t0 = time.time(); run, run_px, nb, cut = 0.0, 0.0, 0, False
    for xb, yb in batches("train", True):
        if hours() > CONFIG["hard_stop_h"] - 0.1:
            cut = True; break
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_factor(step)
        xin = to_input(xb, True)                                                       # fp32 augmentation
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(xin)
        loss, px = loss_fn(out, yb.to(DEVICE))                                         # fp32 loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        run += loss.item(); run_px += px.item(); nb += 1; step += 1
    p_val = predict(model, "val")
    vs, _ = score(p_val, Y["val"]); vl = split_loss(p_val, Y["val"])
    p_tr = predict(model, "train")                                                     # eval mode, no augmentation
    tl = split_loss(p_tr, Y["train"]); tr_px = float(grid_px(p_tr, Y["train"].to(DEVICE)).mean())
    del p_tr
    dt = time.time() - t0; ep_times.append(dt)
    hist.append({"epoch": epoch, "train_loss": run / max(nb, 1),
                 "train_grid_term": run_px / max(nb, 1) / PIX_SCALE,
                 "train_huber_term": (run - run_px / PIX_SCALE) / max(nb, 1), "train_px": run_px / max(nb, 1),
                 "train_eval_loss": tl["loss"], "train_eval_px": tr_px,
                 "val_loss": vl["loss"], "val_grid_term": vl["grid_term"], "val_huber_term": vl["huber_term"],
                 "val_px": vs["grid_px"], "val_px_median": vs["grid_px_median"], "lr": opt.param_groups[0]["lr"],
                 "seconds": dt, "hours": hours()})
    pd.DataFrame(hist).to_csv(WORK / "history.csv", index=False)
    save(WORK / "last.pt", epoch, vs["grid_px"])
    flag = ""
    if vs["grid_px"] < best:
        best, best_ep, bad = vs["grid_px"], epoch, 0
        save(WORK / "best.pt", epoch, best); flag = " *"
    else:
        bad += 1
    print(f"[{epoch:03d}/{CONFIG['epochs']}] train loss {run / max(nb, 1):.4f} px {run_px / max(nb, 1):.3f} | "
          f"val loss {vl['loss']:.4f} | val px {vs['grid_px']:.3f} "
          f"(median {vs['grid_px_median']:.3f}) | {dt:.0f}s | {hours():.2f} h{flag}", flush=True)
    if cut:
        stop_reason = f"hard time limit inside epoch {epoch} ({hours():.2f} h)"; print("   ", stop_reason); break
    if bad >= CONFIG["patience"]:
        stop_reason = f"early stop at epoch {epoch} ({CONFIG['patience']} epochs without a better val px)"
        print("   ", stop_reason); break
train_h = hours()
print(f"best epoch {best_ep}, val px {best:.3f} | training ended at {train_h:.2f} h", flush=True)


# ---------------------------------------------------------------- test + files
model.load_state_dict(torch.load(WORK / "best.pt", map_location=DEVICE)["model"])
p_test = predict(model, "test")
ts, px_test = score(p_test, Y["test"]); ts["loss"] = split_loss(p_test, Y["test"])
print(f"TEST grid px mean {ts['grid_px']:.3f}, median {ts['grid_px_median']:.3f} | MAE {ts['mae']}", flush=True)

P = p_test.cpu().numpy(); T = Y["test"].numpy()
def eight(a):
    return np.column_stack([a[:, :4], a[:, 4], a[:, 4], np.full(len(a), CENTER), np.full(len(a), CENTER)])
pred_df = pd.DataFrame(np.hstack([eight(P), eight(T)]),
                       columns=[f"pred_{c}" for c in LABEL8] + [f"true_{c}" for c in LABEL8])
pred_df.insert(0, "filename", DATA["test"][1]["filename"].values)
pred_df["grid_px"] = px_test.numpy()
pred_df.to_csv(WORK / "predictions_test.csv", index=False)

# latency, batch 1, T4
model.eval(); x1 = torch.zeros(1, 3, CONFIG["img_size"], CONFIG["img_size"], device=DEVICE)
lat = {}
with torch.no_grad():
    for name, amp in (("fp32", False), ("fp16", True)):
        for _ in range(20):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp): model(x1)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(200):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp): model(x1)
        torch.cuda.synchronize(); lat[f"t4_{name}_ms"] = (time.time() - t0) / 200 * 1000

# figures (skipped if time is short)
if hours() < CONFIG["hard_stop_h"] - 0.1:
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train (running)"); ax[0].plot(h.epoch, h.train_eval_loss, label="train (eval)")
    ax[0].plot(h.epoch, h.val_loss, label="validation"); ax[0].legend()
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss")
    ax[1].plot(h.epoch, h.train_px, label="train"); ax[1].plot(h.epoch, h.val_px, label="validation")
    ax[1].axvline(best_ep, ls=":", c="gray"); ax[1].set(xlabel="epoch", ylabel="grid pixel error",
                                                       title=CONFIG["run_name"]); ax[1].legend()
    fig.tight_layout(); fig.savefig(WORK / "training_curves.png", dpi=120); plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.3))
    for i, c in enumerate(["k1", "k2", "k3", "k4", "f"]):
        axes[i].scatter(T[:, i], P[:, i], s=3, alpha=0.3)
        lo, hi = min(T[:, i].min(), P[:, i].min()), max(T[:, i].max(), P[:, i].max())
        axes[i].plot([lo, hi], [lo, hi], "r--", lw=1); axes[i].set(title=f"{c} (MAE {ts['mae'][c]:.4g})",
                                                                   xlabel="true", ylabel="predicted")
    fig.tight_layout(); fig.savefig(WORK / "pred_vs_true.png", dpi=110); plt.close(fig)

    def straighten(bgr, p5):
        K = np.array([[p5[4], 0, CENTER], [0, p5[4], CENTER], [0, 0, 1]], np.float64)
        D = np.array(p5[:4], np.float64).reshape(4, 1)
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K, (640, 640), cv2.CV_16SC2)  # f_new = f
        return cv2.remap(bgr, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    _, src, files = DATA["test"][1:]
    pick = np.random.default_rng(0).choice(len(files), 4, replace=False)
    fig, axes = plt.subplots(4, 3, figsize=(12, 16))
    for r, i in enumerate(pick):
        if src.endswith(".zip"):
            with zipfile.ZipFile(src) as zf:
                bgr = cv2.imdecode(np.frombuffer(zf.read(files[i]), np.uint8), cv2.IMREAD_COLOR)
        else:
            bgr = cv2.imread(str(Path(src) / files[i]))
        for c, (im, title) in enumerate([(bgr, "input fisheye"), (straighten(bgr, P[i]), "undistorted, predicted"),
                                         (straighten(bgr, T[i]), "undistorted, true")]):
            axes[r, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axes[r, c].axis("off")
            axes[r, c].set_title(f"{title}" + (f" ({px_test[i]:.2f} px)" if c == 1 else ""))
    fig.tight_layout(); fig.savefig(WORK / "undistort_samples.png", dpi=100); plt.close(fig)

json.dump({"run_name": CONFIG["run_name"], "model": CONFIG["model_name"], "params": N_PARAMS,
           "gmac": GMACS, "img_size": CONFIG["img_size"], "outputs": ["k1", "k2", "k3", "k4", "f"],
           "best_epoch": best_ep, "epochs_run": len(hist), "stop_reason": stop_reason,
           "best_val_grid_px": best, "test": ts, "latency": lat, "train_hours": train_h,
           "total_hours": hours(), "smoke": SMOKE, "config": CONFIG}, open(WORK / "metrics.json", "w"), indent=2)
print(f"done at {hours():.2f} h | files: {sorted(p.name for p in WORK.iterdir())}", flush=True)
