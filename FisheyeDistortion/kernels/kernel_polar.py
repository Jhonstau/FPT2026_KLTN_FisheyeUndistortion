# Kaggle runs from this script (only CONFIG differs): Polar run_1 = data_subdir "A", width 1.0
# (fisheye-polar-w1-v3a); Polar run_2 = "C", width 1.0 (fisheye-polar-w1-v3c); Polar run_3 = "C", width 2.0
# (fisheye-polar-w2-v3c). Inputs: kernel outputs fisheye-v3-dataset (A, B) and fisheye-v3-dataset-c (C).
# PolarCurveNet on fisheye v3 A: a compact CNN that reads the fisheye in polar coordinates and outputs
# the lens curve itself.
#
# Why polar: in v3 the centre is always (320, 320) and fx = fy, so the distortion is purely radial.
# Unwrapping around the centre turns "how much does the bend grow with radius" into a 1-D question along
# one image axis; rotations become circular shifts (exact, free augmentation), and the radius axis keeps
# ~1.25 px per bin instead of the 3-4 px a 160 / 224 resize leaves.
#
# Why curve outputs: k1 alone is not identifiable (with k1 fixed at its mean, refitting k2-k4 and f
# reproduces every v3 curve within 0.08 px), so regressing k1 directly gives R2 = 0 and fights the pixel
# loss. The head instead predicts the pixel radius at 12 fixed ray angles (monotone by construction); a
# fixed least-squares layer turns them into r(theta) = c0 theta + c1 theta^3 + ... + c4 theta^9, i.e.
# f = c0, k_i = c_i / c0. The loss is the grid pixel error of that curve, nothing else.
import glob, json, math, os, time, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity

CONFIG = dict(
    variant="polar_w1_v3C", width=1.0, data_subdir="C", n_ang=512, n_rad=256,
    epochs=120, batch=128, lr=2e-3, wd=0.02, warmup_epochs=2, patience=20, seed=42, time_budget_h=10.5,
)
T_START = time.time()
WORK, TEMP = Path("/kaggle/working"), Path("/kaggle/temp")
TEMP.mkdir(parents=True, exist_ok=True)
C = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
CENTER, R_MAX = 320.0, 320.0
torch.manual_seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"])
DEVICE = "cuda"
print("GPU", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| cpus", os.cpu_count())


# ---------- data: decode once straight from the zips into grey polar arrays ----------
def data_dir(tag):
    hits = [h for h in glob.glob("/kaggle/input/**/norm_stats.json", recursive=True) if Path(h).parent.name == tag]
    assert hits, glob.glob("/kaggle/input/**/norm_stats.json", recursive=True)
    return Path(hits[0]).parent


def to_polar(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p = cv2.warpPolar(g, (CONFIG["n_rad"], 2 * CONFIG["n_ang"]), (CENTER, CENTER), R_MAX,
                      cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR)          # rows = angle, cols = radius
    return cv2.resize(p, (CONFIG["n_rad"], CONFIG["n_ang"]), interpolation=cv2.INTER_AREA)  # anti-alias rim


def _decode(args):
    zpath, names = args
    with zipfile.ZipFile(zpath) as zf:
        return np.stack([to_polar(cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR))
                         for n in names])


def load_split(tag, split):
    base = data_dir(tag)
    z = base / f"{split}.zip"
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        lab_name = next(n for n in names if n.endswith("labels.csv"))
        lab = pd.read_csv(zf.open(lab_name))
    prefix = lab_name[: -len("labels.csv")] + "images/"
    files = [prefix + f for f in lab["filename"]]
    chunks = [(str(z), files[i:i + 256]) for i in range(0, len(files), 256)]
    t0 = time.time()
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        X = np.concatenate(list(ex.map(_decode, chunks)))
    print(f"{tag}/{split}: {len(X)} polar images {X.shape[1:]} in {time.time() - t0:.0f}s")
    return X, lab, z, files


DATA = {s: load_split(CONFIG["data_subdir"], s) for s in ("train", "val", "test")}
EXTRA_TESTS = [t for t in ("A", "B") if t != CONFIG["data_subdir"]]   # same test sets as the A / B runs
for t in EXTRA_TESTS:
    DATA[f"test_{t}"] = load_split(t, "test")
cv2.imwrite(str(WORK / "polar_example.png"), np.concatenate([DATA["val"][0][i] for i in range(3)], 1))


# ---------- lens curve helpers ----------
N_THETA, THETA_CAP = 32, 1.75
TH_OUT = torch.linspace(math.radians(7.5), math.radians(90.0), 12)       # angles the head predicts at


def powers(th):
    return torch.stack([th ** (2 * i + 1) for i in range(5)], -1)        # theta, theta^3, ..., theta^9


PINV = torch.linalg.pinv(powers(TH_OUT.double())).float()               # (5, 12) fixed least-squares layer


def kb_radius(theta, k):
    t2 = theta * theta
    k1, k2, k3, k4 = (k[:, i].view(-1, *([1] * (theta.dim() - 1))) for i in range(4))
    return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


@torch.no_grad()
def theta_limit(p, n=256):
    t = torch.linspace(0, THETA_CAP, n, device=p.device).expand(p.shape[0], n)
    r = kb_radius(t, p[:, :4]) * torch.minimum(p[:, 4], p[:, 5]).unsqueeze(1)
    rising = torch.cat([torch.ones_like(r[:, :1], dtype=torch.bool), r[:, 1:] > r[:, :-1]], 1)
    ok = torch.cumprod(rising.int(), 1).bool() & (r <= R_MAX)
    return t[torch.arange(len(t)), ok.int().cumsum(1).argmax(1)].clamp_min(THETA_CAP / n)


def grid_theta(p_true):
    i = (torch.arange(N_THETA, device=p_true.device, dtype=torch.float32) + 0.5) / N_THETA
    return theta_limit(p_true).view(-1, 1) * i.view(1, -1)               # (B, 32)


def coef_to_params(c):
    f = c[:, :1]
    return torch.cat([c[:, 1:] / f, f, f, torch.full_like(f, CENTER), torch.full_like(f, CENTER)], 1)


def grid_px_coef(c, p_true):
    """Same number as curv_loss.grid_px when cx = cy and fx = fy: the error is purely radial."""
    th = grid_theta(p_true)
    r_pred = (powers(th) * c.unsqueeze(1)).sum(-1)
    r_true = p_true[:, 4:5] * kb_radius(th, p_true[:, :4])
    return (r_pred - r_true).abs().mean(1)


# ---------- model ----------
def _r8(c):
    return max(8, int(round(c / 8)) * 8)


class CircConv(nn.Module):
    """Conv2d over (angle, radius): circular padding along angle, zero padding along radius."""

    def __init__(self, cin, cout, k=3, stride=(1, 1), groups=1):
        super().__init__()
        self.p = k // 2
        self.conv = nn.Conv2d(cin, cout, k, stride, (0, self.p), groups=groups, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 0, self.p, self.p), mode="circular"))


def cbr(cin, cout, k=3, stride=(1, 1), groups=1):
    return nn.Sequential(CircConv(cin, cout, k, stride, groups), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def dw_sep(cin, cout, stride):
    return nn.Sequential(cbr(cin, cin, 3, stride, cin),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class PolarCurveNet(nn.Module):
    def __init__(self, width=1.0):
        super().__init__()
        ch = [_r8(c * width) for c in (16, 24, 32, 48, 64, 96, 96)]
        strides = [(2, 1), (2, 2), (2, 1), (2, 2), (2, 1), (1, 1)]   # (angle, radius): angle shrinks first
        layers = [cbr(1, ch[0], 3, (2, 1))]
        layers += [dw_sep(ch[i], ch[i + 1], s) for i, s in enumerate(strides)]
        self.features = nn.Sequential(*layers)                      # (B, C, 8, 64) for 512 x 256 input
        c, d = ch[-1], _r8(96 * width)
        self.radial = nn.Sequential(                                 # 1-D along radius after angle pooling
            nn.Conv1d(2 * c, d, 5, 1, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
            nn.Conv1d(d, d, 5, 2, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
            nn.Conv1d(d, _r8(64 * width), 5, 2, 2, bias=False), nn.BatchNorm1d(_r8(64 * width)),
            nn.ReLU(inplace=True))
        n_flat = _r8(64 * width) * (CONFIG["n_rad"] // 16)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n_flat, 128), nn.ReLU(inplace=True), nn.Linear(128, 12))
        self.register_buffer("pinv", PINV.clone())

    def forward(self, x):                      # x: (B, 1, n_ang, n_rad) float, normalised
        h = self.features(x)
        h = torch.cat([h.mean(2), h.amax(2)], 1)                     # pool over angle -> (B, 2C, R')
        z = self.head(self.radial(h)).float()
        radii = R_MAX * torch.cumsum(0.1 * F.softplus(z), 1)         # monotone pixel radii at TH_OUT
        return radii @ self.pinv.T                                   # (B, 5) curve coefficients


model = PolarCurveNet(CONFIG["width"]).to(DEVICE).to(memory_format=torch.channels_last)
N_PARAMS = sum(p.numel() for p in model.parameters())
print(f"params {N_PARAMS / 1e6:.3f} M")


# ---------- training ----------
def batches(X, idx, train):
    for i in range(0, len(idx), CONFIG["batch"]):
        b = np.sort(idx[i:i + CONFIG["batch"]])
        x = torch.from_numpy(X[b]).to(DEVICE, non_blocking=True).float().unsqueeze(1)
        if train:
            B, A = x.shape[0], x.shape[2]
            shift = torch.randint(0, A, (B, 1), device=DEVICE)
            ang = (torch.arange(A, device=DEVICE).view(1, -1) + shift) % A           # rotation
            flip = torch.rand(B, 1, device=DEVICE) < 0.5
            ang = torch.where(flip, (A - 1 - ang), ang)                               # mirror
            x = torch.gather(x, 2, ang.view(B, 1, A, 1).expand(-1, 1, -1, x.shape[3]))
            gain = torch.empty(B, 1, 1, 1, device=DEVICE).uniform_(0.6, 1.4)
            gamma = torch.empty(B, 1, 1, 1, device=DEVICE).uniform_(0.7, 1.4)
            x = 255.0 * (x / 255.0).clamp(0, 1) ** gamma * gain
            x = x + torch.randn_like(x) * torch.empty(B, 1, 1, 1, device=DEVICE).uniform_(0, 6)
        yield b, ((x / 255.0 - 0.45) / 0.25).contiguous(memory_format=torch.channels_last)


def labels_t(lab, b=None):
    v = lab[C].to_numpy(np.float32)
    return torch.from_numpy(v if b is None else v[b]).to(DEVICE)


@torch.no_grad()
def predict(X):
    model.eval(); out = []
    for b, x in batches(X, np.arange(len(X)), False):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(x).float())
    return torch.cat(out)


def evaluate(key):
    X, lab = DATA[key][0], DATA[key][1]
    c = predict(X); px = grid_px_coef(c, labels_t(lab))
    return c, px


X_tr, lab_tr = DATA["train"][0], DATA["train"][1]
Y_tr = labels_t(lab_tr)
with torch.no_grad():                          # start at the mean training curve, not a random one
    r_mean = (Y_tr[:, 4:5] * kb_radius(TH_OUT.to(DEVICE).expand(len(Y_tr), -1), Y_tr[:, :4])).mean(0)
    step_px = torch.diff(r_mean, prepend=r_mean.new_zeros(1)) / (0.1 * R_MAX)
    last = model.head[-1]; last.weight.mul_(0.01); last.bias.copy_(torch.log(torch.expm1(step_px.clamp_min(1e-3))))
opt =torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["wd"])
steps_ep = math.ceil(len(X_tr) / CONFIG["batch"])
total, warm = steps_ep * CONFIG["epochs"], steps_ep * CONFIG["warmup_epochs"]
best, best_ep, bad, step, hist = float("inf"), -1, 0, 0, []
for ep in range(CONFIG["epochs"]):
    model.train(); t0 = time.time(); run = 0.0
    for b, x in batches(X_tr, np.random.permutation(len(X_tr)), True):
        lr = CONFIG["lr"] * (step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm))))
        for g in opt.param_groups: g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.float16):
            c = model(x)
        loss = grid_px_coef(c.float(), Y_tr[torch.from_numpy(b).to(DEVICE)]).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        run += loss.item(); step += 1
    _, vpx = evaluate("val"); v = vpx.mean().item(); dt = time.time() - t0
    hist.append({"epoch": ep + 1, "train_px": run / steps_ep, "val_px": v, "val_px_median": vpx.median().item()})
    print(f"[{ep + 1:03d}] train {run / steps_ep:.3f} px | val {v:.3f} px (median {vpx.median().item():.3f}) | {dt:.0f}s", flush=True)
    if v < best:
        best, best_ep, bad = v, ep + 1, 0
        torch.save({"model": model.state_dict(), "epoch": best_ep, "config": CONFIG}, WORK / "best.pt")
    else:
        bad += 1
        if bad >= CONFIG["patience"]:
            print("early stop"); break
    if (time.time() - T_START + 1.5 * dt) / 3600 > CONFIG["time_budget_h"]:
        print("time budget reached"); break
pd.DataFrame(hist).to_csv(WORK / "history.csv", index=False)
model.load_state_dict(torch.load(WORK / "best.pt")["model"])
print("best epoch", best_ep, "val px", round(best, 3))


# ---------- test: grid px, per-parameter error, PSNR / SSIM (scripts/_tools/image_metrics.py protocol) ----------
SIZE, FOV, BLACK_LEVEL, EDGE_ERODE, SSIM_RADIUS, MIN_VALID = 640, 90.0, 4, 5, 5, 0.01
_f = (SIZE / 2) / np.tan(np.radians(FOV) / 2)
KNEW = np.array([[_f, 0, SIZE / 2], [0, _f, SIZE / 2], [0, 0, 1.0]])


def maps(p):
    K = np.array([[p[4], 0, p[6]], [0, p[5], p[7]], [0, 0, 1]], np.float64)
    return cv2.fisheye.initUndistortRectifyMap(K, np.array(p[:4], np.float64).reshape(4, 1), np.eye(3),
                                               KNEW, (SIZE, SIZE), cv2.CV_32FC1)


def warp(img, m, nearest=False):
    return cv2.remap(img, m[0], m[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def psnr_job(args):
    zpath, names, T, P = args
    out = []
    with zipfile.ZipFile(zpath) as zf:
        for n, t, p in zip(names, T, P):
            img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cm = cv2.morphologyEx((g > BLACK_LEVEL).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            cm = cv2.erode(cm, np.ones((2 * EDGE_ERODE + 1,) * 2, np.uint8))
            try:
                rm, m = maps(t), maps(p)
                ref, pred = warp(img, rm), warp(img, m)
                valid = warp(cm, rm, True) & warp(cm, m, True)
                if valid.mean() < MIN_VALID:
                    out.append((np.nan, np.nan)); continue
                d = pred.astype(np.float64) - ref.astype(np.float64)
                ps = 10 * np.log10(255.0 ** 2 / max(float((d[valid.astype(bool)] ** 2).mean()), 1e-10))
                _, s = structural_similarity(cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY),
                                             data_range=255, full=True, gaussian_weights=True, sigma=1.5,
                                             use_sample_covariance=False)
                inner = cv2.erode(valid, np.ones((2 * SSIM_RADIUS + 1,) * 2, np.uint8)).astype(bool)
                out.append((ps, float(s[inner].mean()) if inner.any() else np.nan))
            except cv2.error:
                out.append((np.nan, np.nan))
    return out


results, per_img = {}, []
for key in ["test"] + [f"test_{t}" for t in EXTRA_TESTS]:
    X, lab, z, files = DATA[key]
    c, px = evaluate(key)
    P = coef_to_params(c).cpu().numpy().astype(np.float64)
    T = lab[C].to_numpy(np.float64)
    pd.DataFrame(np.hstack([P, T]), columns=[f"pred_{n}" for n in C] + [f"true_{n}" for n in C]) \
        .to_csv(WORK / f"predictions_{key}.csv", index=False)
    chunks = [(str(z), files[i:i + 64], T[i:i + 64], P[i:i + 64]) for i in range(0, len(T), 64)]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        ps = np.array([r for ch in ex.map(psnr_job, chunks) for r in ch])
    px = px.cpu().numpy()
    r2 = {n: float(1 - ((P[:, i] - T[:, i]) ** 2).mean() / T[:, i].var()) for i, n in enumerate(C[:5])}
    results[key] = {"n": len(T), "grid_px_mean": float(px.mean()), "grid_px_median": float(np.median(px)),
                    "grid_px_p90": float(np.percentile(px, 90)),
                    "psnr_mean": float(np.nanmean(ps[:, 0])), "psnr_median": float(np.nanmedian(ps[:, 0])),
                    "ssim_mean": float(np.nanmean(ps[:, 1])), "ssim_median": float(np.nanmedian(ps[:, 1])),
                    "failed": int(np.isnan(ps[:, 0]).sum()),
                    "mae": {n: float(np.abs(P[:, i] - T[:, i]).mean()) for i, n in enumerate(C[:5])}, "r2": r2}
    keep = [k for k in ("kind", "flat_hfov_deg", "theta_rim_deg", "r_rim") if k in lab]
    per_img.append(lab[["filename"] + keep].assign(test=key, grid_px=px, psnr=ps[:, 0], ssim=ps[:, 1]))
    print(key, json.dumps({k: v for k, v in results[key].items() if k not in ("mae", "r2")}), results[key]["r2"])
per_img = pd.concat(per_img); per_img.to_csv(WORK / "per_image.csv", index=False)
if "kind" in per_img:
    print(per_img.groupby(["test", "kind"])[["grid_px", "psnr", "ssim"]].agg(["mean", "median"]).round(3).to_string())


# ---------- cost ----------
@torch.no_grad()
def bench(dev, half, n=200):
    m = PolarCurveNet(CONFIG["width"]).to(dev).eval(); m.load_state_dict(model.state_dict())
    x = torch.randn(1, 1, CONFIG["n_ang"], CONFIG["n_rad"], device=dev)
    for _ in range(20):
        with torch.autocast("cuda", dtype=torch.float16, enabled=half): m(x)
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.float16, enabled=half): m(x)
    if dev == "cuda": torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


frame = np.random.randint(0, 255, (640, 640, 3), np.uint8)
t0 = time.time()
for _ in range(100): to_polar(frame)
polar_ms = (time.time() - t0) / 100 * 1000
from torch.utils.flop_counter import FlopCounterMode
mc = PolarCurveNet(CONFIG["width"]).eval()
with FlopCounterMode(display=False) as fc:
    mc(torch.randn(1, 1, CONFIG["n_ang"], CONFIG["n_rad"]))
torch.set_num_threads(os.cpu_count())
cost = {"params_M": N_PARAMS / 1e6, "gmacs": fc.get_total_flops() / 2e9,
        "t4_fp16_ms": bench("cuda", True), "t4_fp32_ms": bench("cuda", False),
        "cpu_fp32_ms": bench("cpu", False, 50), "polar_unwrap_cpu_ms": polar_ms, "cpu_threads": os.cpu_count()}
print(json.dumps(cost, indent=1))
json.dump({"best_epoch": best_ep, "best_val_px": best, "results": results, "cost": cost, "config": CONFIG},
          open(WORK / "metrics.json", "w"), indent=1)
