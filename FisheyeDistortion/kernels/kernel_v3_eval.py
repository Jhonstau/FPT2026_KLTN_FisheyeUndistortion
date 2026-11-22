# Cross-evaluation: every trained DINOv2-S/14 grid-loss model on every test set (v1, v3 A, v3 B).
# Per (model, test set): grid px, per-parameter MAE / R2, PSNR / SSIM of the undistorted image against
# the ground-truth undistortion (same protocol as scripts/_tools/image_metrics.py: 640 px, 90 deg pinhole).
# Per model: parameters, multiply-accumulates, latency (T4 fp16 / fp32, CPU fp32, batch 1).
import glob, json, math, os, time, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import structural_similarity
from torchvision import transforms

WORK, TEMP = Path("/kaggle/working"), Path("/kaggle/temp")
TEMP.mkdir(parents=True, exist_ok=True)
C = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")


# ---------- data ----------
def norm_dir(tag):
    hits = glob.glob("/kaggle/input/**/norm_stats.json", recursive=True)
    if tag in ("A", "B"):
        hits = [h for h in hits if Path(h).parent.name == tag]
    else:
        hits = [h for h in hits if Path(h).parent.name not in ("A", "B")]
    assert hits, f"no norm_stats.json for {tag}: {glob.glob('/kaggle/input/**/norm_stats.json', recursive=True)}"
    return Path(hits[0]).parent


def test_dir(tag):
    base = norm_dir(tag)
    for c in glob.glob(str(base / "**" / "labels.csv"), recursive=True):
        if Path(c).parent.name == "test" and (Path(c).parent / "images").exists():
            return Path(c).parent
    z = base / "test.zip"
    out = TEMP / f"test_{tag}"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    for c in glob.glob(str(out / "**" / "labels.csv"), recursive=True):
        if (Path(c).parent / "images").exists():
            return Path(c).parent
    raise FileNotFoundError(tag)


def norm_stats(tag):
    s = json.loads((norm_dir(tag) / "norm_stats.json").read_text())
    m = np.array([s[c]["mean"] for c in C], np.float32)
    sd = np.array([s[c]["std"] for c in C], np.float32)
    return m, np.where(sd < 1e-8, 1.0, sd)


TESTS = {t: test_dir(t) for t in ("v1", "A", "B")}
for t, d in TESTS.items():
    print(t, d, len(pd.read_csv(d / "labels.csv")))


# ---------- model (same as the training notebooks) ----------
DINO_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"


class AttnPoolHead(nn.Module):
    def __init__(self, dim, n_out=8, n_queries=4, heads=6):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_queries, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(n_queries * dim, 512), nn.ReLU(inplace=True),
                                 nn.Linear(512, 256), nn.Linear(256, n_out))

    def forward(self, tokens):
        kv = self.norm(tokens)
        pooled, _ = self.attn(self.q.expand(tokens.shape[0], -1, -1), kv, kv, need_weights=False)
        return self.mlp(pooled.flatten(1))


class DinoRegressor(nn.Module):
    def __init__(self, img_size=224):
        super().__init__()
        self.backbone = timm.create_model(DINO_NAME, pretrained=False, num_classes=0, img_size=img_size)
        self.head = AttnPoolHead(self.backbone.embed_dim)

    def forward(self, x):
        return self.head(self.backbone.forward_features(x))


MODELS = {"v1 model": ("fisheye-dinov2-s14-grid-loss", "v1"),
          "v3-A model": ("fisheye-dinov2-s14-v3-a", "A"),
          "v3-B model": ("fisheye-dinov2-s14-v3-b", "B")}


def load(slug):
    hits = [h for h in glob.glob("/kaggle/input/**/best.pt", recursive=True) if f"/{slug}/" in h]
    assert hits, f"best.pt for {slug} not found: {glob.glob('/kaggle/input/**/best.pt', recursive=True)}"
    m = DinoRegressor()
    m.load_state_dict(torch.load(hits[0], map_location="cpu", weights_only=False)["model"])
    return m.eval()


TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class DS(torch.utils.data.Dataset):
    def __init__(self, d):
        self.d, self.f = d, pd.read_csv(d / "labels.csv")["filename"].tolist()

    def __len__(self): return len(self.f)

    def __getitem__(self, i):
        with Image.open(self.d / "images" / self.f[i]) as im:
            return TF(im.convert("RGB"))


@torch.no_grad()
def predict(model, d, mean, std):
    dl = torch.utils.data.DataLoader(DS(d), batch_size=64, num_workers=4)
    out = []
    for x in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            out.append(model(x.to(DEVICE)).float().cpu().numpy())
    return np.concatenate(out) * std + mean


# ---------- grid px (scripts/curv_loss.py) ----------
N_THETA, N_PHI, R_LIM, THETA_CAP = 32, 32, 320.0, 1.75


def kb_radius(theta, k):
    t2 = theta * theta
    k1, k2, k3, k4 = (k[:, i].view(-1, *([1] * (theta.dim() - 1))) for i in range(4))
    return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


def theta_limit(p, n=256):
    t = torch.linspace(0, THETA_CAP, n).expand(p.shape[0], n)
    r = kb_radius(t, p[:, :4]) * torch.minimum(p[:, 4], p[:, 5]).unsqueeze(1)
    rising = torch.cat([torch.ones_like(r[:, :1], dtype=torch.bool), r[:, 1:] > r[:, :-1]], 1)
    ok = torch.cumprod(rising.int(), 1).bool() & (r <= R_LIM)
    return t[torch.arange(len(t)), ok.int().cumsum(1).argmax(1)].clamp_min(THETA_CAP / n)


def grid_px(pp, pt):
    pp, pt = torch.tensor(pp, dtype=torch.float32), torch.tensor(pt, dtype=torch.float32)
    tl = theta_limit(pt)
    i = (torch.arange(N_THETA, dtype=torch.float32) + 0.5) / N_THETA
    th = (tl.view(-1, 1) * i.view(1, -1)).unsqueeze(-1)
    ph = (torch.arange(N_PHI, dtype=torch.float32) * (2 * math.pi / N_PHI)).view(1, 1, -1)

    def proj(p):
        r = kb_radius(th, p[:, :4])
        return p[:, 4].view(-1, 1, 1) * r * torch.cos(ph) + p[:, 6].view(-1, 1, 1), \
            p[:, 5].view(-1, 1, 1) * r * torch.sin(ph) + p[:, 7].view(-1, 1, 1)
    (xp, yp), (xt, yt) = proj(pp), proj(pt)
    return torch.sqrt((xp - xt) ** 2 + (yp - yt) ** 2 + 1e-6).mean(dim=(1, 2)).numpy()


# ---------- PSNR / SSIM (scripts/_tools/image_metrics.py) ----------
SIZE, FOV, BLACK_LEVEL, EDGE_ERODE, SSIM_RADIUS, MIN_VALID = 640, 90.0, 4, 5, 5, 0.01
f_out = (SIZE / 2) / np.tan(np.radians(FOV) / 2)
KNEW = np.array([[f_out, 0, SIZE / 2], [0, f_out, SIZE / 2], [0, 0, 1.0]])


def maps(p):
    K = np.array([[p[4], 0, p[6]], [0, p[5], p[7]], [0, 0, 1]], np.float64)
    return cv2.fisheye.initUndistortRectifyMap(K, np.array(p[:4], np.float64).reshape(4, 1), np.eye(3),
                                               KNEW, (SIZE, SIZE), cv2.CV_32FC1)


def warp(img, m, nearest=False):
    return cv2.remap(img, m[0], m[1], cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def job(task):
    path, true_p, arm_params = task
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cm = cv2.morphologyEx((g > BLACK_LEVEL).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cm = cv2.erode(cm, np.ones((2 * EDGE_ERODE + 1,) * 2, np.uint8))
    rm = maps(true_p)
    ref, ref_valid = warp(img, rm), warp(cm, rm, True)
    gr = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    out = {}
    for arm, p in arm_params.items():
        try:
            m = maps(p)
            pred = warp(img, m)
            valid = ref_valid & warp(cm, m, True)
            if valid.mean() < MIN_VALID:
                out[arm] = (np.nan, np.nan); continue
            d = pred.astype(np.float64) - ref.astype(np.float64)
            psnr = 10 * np.log10(255.0 ** 2 / max(float((d[valid.astype(bool)] ** 2).mean()), 1e-10))
            _, s = structural_similarity(cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY), gr, data_range=255, full=True,
                                         gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
            inner = cv2.erode(valid, np.ones((2 * SSIM_RADIUS + 1,) * 2, np.uint8)).astype(bool)
            out[arm] = (psnr, float(s[inner].mean()) if inner.any() else np.nan)
        except cv2.error:
            out[arm] = (np.nan, np.nan)
    return out


# ---------- run ----------
nets = {name: load(slug) for name, (slug, _) in MODELS.items()}
rows, per_img = [], []
for t, d in TESTS.items():
    lab = pd.read_csv(d / "labels.csv")
    T = lab[C].to_numpy(np.float64)
    arms = {}
    for name, (slug, train_tag) in MODELS.items():
        mean, std = norm_stats(train_tag)
        arms[name] = predict(nets[name].to(DEVICE), d, mean, std).astype(np.float64)
        nets[name].cpu()
        pd.DataFrame(np.hstack([arms[name], T]), columns=[f"pred_{c}" for c in C] + [f"true_{c}" for c in C]) \
            .to_csv(WORK / f"pred_{name.split()[0]}_on_{t}.csv", index=False)
    arms["Null (test mean)"] = np.tile(T.mean(0), (len(T), 1))
    tasks = [(str(d / "images" / lab.at[i, "filename"]), T[i], {a: v[i] for a, v in arms.items()})
             for i in range(len(T))]
    t0 = time.time()
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(job, tasks, chunksize=16))
    print(f"{t}: PSNR/SSIM {len(T)} frames in {time.time() - t0:.0f}s")
    src = lab["source"].to_numpy() if "source" in lab else np.array(["all"] * len(T))
    for a, P in arms.items():
        px = grid_px(P, T)
        ps = np.array([r[a][0] for r in res]); ss = np.array([r[a][1] for r in res])
        r2 = {c: float(1 - ((P[:, i] - T[:, i]) ** 2).mean() / T[:, i].var()) if T[:, i].var() > 0 else None
              for i, c in enumerate(C)}
        rows.append({"model": a, "test": t, "n": len(T), "grid_px_mean": float(px.mean()),
                     "grid_px_median": float(np.median(px)), "grid_px_p90": float(np.percentile(px, 90)),
                     "psnr_mean": float(np.nanmean(ps)), "psnr_median": float(np.nanmedian(ps)),
                     "ssim_mean": float(np.nanmean(ss)), "ssim_median": float(np.nanmedian(ss)),
                     "failed": int(np.isnan(ps).sum()),
                     "mae": {c: float(np.abs(P[:, i] - T[:, i]).mean()) for i, c in enumerate(C)}, "r2": r2})
        per_img.append(pd.DataFrame({"model": a, "test": t, "source": src, "filename": lab["filename"],
                                     "grid_px": px, "psnr": ps, "ssim": ss}))

per_img = pd.concat(per_img)
per_img.to_csv(WORK / "per_image.csv", index=False)
by_src = per_img.groupby(["test", "model", "source"])[["grid_px", "psnr", "ssim"]].mean().round(3)
print(by_src.to_string())


# ---------- cost ----------
@torch.no_grad()
def bench(m, dev, half, n=100):
    m = m.to(dev).eval(); x = torch.randn(1, 3, 224, 224, device=dev)
    ctx = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=half)
    for _ in range(10):
        with ctx(): m(x)
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        with ctx(): m(x)
    if dev == "cuda": torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


m = nets["v3-A model"]
from torch.utils.flop_counter import FlopCounterMode
with FlopCounterMode(display=False) as fc:
    m(torch.randn(1, 3, 224, 224))
torch.set_num_threads(os.cpu_count())
cost = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6,
        "gmacs": fc.get_total_flops() / 2e9,
        "t4_fp16_ms": bench(m, "cuda", True), "t4_fp32_ms": bench(m, "cuda", False),
        "cpu_fp32_ms": bench(m, "cpu", False, 20), "cpu_threads": os.cpu_count(),
        "note": "all three models share this architecture; batch 1, 224 input, model only (no remap)"}

json.dump({"results": rows, "by_source": by_src.reset_index().to_dict("records"), "cost": cost},
          open(WORK / "eval.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(pd.DataFrame([{k: v for k, v in r.items() if k not in ("mae", "r2")} for r in rows]).round(3).to_string())
print(json.dumps(cost, indent=1))
