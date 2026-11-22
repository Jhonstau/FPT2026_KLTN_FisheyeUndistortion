"""
Evaluate a trained checkpoint on the test split and write the standard artifact set.

Produces exactly what the Kaggle notebooks produce for the other variants -- metrics.json,
predictions.csv, pred_vs_true.png -- so a locally-trained run drops straight into
models/<variant>/ and compare_variants.py picks it up with no special-casing.

The test split and its row order are fixed by dataset/test/labels.csv, so predictions.csv
lines up row-for-row with every other variant's.

Usage
-----
    python eval_model.py --ckpt ../models/resnet18/best.pt --out-dir ../models/resnet18 \
        --dataset-root "D:/Code Stuffs/KLTN/dataset"
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))

from dataset import LABEL_COLS, FisheyeDataset, LabelNormalizer  # noqa: E402
from model import build_model  # noqa: E402
from undistort import build_undistort_maps  # noqa: E402


@torch.no_grad()
def run_test(model, loader, normalizer, device):
    """Forward the whole split; return norm loss + per-param MAE/RMSE in real units."""
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            out = model(x).float()
        preds.append(out.cpu())
        trues.append(y)
    preds, trues = torch.cat(preds), torch.cat(trues)
    norm_loss = torch.nn.functional.smooth_l1_loss(preds, trues).item()

    p = normalizer.denormalize(preds.numpy())
    t = normalizer.denormalize(trues.numpy())
    per_param = {
        c: {"mae": float(np.abs(p[:, i] - t[:, i]).mean()),
            "rmse": float(np.sqrt(((p[:, i] - t[:, i]) ** 2).mean()))}
        for i, c in enumerate(LABEL_COLS)
    }
    return {"norm_loss": norm_loss, "per_param": per_param, "preds": p, "trues": t}


def bench_fps(model, device, img_size, frame_size=640, iters=100, warmup=10):
    """Model latency and per-frame remap latency -- same two numbers the notebooks report."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                model(x)
        sync()
        t0 = time.time()
        for _ in range(iters):
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                model(x)
        sync()
        model_ms = (time.time() - t0) / iters * 1000

    m1, m2, _ = build_undistort_maps([0, 0, 0, 0.005, 250, 250, frame_size / 2, frame_size / 2],
                                     size=frame_size)
    frame = np.random.randint(0, 255, (frame_size, frame_size, 3), dtype=np.uint8)
    for _ in range(warmup):
        cv2.remap(frame, m1, m2, interpolation=cv2.INTER_LINEAR)
    t0 = time.time()
    for _ in range(iters):
        cv2.remap(frame, m1, m2, interpolation=cv2.INTER_LINEAR)
    remap_ms = (time.time() - t0) / iters * 1000

    return {
        "model_ms": round(model_ms, 2), "model_fps": round(1000 / model_ms, 1),
        "remap_ms": round(remap_ms, 3), "remap_fps": round(1000 / remap_ms, 1),
        "video_per_frame_fps (maps precomputed)": round(1000 / remap_ms, 1),
        "predict_every_frame_fps": round(1000 / (model_ms + remap_ms), 1),
    }


def scatter(tm, out_path, title):
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for i, c in enumerate(LABEL_COLS):
        ax = axes.flat[i]
        t, p = tm["trues"][:, i], tm["preds"][:, i]
        ax.scatter(t, p, s=4, alpha=0.3)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1)
        ax.set_title(f"{c}  (MAE={tm['per_param'][c]['mae']:.3f})")
        ax.set_xlabel("true")
        ax.set_ylabel("pred")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    name = ckpt.get("model_name", "unknown")
    build_kw = ckpt.get("config") or {}
    model, cfg = build_model(name, pretrained=False, **build_kw)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    img_size = cfg["input_size"][-1]
    print(f"model={name} {build_kw}  img={img_size}  device={device}")

    normalizer = LabelNormalizer(args.dataset_root / "norm_stats.json")
    ds = FisheyeDataset(args.dataset_root, args.split, normalizer, img_size,
                        cfg["mean"], cfg["std"], train=False)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    print(f"{args.split}={len(ds)}")

    tm = run_test(model, loader, normalizer, device)
    print(f"\nTEST norm_loss = {tm['norm_loss']:.4f}\n")
    print(f"{'param':>5} | {'MAE':>10} | {'RMSE':>10}")
    print("-" * 33)
    for c in LABEL_COLS:
        print(f"{c:>5} | {tm['per_param'][c]['mae']:>10.4f} | {tm['per_param'][c]['rmse']:>10.4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cols = [f"pred_{c}" for c in LABEL_COLS] + [f"true_{c}" for c in LABEL_COLS]
    pd.DataFrame(np.hstack([tm["preds"], tm["trues"]]), columns=cols).to_csv(
        args.out_dir / "predictions.csv", index=False)
    scatter(tm, args.out_dir / "pred_vs_true.png",
            f"Predicted vs ground-truth parameters ({name}, {args.split})")

    fps = bench_fps(model, device, img_size)
    print("\n" + json.dumps(fps, indent=2))

    summary = {
        "best_epoch": ckpt.get("epoch"),
        "best_val_norm_loss": ckpt.get("val_norm_loss"),
        "test_norm_loss": tm["norm_loss"],
        "test_per_param": tm["per_param"],
        "fps": fps,
        "config": {"model_name": name, "img_size": img_size, **build_kw,
                   **(ckpt.get("train_config") or {})},
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out_dir}/metrics.json, predictions.csv, pred_vs_true.png")


if __name__ == "__main__":
    main()
