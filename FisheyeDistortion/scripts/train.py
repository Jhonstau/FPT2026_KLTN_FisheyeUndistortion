"""
Train TinyViT-21M to regress the 8 KB parameters (k1..k4, fx,fy,cx,cy).

AdamW + cosine schedule with linear warmup, AMP (fp16), SmoothL1 loss on z-scored targets.
Reports per-parameter MAE/RMSE in REAL units each epoch, saves the best checkpoint, and
writes a metrics.json summary. Mirrors the Kaggle notebook logic for local debugging.

Usage
-----
    python train.py --epochs 40 --batch 128
    python train.py --subset 200 --epochs 30 --batch 32 --no-pretrained-ok   # overfit check
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LABEL_COLS, FisheyeDataset, LabelNormalizer
from model import MODEL_NAME, VARIANTS, build_model, resolve_model_name


def lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup then cosine decay to 0."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model, loader, normalizer, device) -> dict:
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            out = model(x).float()
        preds.append(out.cpu())
        trues.append(y)
    preds = torch.cat(preds)
    trues = torch.cat(trues)
    norm_loss = torch.nn.functional.smooth_l1_loss(preds, trues).item()

    # denormalize to real units for interpretable per-param metrics
    p = normalizer.denormalize(preds.numpy())
    t = normalizer.denormalize(trues.numpy())
    abs_err = np.abs(p - t)
    sq_err = (p - t) ** 2
    per_param = {
        col: {"mae": float(abs_err[:, i].mean()), "rmse": float(np.sqrt(sq_err[:, i].mean()))}
        for i, col in enumerate(LABEL_COLS)
    }
    return {"norm_loss": norm_loss, "per_param": per_param,
            "preds_real": p, "trues_real": t}


def fmt_metrics(m: dict) -> str:
    cols = " ".join(f"{c}:{m['per_param'][c]['mae']:.3f}" for c in LABEL_COLS)
    return f"norm_loss={m['norm_loss']:.4f} | MAE  {cols}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=Path(__file__).parent.parent / "dataset")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent.parent / "runs" / "phase2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=2)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None, help="limit train+val size (debug/overfit)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--model-name", default=MODEL_NAME,
                    help=f"variant key ({'/'.join(VARIANTS)}), 'tinycnn', or a full timm name")
    ap.add_argument("--width", type=float, default=1.5, help="tinycnn only: channel multiplier")
    ap.add_argument("--img-size", type=int, default=160, help="tinycnn only: input resolution")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.model_name = resolve_model_name(args.model_name)
    # tinycnn is not a timm model, so its shape args have to be passed explicitly
    build_kw = ({"width": args.width, "img_size": args.img_size}
                if args.model_name.startswith("tinycnn") else {})

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  model={args.model_name}  out={args.out_dir}")

    model, cfg = build_model(args.model_name, pretrained=not args.no_pretrained, **build_kw)
    model = model.to(device)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    mean, std, img_size = cfg["mean"], cfg["std"], cfg["input_size"][-1]

    normalizer = LabelNormalizer(args.dataset_root / "norm_stats.json")
    train_ds = FisheyeDataset(args.dataset_root, "train", normalizer, img_size, mean, std,
                              train=True, subset=args.subset)
    val_split = "train" if args.subset else "val"  # overfit check: eval on same data
    val_ds = FisheyeDataset(args.dataset_root, val_split, normalizer, img_size, mean, std,
                            train=False, subset=args.subset)
    print(f"train={len(train_ds)}  val({val_split})={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # recorded into the checkpoint so eval_model.py can emit the same `config` block the
    # Kaggle notebooks write -- otherwise a local run's metrics.json would not be comparable.
    train_config = {"batch": args.batch, "epochs": args.epochs, "lr": args.lr, "wd": args.wd,
                    "warmup_epochs": args.warmup_epochs, "patience": args.patience,
                    "num_workers": args.num_workers, "seed": args.seed,
                    "pretrained": not args.no_pretrained}

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    crit = torch.nn.SmoothL1Loss()

    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(steps_per_epoch * args.warmup_epochs)

    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history = []
    step = 0

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_factor(step, total_steps, warmup_steps)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                out = model(x)
                loss = crit(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{opt.param_groups[0]['lr']:.2e}")

        train_loss = running / steps_per_epoch
        val_m = evaluate(model, val_loader, normalizer, device)
        dt = time.time() - t0
        print(f"[epoch {epoch+1}] train_loss={train_loss:.4f}  val_{fmt_metrics(val_m)}  ({dt:.0f}s)")

        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "val_norm_loss": val_m["norm_loss"], "val_per_param": val_m["per_param"]})

        if val_m["norm_loss"] < best_val:
            best_val = val_m["norm_loss"]
            best_epoch = epoch + 1
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": best_epoch,
                        "val_norm_loss": best_val, "cfg": cfg,
                        "model_name": args.model_name,
                        "config": build_kw,
                        "train_config": train_config}, args.out_dir / "best.pt")
            print(f"  -> saved best.pt (val_norm_loss={best_val:.4f})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  early stop (no improvement for {args.patience} epochs)")
                break

    with open(args.out_dir / "history.json", "w") as f:
        json.dump({"best_epoch": best_epoch, "best_val_norm_loss": best_val,
                   "history": history}, f, indent=2)
    print(f"\nDONE  best_epoch={best_epoch}  best_val_norm_loss={best_val:.4f}")


if __name__ == "__main__":
    main()
