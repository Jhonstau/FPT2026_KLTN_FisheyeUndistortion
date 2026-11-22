"""
Collect every variant's Kaggle results into one comparison table.

Pulls each finished kernel's metrics.json, pairs it with locally-measured cost (params / MACs /
int8 size), and renders the ablation table + a cost-vs-accuracy plot.

Runs that haven't finished are simply left blank, so this is safe to run at any point.

Usage:
    python scripts/compare_variants.py                 # fetch + table
    python scripts/compare_variants.py --no-fetch      # use already-downloaded results
    python scripts/compare_variants.py --plot          # also write the tradeoff figure
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent))      # _tools/
from model import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "models"
USER = "dangnguyenminhduy"

# variant -> (kernel slug, label, build kwargs, input size)
VARIANTS = {
    "tinyvit_5m":  ("fisheye-tinyvit-5m",  "TinyViT-5M",  {"model_name": "5m"}, 224),
    "tinyvit_11m": ("fisheye-tinyvit-11m", "TinyViT-11M", {"model_name": "11m"}, 224),
    # NOT fisheye-distortion: that June run used an older version of the dataset with a different
    # test split, so its numbers aren't comparable. This is the re-run on the current data.
    "tinyvit_21m": ("fisheye-tinyvit-21m", "TinyViT-21M", {"model_name": "21m"}, 224),
    "tinycnn_224": ("fisheye-tinycnn-224", "TinyCNN-224",
                   {"model_name": "tinycnn", "width": 1.5, "img_size": 224}, 224),
    "tinycnn_160": ("fisheye-tinycnn-160", "TinyCNN-160",
                   {"model_name": "tinycnn", "width": 1.5, "img_size": 160}, 160),
    # Trained locally (scripts/train.py + scripts/eval_model.py), not on Kaggle -- the slug is
    # kept for symmetry but fetch() simply finds nothing and falls back to the local metrics.json.
    "resnet18":    ("fisheye-resnet-18", "ResNet-18", {"model_name": "resnet18"}, 224),
}

# Non-learned baselines: no weights, no training loss, so they carry per-parameter errors only.
# Listed separately because cost() would try to build a torch model for them.
CLASSICAL = {
    "classical_canny_hough": "Canny+Hough (classical)",
}
LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]

# ESP32-S3 budget: ~8 MB PSRAM total but realistically <1 MB for weights, and the core manages
# only ~0.1-0.4 GMAC/s int8. Anything past these is not deployable, regardless of accuracy.
ESP32_MAX_MB = 1.0
ESP32_MAX_GMACS = 0.1


def fetch(variant: str) -> dict | None:
    """Download this kernel's metrics.json if the run has finished. None if not ready."""
    slug, *_ = VARIANTS[variant]
    out = RESULTS / variant
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output",
                    f"{USER}/{slug}", "-p", str(out)],
                   capture_output=True, text=True)
    f = out / "metrics.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def cost(variant: str) -> dict:
    """Params / MACs / int8 weight size, measured locally (never downloads weights)."""
    from fvcore.nn import FlopCountAnalysis

    _, _, kw, img = VARIANTS[variant]
    try:
        from timm.layers import set_fused_attn
        set_fused_attn(False)          # else fvcore can't see the attention matmuls
    except Exception:
        set_fused_attn = None
    model, _ = build_model(pretrained=False, **kw)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    fca = FlopCountAnalysis(model, torch.randn(1, 3, img, img))
    fca.unsupported_ops_warnings(False); fca.uncalled_modules_warnings(False)
    macs = fca.total()
    if set_fused_attn:
        set_fused_attn(True)
    return {"params": n, "gmacs": macs / 1e9, "int8_mb": n / 1e6, "img": img}


def m_missing(r) -> bool:
    """True when a row has no trained-loss number to place on the cost/accuracy plot."""
    return (r.get("metrics") or {}).get("test_norm_loss") is None


def esp32_verdict(c: dict) -> str:
    if c["int8_mb"] > ESP32_MAX_MB or c["gmacs"] > ESP32_MAX_GMACS:
        return "no"
    return "yes"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true", help="skip Kaggle download")
    ap.add_argument("--plot", action="store_true", help="write the cost-vs-accuracy figure")
    args = ap.parse_args()

    rows = []
    for v, (slug, label, _, _) in VARIANTS.items():
        c = cost(v)
        m = None if args.no_fetch else fetch(v)
        if m is None:                                   # fall back to a previous download
            f = RESULTS / v / "metrics.json"
            m = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        rows.append({"variant": v, "label": label, "cost": c, "metrics": m})

    # ---- cost + accuracy table ----
    print(f"\n{'model':<14}{'input':>6}{'params':>11}{'GMACs':>8}{'int8 MB':>9}"
          f"{'ESP32':>7}{'cx MAE':>9}{'fx MAE':>9}{'k1 MAE':>9}{'test loss':>11}")
    print("-" * 93)
    for r in rows:
        c, m = r["cost"], r["metrics"]
        pp = (m or {}).get("test_per_param", {})
        g = lambda k: f"{pp[k]['mae']:.3f}" if k in pp else "--"
        loss = f"{m['test_norm_loss']:.4f}" if m and "test_norm_loss" in m else "pending"
        print(f"{r['label']:<14}{c['img']:>6}{c['params']:>11,}{c['gmacs']:>8.2f}"
              f"{c['int8_mb']:>9.2f}{esp32_verdict(c):>7}"
              f"{g('cx'):>9}{g('fx'):>9}{g('k1'):>9}{loss:>11}")

    # ---- non-learned baselines ----
    for variant, label in CLASSICAL.items():
        f = RESULTS / variant / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        pp = m.get("test_per_param", {})
        g = lambda k: f"{pp[k]['mae']:.3f}" if k in pp else "--"
        cfg = m.get("config", {})
        n = cfg.get("n", "?")
        print(f"{label:<14}{cfg.get('img_size',''):>6}{'-':>11}{'-':>8}{'-':>9}{'n/a':>7}"
              f"{g('cx'):>9}{g('fx'):>9}{g('k1'):>9}{'n/a':>11}   (no training; n={n})")
        rows.append({"variant": variant, "label": label,
                     "cost": {"params": 0, "gmacs": 0.0, "int8_mb": 0.0,
                              "img": cfg.get("img_size")},
                     "metrics": m, "classical": True})

    done = [r for r in rows if r["metrics"]]
    print(f"\n{len(done)}/{len(rows)} runs finished.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {r["variant"]: {"label": r["label"], "cost": r["cost"], "metrics": r["metrics"]}
               for r in rows}
    (RESULTS / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {RESULTS / 'comparison.json'}")

    if args.plot and done:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        for r in done:
            if r.get("classical") or m_missing(r):
                continue                      # no weight size / training loss to plot
            c, m = r["cost"], r["metrics"]
            ax.scatter(c["int8_mb"], m["test_norm_loss"], s=70)
            ax.annotate(r["label"], (c["int8_mb"], m["test_norm_loss"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.axvline(ESP32_MAX_MB, ls="--", c="crimson", lw=1)
        ax.text(ESP32_MAX_MB, ax.get_ylim()[1], " ESP32-S3 limit", c="crimson",
                fontsize=8, va="top")
        ax.set_xscale("log")
        ax.set_xlabel("int8 weight size (MB, log)")
        ax.set_ylabel("test loss (lower = better)")
        ax.set_title("Accuracy vs deployment cost")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = ROOT / "figures" / "ablation_tradeoff.png"
        fig.savefig(out, dpi=130)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
