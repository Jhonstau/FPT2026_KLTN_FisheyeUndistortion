"""Download the nine checkpoints from the GitHub release into models/<name>/<name>.pt.

    python scripts/download_models.py                          # all checkpoints
    python scripts/download_models.py --models OurModel        # only some
    python scripts/download_models.py --force                  # download again even if the file is there

Only the Python standard library is needed. Every file is checked against its SHA-256 hash.
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

REPO = "Jhonstau/FPT2026_KLTN_FisheyeUndistortion"
TAG = "models-v2"
SHA256 = {
    # lens estimation: our model, the two baselines, the three ablation runs of our model
    "OurModel": "9a36947458d18bfbe22fffca392af760c323be02bd4cccd9fdf53a9d14f4dc98",
    "TinyCNN": "82b75ced09513416bede0223d17a30415bd5b41af4868c440532c7ed0a6eea0f",
    "SingleNet": "0c5d508c89302f72451f5dedc3db6034efd7f0d756681a75aaa3d3570ff1d6bf",   # 240 MB, not in git
    "OurModel_NoAttention": "d0ea9a9fbc107913626b78a9ec90a4488d470d33b389b0999821c2100f315e5c",
    "OurModel_BaselineLoss": "675f858d586dbd9f6136be26509adacb0ca2d792a6d0de99501637e345e740d1",
    "OurModel_NoAttention_BaselineLoss": "1b2235cf8c7070724ae7c4a14eb96a0554a27ddf5f7a14d1b12a4a2155bc9e45",
    # lane and vehicle detection
    "BezierLaneNet": "65909ba8d3cd1a4425221e13df89e88e0be7ffad79f9ef6541bb3c4a57f2d7c9",
    "YOLO26n_run2": "44a02f844d7127466742194c22a9b04167459901f11ca5692d23d9943f4b40e4",
    "YOLO26n": "4d269f09139d16c5122f11a2f3f550caac289992e346bce34ced02fd46f59c97",
}
MODELS = list(SHA256)
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--tag", default=TAG, help="GitHub release tag")
    ap.add_argument("--force", action="store_true", help="download again even if a valid file exists")
    a = ap.parse_args()
    for name in a.models:
        dst = ROOT / "models" / name / f"{name}.pt"
        if dst.exists() and not a.force and sha256(dst) == SHA256[name]:
            print(f"{name}: already there, {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/{REPO}/releases/download/{a.tag}/{name}.pt"
        tmp = dst.with_suffix(".part")
        print(f"{name}: {url}", flush=True)
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        got = sha256(tmp)
        if got != SHA256[name]:
            tmp.unlink()
            raise SystemExit(f"{name}: SHA-256 mismatch ({got}), file removed")
        tmp.replace(dst)
        print(f"{name}: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
