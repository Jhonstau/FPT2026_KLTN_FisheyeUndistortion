"""Download the six checkpoints from the GitHub release into models/<name>/<name>.pt.

    python scripts/download_models.py                          # all checkpoints
    python scripts/download_models.py --models MobileViTv2     # only some
    python scripts/download_models.py --force                  # download again even if the file is there

Only the Python standard library is needed. Every file is checked against its SHA-256 hash.
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

REPO = "Jhonstau/FPT2026_KLTN_FisheyeUndistortion"
TAG = "models-v1"
SHA256 = {
    "MobileViTv2": "936d55a019f67d2c151b99ac9a025ab471772db9ec8a85ef8b0bc1bc00094817",
    "InceptionV3": "3eb686fb652352b2a873da6ed0d2244a8edba073adac03a87caa7f8be93bdb92",
    "TinyCNN": "3a15373e2360a3d40ee4537360095703506aae8d96fad158b16d071674f58717",
    "MobileViTv2_NoAttention": "2f1f6ddeca6322d99d38e8a6f4f65ca28c2e80bba0588f3f589171c8d4f1288c",
    "BezierLaneNet": "65909ba8d3cd1a4425221e13df89e88e0be7ffad79f9ef6541bb3c4a57f2d7c9",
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
