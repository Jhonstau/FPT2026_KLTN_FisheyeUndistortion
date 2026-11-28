"""Download the five checkpoints from Hugging Face Hub into models/<name>/<name>.pt.

    pip install huggingface_hub
    python scripts/download_models.py                  # all checkpoints
    python scripts/download_models.py --repo <user>/<repo>
"""
import argparse
from pathlib import Path

HF_REPO = "Jhonstau/FPT2026_KLTN_FisheyeUndistortion"
MODELS = ["MobileViTv2", "InceptionV3", "TinyCNN", "BezierLaneNet", "YOLO26n"]
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=HF_REPO, help="Hugging Face model repository")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    for name in a.models:
        path = hf_hub_download(a.repo, f"{name}/{name}.pt", local_dir=ROOT / "models")
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
