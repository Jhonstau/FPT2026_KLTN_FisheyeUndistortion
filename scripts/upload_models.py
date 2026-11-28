"""Upload the checkpoints and the small result files in models/ to Hugging Face Hub (checklist 6.3).

    hf auth login                                      # token with write access
    python scripts/upload_models.py --repo <user>/<repo>

The repository is created public if it does not exist. models/README.md becomes the model card.
"""
import argparse
from pathlib import Path

from download_models import HF_REPO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=HF_REPO)
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(repo_id=a.repo, folder_path=ROOT / "models", repo_type="model",
                      commit_message="Checkpoints and result files")
    print(f"https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
