"""Upload the nine checkpoints in models/ to a GitHub release with the GitHub CLI (checklist 6.3).

    gh auth login
    python scripts/upload_models.py                  # creates release models-v2, or adds / replaces its files
    python scripts/upload_models.py --tag models-v3  # a new release (created if it does not exist)

The SHA-256 lines printed at the end go into download_models.py (SHA256, and TAG for a new release).
"""
import argparse
import subprocess

from download_models import MODELS, REPO, ROOT, TAG, sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    files = [ROOT / "models" / n / f"{n}.pt" for n in MODELS]
    exists = subprocess.run(["gh", "release", "view", a.tag, "--repo", REPO], capture_output=True).returncode == 0
    if exists:
        subprocess.run(["gh", "release", "upload", a.tag, *map(str, files), "--repo", REPO, "--clobber"], check=True)
    else:
        subprocess.run(["gh", "release", "create", a.tag, *map(str, files), "--repo", REPO, "--target", "main",
                        "--title", f"Model checkpoints {a.tag}", "--notes", "Checkpoints of the nine models."],
                       check=True)
    for n, f in zip(MODELS, files):
        print(f'    "{n}": "{sha256(f)}",')
    print(f"https://github.com/{REPO}/releases/tag/{a.tag}")


if __name__ == "__main__":
    main()
