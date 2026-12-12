"""This is the checkpoint download script. It puts the checkpoints in models/: every lens model with seeds 1, 2 and 3
(models/<name>/<name>_seed<seed>.pt) and the two detectors (models/<name>/<name>.pt).

To use it, run from the repository root:
    python scripts/download_models.py                          # every missing checkpoint
    python scripts/download_models.py --models SingleNet       # only some models (all their seeds)
    python scripts/download_models.py --force                  # download again even if the file is there

All checkpoints except SingleNet's come from the GitHub repository (they are in git); the three SingleNet checkpoints
(240 MB each, over GitHub's 100 MB file limit) come from Google Drive. Only the Python standard library is needed.
Every file is checked against its SHA-256 hash.
"""
import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

REPO = "Jhonstau/FPT2026_KLTN_FisheyeUndistortion"
# checkpoint file (relative to models/) -> SHA-256
SHA256 = {
    # lens estimation: our model, the two baselines, the three ablation runs of our model; seeds 1, 2, 3
    "OurModel/OurModel_seed1.pt": "9ee2db56699e7dddeebf66e7ea238ca2b3d11a84a24925a8d4c1326ee9c0b937",
    "OurModel/OurModel_seed2.pt": "540971a08d272b07b821496c9d5a7258515ee3041f360262d883e420af88212d",
    "OurModel/OurModel_seed3.pt": "2c3eca7cd12e89c3da7349a4900ee6a4f2aa4752988ea64cffdcb6779a3b73f9",
    "TinyCNN/TinyCNN_seed1.pt": "8aabef9439b4f0263ad94f776f9cb1c248d3d5f9045ba48e0e952a7d20c13d13",
    "TinyCNN/TinyCNN_seed2.pt": "b931ad1b88d8475e4d2295a04e048f6715d16d012532206f6ed7c0d488f0558a",
    "TinyCNN/TinyCNN_seed3.pt": "1297e856e59995f842e58394a08883a027e22af82f8d33882c82254c3e2ae14a",
    "SingleNet/SingleNet_seed1.pt": "db1005984e05509adac432f20f4aee8242106bb38caae803253b4896613bf2fa",   # not in git
    "SingleNet/SingleNet_seed2.pt": "416924807244f2da305ff385bbf399b9c6a4c6198a144cbf10150baf67a34da4",   # not in git
    "SingleNet/SingleNet_seed3.pt": "3e5a84115b0ac0af90740998b5ded9ea33ffbcaa236201a6cd6a3b7da5133bf4",   # not in git
    "OurModel_NoAttention/OurModel_NoAttention_seed1.pt": "14551b22c2ed03592bdc9808516989bc4674bbe8f4718d9a18a70e1511725795",
    "OurModel_NoAttention/OurModel_NoAttention_seed2.pt": "fb00348abe0530e3c9541ba7154404b8e0ed23eba15c88efe456f31c12f34c88",
    "OurModel_NoAttention/OurModel_NoAttention_seed3.pt": "c8f5fa1316082bcf74b91a441bf0cc5479563032fd8dea8bf61b89d9a78ad363",
    "OurModel_BaselineLoss/OurModel_BaselineLoss_seed1.pt": "d283d2030100e398eaec118cdb1bece4f3ab9047fe377f5916806dec909cfd03",
    "OurModel_BaselineLoss/OurModel_BaselineLoss_seed2.pt": "e4cba31bd02d365f85069ed67321ca00323e9355bf10bcfc66b8540d20bebeb7",
    "OurModel_BaselineLoss/OurModel_BaselineLoss_seed3.pt": "78db9b483b50eb6e5436a2d3c6cf6ed85c0266733fcd1dee05490c29a6a2ed36",
    "OurModel_NoAttention_BaselineLoss/OurModel_NoAttention_BaselineLoss_seed1.pt":
        "e8b37929471485af8ef967638e9bf80a7e04863c69cf72a74a92006464756b5f",
    "OurModel_NoAttention_BaselineLoss/OurModel_NoAttention_BaselineLoss_seed2.pt":
        "120b1f695b7effe36e7bebdc65067f118fbf25337edd97add4f06aace8f89adb",
    "OurModel_NoAttention_BaselineLoss/OurModel_NoAttention_BaselineLoss_seed3.pt":
        "b4eaafc256c008fad481b21124d8d60138d839de099698dca86ec6cf543d762b",
    # lane and vehicle detection
    "BezierLaneNet/BezierLaneNet.pt": "65909ba8d3cd1a4425221e13df89e88e0be7ffad79f9ef6541bb3c4a57f2d7c9",
    "YOLO26n_run2/YOLO26n_run2.pt": "44a02f844d7127466742194c22a9b04167459901f11ca5692d23d9943f4b40e4",   # YOLO26n
}
# files not in git: Google Drive file id (https://drive.google.com/file/d/<id>/view); all three are in the folder
# https://drive.google.com/drive/folders/1OGvYD3lUD6IsKXm0P0TufgKms67xhIz8
DRIVE_ID = {
    "SingleNet/SingleNet_seed1.pt": "1U3_DHgKhZYheYHDkBXXSUuziJSlB5L3m",
    "SingleNet/SingleNet_seed2.pt": "1S8hxD-W9IExqHSpfrPqgSuidPBdgZOOk",
    "SingleNet/SingleNet_seed3.pt": "1Zxi73cmiYF7FhOQaOUqIQRIYn4eZUrlG",
}
MODELS = list(dict.fromkeys(f.split("/")[0] for f in SHA256))
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def url_of(rel: str) -> str:
    if rel in DRIVE_ID:
        return f"https://drive.usercontent.google.com/download?id={DRIVE_ID[rel]}&export=download&confirm=t"
    return f"https://github.com/{REPO}/raw/main/models/{rel}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--force", action="store_true", help="download again even if a valid file exists")
    a = ap.parse_args()
    for rel, want in SHA256.items():
        if rel.split("/")[0] not in a.models:
            continue
        dst = ROOT / "models" / rel
        if dst.exists() and not a.force and sha256(dst) == want:
            print(f"{rel}: already there")
            continue
        if rel in DRIVE_ID and not DRIVE_ID[rel]:
            print(f"{rel}: no Google Drive link yet, skipped")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = url_of(rel)
        tmp = dst.with_suffix(".part")
        print(f"{rel}: {url}", flush=True)
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        got = sha256(tmp)
        if got != want:
            tmp.unlink()
            raise SystemExit(f"{rel}: SHA-256 mismatch ({got}), file removed")
        tmp.replace(dst)
        print(f"{rel}: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
