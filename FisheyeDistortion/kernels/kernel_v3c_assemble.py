# Dataset C from the v3 generator outputs (user, 2026-11-01): every flat image + every panorama square.
# Same layout as A/ and B/ in fisheye-v3-dataset: C/<split>.zip (images + labels.csv), labels_<split>.csv,
# norm_stats.json from its own train split. Splits come from the generators (source-file hash), so no
# photo or panorama is in two splits. The `kind` column (flat / pano_square) is kept for per-kind scoring.
import json, zipfile
from pathlib import Path
import pandas as pd

LABEL_COLS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
zips = sorted(Path("/kaggle/input").rglob("v3_*_*.zip"))
print([str(z) for z in zips], flush=True)
TMP, OUT = Path("/tmp/v3_asm"), Path("/kaggle/working/C")
OUT.mkdir(parents=True, exist_ok=True)
for split in ("train", "val", "test"):
    frames = []
    for z in [z for z in zips if z.stem.endswith("_" + split)]:
        with zipfile.ZipFile(z) as zf:
            zf.extractall(TMP / z.stem)
        df = pd.read_csv(TMP / z.stem / split / "labels.csv")
        df["_img"] = [str(TMP / z.stem / split / "images" / f) for f in df["filename"]]
        frames.append(df)
    part = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert part["filename"].is_unique, "filename clash between shards"
    lab = part.drop(columns=["_img"])
    lab.to_csv(OUT / f"labels_{split}.csv", index=False)
    with zipfile.ZipFile(OUT / f"{split}.zip", "w", zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{split}/labels.csv", lab.to_csv(index=False))
        for f, src in zip(part["filename"], part["_img"]):
            zf.write(src, f"{split}/images/{f}")
    print("C", split, len(part), part["kind"].value_counts().to_dict(), flush=True)
    if split == "train":
        stats = {c: {"mean": float(lab[c].mean()), "std": float(lab[c].std()),
                     "min": float(lab[c].min()), "max": float(lab[c].max())} for c in LABEL_COLS}
        (OUT / "norm_stats.json").write_text(json.dumps(stats, indent=2))
print("done:", sorted(str(p.relative_to(OUT.parent)) for p in OUT.rglob("*") if p.is_file()))
