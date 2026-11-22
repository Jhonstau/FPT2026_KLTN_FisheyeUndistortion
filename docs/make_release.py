"""Copy only what is needed into the clean release folder (checklist 6.1-6.4).

    .venv/Scripts/python.exe docs/make_release.py                       # -> D:/Code Stuffs/FPT2026_KLTN_FisheyeUndistortion
    .venv/Scripts/python.exe docs/make_release.py --out <folder>

The folder keeps the repository's own layout, so every path in the code, tests, Dockerfile and docker-compose.yml
still works. Re-running it refreshes the copied files (files that exist only in the release, such as README.md,
CHECKPOINTS.md and deliverables/, are written by this script too). It never copies datasets, Kaggle keys, drafts,
the street video (not published, see the report's ethics section), YOLO11n or the retired lane models.
"""
import argparse
import fnmatch
import hashlib
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
DEFAULT_OUT = SRC.parent / "FPT2026_KLTN_FisheyeUndistortion"

KOUT = "FisheyeDistortion/models/kout"
LANE_RUN = "LaneDetection/LaneDetection_baseline/kaggle_upload/fetched/bezier-baseline-v2"
YOLO_RUN = "ObjectDetection/kaggle_upload/fetched/objdet-yolo26n-baseline"

INCLUDE = [
    # repository files
    "LICENSE", ".dockerignore", "docker-compose.yml", "docker-compose.gpu.yml", "pytest.ini", "ruff.toml",
    ".github/workflows/*.yml", "docker/**", "media/.gitkeep", "tests/**",
    # pipeline, dashboard, warning module
    "Pipeline/dashboard.py", "Pipeline/dashboard_engine.py", "Pipeline/dashboard_extras.py",
    "Pipeline/dashboard_metrics.py", "Pipeline/pipeline.py", "Pipeline/app.py", "Pipeline/benchmark_optimization.py",
    "Pipeline/dashboard_static/**", "Pipeline/utils/**", "Pipeline/warning/**",
    "Pipeline/Pipeline/kaggle_output/fps.json",
    "Pipeline/models/YOLO26n/best.pt",
    # lens estimation: data generation, models, training kernels, evaluation
    "FisheyeDistortion/scripts/**", "FisheyeDistortion/config/**", "FisheyeDistortion/kernels/**",
    "FisheyeDistortion/requirements.txt", "FisheyeDistortion/line_marker.html", "FisheyeDistortion/kb_tuner.html",
    f"{KOUT}/fisheye-polar-w1-v3d/*", f"{KOUT}/fisheye-polar-w1-v3d-seed1/*", f"{KOUT}/fisheye-polar-w1-v3d-seed2/*",
    f"{KOUT}/fisheye-tinyvit-21m-v3-d/*",
    f"{KOUT}/fisheye-tinyvit-5m-v3-d/*", f"{KOUT}/fisheye-tinyvit-5m-v3-d-seed1/*", f"{KOUT}/fisheye-tinyvit-5m-v3-d-seed2/*",
    f"{KOUT}/fisheye-tinycnn-224-v3-d/*", f"{KOUT}/fisheye-tinycnn-224-v3-d-seed1/*", f"{KOUT}/fisheye-tinycnn-224-v3-d-seed2/*",
    f"{KOUT}/fisheye-v3-eval2/eval.json", f"{KOUT}/stress-test/stress_test.csv", f"{KOUT}/fisheye-polar-study/study.json",
    "FisheyeDistortion/out/polar_report/bench_cpu.json",
    "FisheyeDistortion/kaggle_upload/dataset_v3_panoramas*/panorama_sources.csv",   # pinned panorama splits
    # lane detection: data preparation notebooks, model code, training kernel, the run used
    "LaneDetection/model/baseline_model.py", "LaneDetection/model/utils/**", "LaneDetection/utils/**",
    "LaneDetection/LaneDetection_baseline/build_kaggle_bezier.py",
    "LaneDetection/LaneDetection_baseline/kaggle_upload/bezier_pkg/**",
    "LaneDetection/LaneDetection_baseline/kaggle_upload/kernel/**",
    "LaneDetection/LaneDetection_baseline/kaggle_upload/prep_*/**",
    f"{LANE_RUN}/*.log", f"{LANE_RUN}/runs/ResNet18_Bezier_baseline_v2/*",
    "LaneDetection/failure_analysis/lane_failures.py",
    # object detection: dataset building, training kernel, the run used
    "ObjectDetection/build_kaggle_raw_csv.py", "ObjectDetection/build_kaggle_yolo26n.py",
    "ObjectDetection/YOLO26n_baseline/**", "ObjectDetection/failure_analysis/objdet_failures.py",
    "ObjectDetection/kaggle_upload/objdet_pkg/**", "ObjectDetection/kaggle_upload/yolo26n_pkg/**",
    "ObjectDetection/kaggle_upload/kernel_objdet/**", "ObjectDetection/kaggle_upload/kernel_objdet_raw/**",
    "ObjectDetection/kaggle_upload/kernel_yolo26n/**",
    f"{YOLO_RUN}/*.log", f"{YOLO_RUN}/*.json", f"{YOLO_RUN}/*.yaml", f"{YOLO_RUN}/runs/**",
    # documentation and evidence
    "docs/evidence/**", "docs/slides/**", "docs/architecture/**", "docs/make_release.py",
]
EXCLUDE = ["*/__pycache__/*", "*.pyc", "*/.ipynb_checkpoints/*", "*/last.pt", "*/ckpt/*", "*/weights/*",
           "kaggle*.json", "*.mp4", "*.zip", "*~$*"]
CHECKPOINTS = [
    ("Our lens model (proposed), seed 42, used by the pipeline", f"{KOUT}/fisheye-polar-w1-v3d/best.pt"),
    ("Our lens model, seed 1", f"{KOUT}/fisheye-polar-w1-v3d-seed1/best.pt"),
    ("Our lens model, seed 2", f"{KOUT}/fisheye-polar-w1-v3d-seed2/best.pt"),
    ("TinyViT-21M (large reference lens model)", f"{KOUT}/fisheye-tinyvit-21m-v3-d/best.pt"),
    ("TinyViT-5M (lens baseline)", f"{KOUT}/fisheye-tinyvit-5m-v3-d/best.pt"),
    ("TinyCNN-224 (lens baseline)", f"{KOUT}/fisheye-tinycnn-224-v3-d/best.pt"),
    ("BezierLaneNet ResNet-18 (lanes)", f"{LANE_RUN}/runs/ResNet18_Bezier_baseline_v2/best.pt"),
    ("YOLO26n (vehicles and road users)", "Pipeline/models/YOLO26n/best.pt"),
]
DELIVERABLES = ["Report_Fisheye_ADAS_Final.docx", "Report_Fisheye_ADAS_Final.pdf",
                "Slides_Review3_Fisheye_ADAS_EN.pptx", "Slides_Review3_Fisheye_ADAS_EN.pdf"]


def wanted(rel: str) -> bool:
    if any(fnmatch.fnmatch(rel, e) or fnmatch.fnmatch(Path(rel).name, e) for e in EXCLUDE):
        return False
    return True


def collect():
    files = set()
    for pat in INCLUDE:
        if pat.endswith("**"):                     # pathlib (Python 3.12): "dir/**" matches folders only
            pat += "/*"
        for p in SRC.glob(pat):
            if p.is_file():
                rel = p.relative_to(SRC).as_posix()
                if wanted(rel):
                    files.add(rel)
    return sorted(files)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checkpoints_md(out: Path):
    rows = []
    for name, rel in CHECKPOINTS:
        p = out / rel
        if p.exists():
            rows.append(f"| {name} | `{rel}` | {p.stat().st_size / 2**20:.1f} MB | `{sha256(p)[:16]}` |")
        else:
            rows.append(f"| {name} | `{rel}` | missing | |")
    (out / "CHECKPOINTS.md").write_text(
        "# Model checkpoints\n\n"
        "The checkpoints are in this folder at the paths the code expects, but they are not committed to git "
        "(`*.pt` is in `.gitignore`). For the hand-over (checklist 6.3) upload them to public storage (Hugging Face "
        "Hub or Google Drive) keeping the same relative paths, and put the link here:\n\n"
        "**Download link:** _to be added_\n\n"
        "| Model | Path | Size | SHA-256 (first 16 hex digits) |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
        "After downloading, place each file at its path and check it with "
        "`python -c \"import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()[:16])\" <file>`.\n",
        encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    out = a.out
    files = collect()
    total = 0
    for rel in files:
        s, d = SRC / rel, out / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if not d.exists() or d.stat().st_size != s.stat().st_size or d.stat().st_mtime < s.stat().st_mtime:
            shutil.copy2(s, d)
        total += s.stat().st_size
    deliv = out / "deliverables"
    deliv.mkdir(parents=True, exist_ok=True)
    for name in DELIVERABLES:
        if (SRC / name).exists():
            shutil.copy2(SRC / name, deliv / name)
        else:
            print("deliverable missing:", name)
    shutil.copy2(Path(__file__).parent / "release_files" / "README.md", out / "README.md")
    shutil.copy2(Path(__file__).parent / "release_files" / "gitignore", out / ".gitignore")
    shutil.copy2(Path(__file__).parent / "release_files" / "deliverables_README.md", deliv / "README.md")
    write_checkpoints_md(out)
    leaked = [p for p in out.rglob("kaggle*.json")]
    assert not leaked, f"Kaggle keys copied: {leaked}"
    print(f"{len(files)} files, {total / 2**20:.0f} MB -> {out}")


if __name__ == "__main__":
    main()
