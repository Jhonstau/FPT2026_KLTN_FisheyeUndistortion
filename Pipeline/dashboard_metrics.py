"""Baseline vs proposed numbers for the dashboard's model comparison tab.

Every number is read from the run artefacts already in the repo (metrics.json, Kaggle logs,
checkpoints) instead of being typed in, so the dashboard always matches the files the report
was written from. A missing file gives `None` for that block and the dashboard says so.
"""
import json
import re
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FISHEYE = PROJECT_ROOT / "FisheyeDistortion" / "models"
OBJDET = PROJECT_ROOT / "ObjectDetection" / "kaggle_upload" / "fetched"
LANE_BASELINE = (PROJECT_ROOT / "LaneDetection" / "LaneDetection_baseline" / "kaggle_upload" / "fetched"
                 / "bezier-baseline-v2" / "runs" / "ResNet18_Bezier_baseline_v2")
LANE_PROPOSED_CKPT = PROJECT_ROOT / "Pipeline" / "models" / "YOLO26n_Bezier" / "best.pt"
PIPELINE_FPS = PROJECT_ROOT / "Pipeline" / "Pipeline" / "kaggle_output" / "fps.json"

PARAMS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
CLASSES = ["pedestrian", "bicycle", "motorcycle", "vehicle"]
_BN_BUFFERS = ("running_mean", "running_var", "num_batches_tracked")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# Undistortion models on the v3 D test set (4,480 images). Run names as in eval.json; every seed counts.
UNDISTORTION_MODELS = [
    # (display name, role, eval.json name prefix, bench_cpu.json key, run folder for T4 latency + parameters)
    ("TinyCNN-224", "Baseline", "TinyCNN-224 run_", "TinyCNN-224", "fisheye-tinycnn-224-v3-d"),
    ("TinyViT-5M", "Baseline", "TinyViT-5M run_", "TinyViT-5M", "fisheye-tinyvit-5m-v3-d"),
    ("TinyViT-21M", "Earlier proposal", "TinyViT-21M run_3", "TinyViT-21M", "fisheye-tinyvit-21m-v3-d"),
    ("Our model", "Proposed", "Polar run_", "Polar", "fisheye-polar-w1-v3d"),
]
EVAL_V3 = FISHEYE / "kout" / "fisheye-v3-eval2" / "eval.json"
BENCH_CPU = PROJECT_ROOT / "FisheyeDistortion" / "out" / "polar_report" / "bench_cpu.json"


def _mean_std(values):
    import statistics as st
    return (st.mean(values), st.stdev(values) if len(values) > 1 else 0.0) if values else (None, None)


def _run_label(display: str, run: str) -> str:
    """eval.json run name as shown on the page: 'Polar run_6 (v3 D dataset, seed 1)' becomes
    'Our model run_6 (seed 1)' (display name first, no dataset version or letter)."""
    head, _, tail = run.partition(" (")
    label = display + " " + head.split(" ")[-1]
    seed = [p.strip() for p in tail.rstrip(")").split(",") if p.strip().startswith("seed")]
    return label + (f" ({seed[0]})" if seed else "")


def undistortion() -> dict | None:
    """Grid pixel error and PSNR on the D test set (mean and standard deviation over seeds), with
    parameters and latency, for the two baselines, TinyViT-21M and our model."""
    ev, bench = _read_json(EVAL_V3), _read_json(BENCH_CPU)
    if not (ev and bench):
        return None
    rows = []
    for name, role, prefix, bench_key, run in UNDISTORTION_MODELS:
        runs = [r for r in ev["results"] if r["model"].startswith(prefix) and "v3 D dataset" in r["model"]]
        test = [r for r in runs if r["test"] == "D test"]
        unseen = [r for r in runs if r["test"] == "D test, unseen places"]
        if not test:
            return None
        m = _read_json(FISHEYE / "kout" / run / "metrics.json") or {}
        t4 = m.get("cost", {}).get("t4_fp32_ms") or m.get("fps", {}).get("model_ms")
        cpu = bench[bench_key]["ms_median"] + (bench["polar_unwrap_ms"] if bench_key == "Polar" else 0.0)
        grid, grid_sd = _mean_std([r["grid_px_mean"] for r in test])
        psnr, psnr_sd = _mean_std([r["psnr_median"] for r in test])
        rows.append({"model": name, "role": role, "seeds": len(test), "n_test": test[0]["n"],
                     "grid_px": grid, "grid_px_sd": grid_sd, "psnr": psnr, "psnr_sd": psnr_sd,
                     "grid_px_unseen": _mean_std([r["grid_px_mean"] for r in unseen])[0],
                     "params_m": bench[bench_key]["params_M"], "cpu_ms": cpu, "t4_ms": t4,
                     "runs": sorted({_run_label(name, r["model"]) for r in test})})
    return {"rows": rows, "polar_unwrap_ms": bench["polar_unwrap_ms"]}


def _parse_yolo_log(log_path: Path) -> dict:
    """Per-class test rows + model size from an Ultralytics Kaggle log. The test split is
    validated last, so the last row seen for each class is the test result."""
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    rows = {}
    pattern = (r'"data":"\s+(all|' + "|".join(CLASSES) + r')\s+(\d+)\s+(\d+)\s+'
               r'([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\\n"')
    for m in re.finditer(pattern, text):
        rows[m.group(1)] = {"images": int(m.group(2)), "boxes": int(m.group(3)),
                            "precision": float(m.group(4)), "recall": float(m.group(5)),
                            "map50": float(m.group(6)), "map50_95": float(m.group(7))}
    size = re.findall(r"summary \(fused\): \d+ layers, ([\d,]+) parameters, [^,]+, ([\d.]+) GFLOPs", text)
    params_m, gflops = (int(size[-1][0].replace(",", "")) / 1e6, float(size[-1][1])) if size else (None, None)
    return {"rows": rows, "params_m": params_m, "gflops": gflops}


def detection() -> dict | None:
    runs = {"YOLO11n": OBJDET / "objdet-yolo11n-baseline", "YOLO26n": OBJDET / "objdet-yolo26n-baseline"}
    fps = _read_json(PIPELINE_FPS) or {}
    out = {}
    for name, run in runs.items():                       # a missing run (e.g. YOLO11n in the release) is skipped
        logs = list(run.glob("*.log"))
        if not logs:
            continue
        parsed = _parse_yolo_log(logs[0])
        if "all" not in parsed["rows"]:
            continue
        parsed["pipeline_fps"] = fps.get(name.lower())
        out[name] = parsed
    return out or None


def _count_params(state: dict) -> float:
    return sum(v.numel() for k, v in state.items()
               if hasattr(v, "numel") and not k.endswith(_BN_BUFFERS)) / 1e6


def lane() -> dict | None:
    base_ckpt = LANE_BASELINE / "best.pt"
    test = _read_json(LANE_BASELINE / "test_summary.json")
    if not (base_ckpt.exists() and test):
        return None
    out = {}
    for name, path in (("BézierLaneNet-ResNet18", base_ckpt), ("BézierLaneNet-YOLO", LANE_PROPOSED_CKPT)):
        if not path.exists():                            # the retired YOLO26n-Bezier is not in the release
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        out[name] = {"val_f1": float(ckpt["F1"]), "epoch": int(ckpt["epoch"]),
                     "params_m": _count_params(ckpt["model"])}
    out["BézierLaneNet-ResNet18"]["test"] = {
        "f1": test["micro"]["F1"], "precision": test["micro"]["precision"],
        "recall": test["micro"]["recall"], "n_test": test["n_test"],
        "per_dataset": {d["dataset"]: d["F1"] for d in test["per_dataset"]},
    }
    return out
