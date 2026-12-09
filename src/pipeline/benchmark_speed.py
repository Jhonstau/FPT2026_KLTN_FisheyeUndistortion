"""This is the speed benchmark. It measures parameters, latency (mean and standard deviation over the runs, batch 1)
and memory of every part of the pipeline: the lens models, the undistortion remap, the lane detector, the vehicle
detector and one full frame (remap + both detectors), on the CPU and, if there is one, the GPU in FP32 and FP16.

To use it, download the checkpoints (scripts/download_models.py), then run:
    python src/pipeline/benchmark_speed.py                                  # everything, 100 runs per row
    python src/pipeline/benchmark_speed.py --parts lens --runs 50 --onnx    # lens models only, plus ONNX Runtime on CPU
    python src/pipeline/benchmark_speed.py --devices cpu --video media/sample.mp4
You will expect the input of the checkpoints in models/ and a fisheye frame (from --video, else the sample video,
else a random frame), and the output of a table on screen and outputs/benchmark/speed.csv.
"network" rows time the model forward on a ready tensor; "end to end" rows include resizing, normalising and decoding.
"""

import argparse
import copy
import csv
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent
for p in (ROOT, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("YOLO_CONFIG_DIR", str(SRC.parent / ".cache" / "ultralytics"))

import pipeline as P  # noqa: E402
from undistortion.lens_estimator import DEFAULT_MODEL, LABELS, MODELS, LensEstimator, checkpoint_path  # noqa: E402

OUT = SRC.parent / "outputs" / "benchmark"
PROC = psutil.Process()
DETECTORS = {"YOLO26n": P.DEFAULT_OBJECT_CKPT}


def timed(fn, runs, warmup, cuda):
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    base_gpu = torch.cuda.memory_allocated() if cuda else 0
    rss0 = PROC.memory_info().rss
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    mem = (torch.cuda.max_memory_allocated() - base_gpu) if cuda else max(0, PROC.memory_info().rss - rss0)
    mean = statistics.fmean(ts)
    return {"latency_ms": mean, "std_ms": statistics.pstdev(ts), "fps": 1000 / mean, "memory_mb": mem / 2 ** 20}


def n_params(module):
    return sum(p.numel() for p in module.parameters()) / 1e6


def load_frame(video):
    """One square 640 x 640 fisheye frame from the middle of the video, or a random frame."""
    path = Path(video) if video else None
    if path is None:
        try:
            path = P.find_sample_video()
        except Exception:                        # noqa: BLE001
            path = None
    if path and path.exists():
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) // 2))
        ok, f = cap.read()
        cap.release()
        if ok:
            h, w = f.shape[:2]
            s = min(h, w)
            f = f[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
            print(f"frame from {path}")
            return cv2.resize(f, (640, 640), interpolation=cv2.INTER_AREA)
    print("no video found: using a random frame")
    return np.random.default_rng(0).integers(0, 255, (640, 640, 3), dtype=np.uint8)


def bench_lens(a, frame, devices, rows):
    for name in MODELS:
        if not checkpoint_path(name).exists():
            print(f"skipped {name}: no checkpoint")
            continue
        for dev in devices:
            est = LensEstimator(name, device=dev)
            x = est._input([frame])
            size = checkpoint_path(name).stat().st_size / 2 ** 20
            for prec in (["fp32", "fp16"] if dev == "cuda" else ["fp32"]):
                half = prec == "fp16"

                def net():
                    with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=half):
                        est.model(x)

                def e2e():
                    with torch.autocast("cuda", torch.float16, enabled=half):
                        est.predict_params([frame])
                base = {"part": "lens", "model": LABELS[name], "device": dev, "precision": prec,
                        "params_M": n_params(est.model), "checkpoint_mb": size}
                rows.append({**base, "scope": "network", **timed(net, a.runs, a.warmup, dev == "cuda")})
                rows.append({**base, "scope": "end to end", **timed(e2e, a.runs, a.warmup, dev == "cuda")})
            if a.onnx and dev == "cpu":
                rows.append(onnx_row(name, est, x, a))
            est = None
            if dev == "cuda":
                torch.cuda.empty_cache()


def onnx_row(name, est, x, a):
    base = {"part": "lens", "model": LABELS[name], "device": "cpu", "precision": "fp32 ONNX Runtime",
            "scope": "network", "params_M": n_params(est.model)}
    try:
        import onnxruntime as ort
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}.onnx"
        torch.onnx.export(est.model.cpu(), x.cpu(), str(path), input_names=["image"], opset_version=17, dynamo=False)
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count()
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        xn = x.cpu().numpy()
        return {**base, "checkpoint_mb": path.stat().st_size / 2 ** 20,
                **timed(lambda: sess.run(None, {"image": xn}), a.runs, a.warmup, False)}
    except Exception as e:                       # noqa: BLE001
        print(f"ONNX export of {name} failed: {e!r}")
        return {**base, "error": repr(e)[:200]}


def undistorter_for(frame):
    est = LensEstimator(DEFAULT_MODEL, device="cpu")
    p = est.predict_median([frame], scale_to=640)
    params = [p[c] for c in ("k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy")]
    return P.FisheyeUndistorter(params, size=640, f_new=(params[4] + params[5]) / 2)


def bench_pipeline(a, frame, devices, rows, parts):
    und = undistorter_for(frame)
    view = np.ascontiguousarray(und(frame))
    if "remap" in parts:
        rows.append({"part": "undistortion", "model": "remap 640 x 640", "device": "cpu", "precision": "-",
                     "scope": "end to end", **timed(lambda: und(frame), a.runs, a.warmup, False)})
    for dev in devices:
        for det_name, det_ckpt in DETECTORS.items():
            if not det_ckpt.exists() or not P.DEFAULT_LANE_CKPT.exists():
                print(f"skipped {det_name}: missing checkpoint")
                continue
            pred = P.PipelinePredictor(object_checkpoint=det_ckpt, device=dev)
            x = pred.preprocess(view)
            for prec in (["fp32", "fp16"] if dev == "cuda" else ["fp32"]):
                pred.set_precision(prec)
                half = pred.precision == "fp16"
                cuda = dev == "cuda"
                if "detectors" in parts and det_name == next(iter(DETECTORS)):
                    def lane_net():
                        with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=half):
                            pred.lane_model(x)
                    lane = {"part": "lanes", "model": "BezierLaneNet ResNet-18", "device": dev, "precision": prec,
                            "params_M": n_params(pred.lane_model)}
                    rows.append({**lane, "scope": "network", **timed(lane_net, a.runs, a.warmup, cuda)})
                    rows.append({**lane, "scope": "end to end",
                                 **timed(lambda: pred._run_lanes([view]), a.runs, a.warmup, cuda)})
                if "detectors" in parts:
                    rows.append({"part": "road users", "model": det_name, "device": dev, "precision": prec,
                                 "scope": "end to end", "params_M": n_params(copy.deepcopy(pred.object_model.model).fuse(verbose=False)),
                                 **timed(lambda: pred._run_objects([view]), a.runs, a.warmup, cuda)})
                if "frame" in parts:
                    rows.append({"part": "full frame", "model": f"remap + BezierLaneNet + {det_name}", "device": dev,
                                 "precision": prec, "scope": "end to end",
                                 **timed(lambda: pred.predict(np.ascontiguousarray(und(frame))), a.runs, a.warmup,
                                         cuda)})
            pred = None
            if dev == "cuda":
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", default="lens,remap,detectors,frame", help="any of lens, remap, detectors, frame")
    ap.add_argument("--devices", default="cpu,cuda", help="cpu and / or cuda (cuda is skipped without a GPU)")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--video", help="fisheye video for the test frame (default: the sample video)")
    ap.add_argument("--onnx", action="store_true", help="also time the lens models in ONNX Runtime on the CPU")
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="CPU threads for PyTorch")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    parts = set(a.parts.split(","))
    devices = [d for d in a.devices.split(",") if d == "cpu" or (d == "cuda" and torch.cuda.is_available())]
    frame = load_frame(a.video)
    rows = []
    if "lens" in parts:
        bench_lens(a, frame, devices, rows)
    if parts & {"remap", "detectors", "frame"}:
        bench_pipeline(a, frame, devices, rows, parts)

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["part", "model", "device", "precision", "scope", "params_M", "checkpoint_mb", "latency_ms", "std_ms",
            "fps", "memory_mb", "error"]
    with open(OUT / "speed.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    gpu = torch.cuda.get_device_name(0) if "cuda" in devices else "-"
    print(f"\nCPU threads {a.threads} | GPU {gpu} | {a.runs} runs per row, mean ± standard deviation")
    print(f"{'part':12s} {'model':44s} {'device':6s} {'precision':18s} {'scope':10s} {'params M':>8s} "
          f"{'ms':>8s} {'± ms':>6s} {'FPS':>7s} {'mem MB':>7s}")
    for r in rows:
        if "error" in r:
            print(f"{r['part']:12s} {r['model']:44s} {r['device']:6s} {r['precision']:18s} failed: {r['error'][:60]}")
            continue
        pm = f"{r['params_M']:.2f}" if "params_M" in r else "-"
        print(f"{r['part']:12s} {r['model']:44s} {r['device']:6s} {r['precision']:18s} {r['scope']:10s} {pm:>8s} "
              f"{r['latency_ms']:8.2f} {r['std_ms']:6.2f} {r['fps']:7.1f} {r['memory_mb']:7.1f}")
    print("wrote", OUT / "speed.csv")


if __name__ == "__main__":
    main()
