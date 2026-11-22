"""Inference optimisation benchmark (thesis checklist 1.4 + 1.5): latency, memory and accuracy before / after.

    .venv/Scripts/python.exe Pipeline/benchmark_optimization.py            # everything, writes outputs/benchmark/
    .venv/Scripts/python.exe Pipeline/benchmark_optimization.py --quick    # fewer runs and frames (smoke test)

Optimisations measured against the FP32 PyTorch baseline of each model:

    PolarCurveNet   FP16 autocast (GPU) · ONNX Runtime FP32 (CPU) · ONNX Runtime INT8, static QDQ quantisation (CPU)
    BezierLaneNet   FP16 autocast (GPU)        (its deformable convolution has no ONNX export)
    YOLO26n         FP16 (GPU) · ONNX Runtime FP32 (CPU)
    Full pipeline   FP32 vs FP16 on the GPU, end to end on the street video (undistort, both detectors, tracking,
                    warnings, drawing, video writing)

Accuracy impact:
    PolarCurveNet   grid error (pixels) on the official test set (labels exist), every configuration.
    Detectors       no labelled data on this machine, so the optimised output is compared with the FP32 output on
                    street-video frames: lane-count agreement and point distance for lanes, box F1 at IoU 0.5 (same
                    class) for vehicles. This is agreement with FP32, not accuracy against ground truth.

Latency: batch 1, network only (no pre/post-processing) unless stated, median of N runs after warm-up.
Memory: peak GPU memory allocated by PyTorch for the run; for CPU runs the process resident memory added by
loading and running the model.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
for p in (ROOT, PROJECT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

import pipeline as P  # noqa: E402
from FisheyeDistortion.scripts import model_polar  # noqa: E402
from FisheyeDistortion.scripts.curv_loss import grid_px  # noqa: E402

OUT = ROOT / "outputs" / "benchmark"
POLAR_CKPT = PROJECT_ROOT / "FisheyeDistortion" / "models" / "kout" / "fisheye-polar-w1-v3d" / "best.pt"
TEST_DIR = Path(os.environ.get("KLTN_EVAL_DATA", "D:/kltn_tmp/eval_data")) / "D" / "test"
VIDEO = PROJECT_ROOT / "FisheyeDistortion" / "Street Video 1_rot20ccw.mp4"
PARAMS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]
GPU = torch.cuda.is_available()
PROC = psutil.Process()


# ----------------------------------------------------------------------------- timing helpers
def time_fn(fn, runs, warmup=10, cuda=False):
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    return {"median_ms": statistics.median(ts), "p90_ms": float(np.percentile(ts, 90)), "runs": runs}


def gpu_peak(fn):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20, torch.cuda.max_memory_allocated() / 2 ** 20


def rss_mb():
    return PROC.memory_info().rss / 2 ** 20


# ----------------------------------------------------------------------------- PolarCurveNet
def polar_test_set(limit):
    lab = pd.read_csv(TEST_DIR / "labels.csv")
    if limit:
        lab = lab.iloc[:limit]
    xs = []
    for fn in lab["filename"]:
        img = cv2.imread(str(TEST_DIR / "images" / fn))
        xs.append(model_polar.to_polar(img))
    return model_polar.normalise(np.stack(xs)), torch.tensor(lab[PARAMS].to_numpy(np.float64))


def polar_grid_error(coef_fn, x, y, bs=64):
    preds = []
    for i in range(0, len(x), bs):
        preds.append(model_polar.coef_to_params(torch.as_tensor(coef_fn(x[i:i + bs])).double()))
    return float(grid_px(torch.cat(preds), y).mean())


def bench_polar(args, rows):
    m = model_polar.load(POLAR_CKPT, "cpu")
    x, y = polar_test_set(args.polar_images)
    one = x[:1]
    n_cal = min(200, len(x) // 4)

    def coef_torch(dev, half):
        def run(b):
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half):
                return model_polar.predict_coef(m, b.to(dev)).float().cpu().numpy()
        return run

    # PyTorch FP32 CPU (baseline for the CPU rows)
    torch.set_num_threads(os.cpu_count())
    r0 = rss_mb()
    t = time_fn(lambda: coef_torch("cpu", False)(one), args.runs)
    rows.append({"model": "PolarCurveNet", "config": "PyTorch FP32", "device": "CPU", **t,
                 "memory_mb": rss_mb() - r0, "memory_kind": "RAM added",
                 "metric": "grid error px (test)", "value": polar_grid_error(coef_torch("cpu", False), x, y),
                 "size_mb": POLAR_CKPT.stat().st_size / 2 ** 20})

    # ONNX Runtime FP32 + INT8 (CPU)
    try:
        import onnxruntime as ort
        from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
        OUT.mkdir(parents=True, exist_ok=True)
        f32 = OUT / "polarcurvenet_fp32.onnx"
        torch.onnx.export(m, one, str(f32), input_names=["polar"], output_names=["coef"],
                          dynamic_axes={"polar": {0: "batch"}, "coef": {0: "batch"}}, opset_version=17, dynamo=False)

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter([{"polar": x[i:i + 1].numpy()} for i in range(n_cal)])

            def get_next(self):
                return next(self.it, None)

        i8 = OUT / "polarcurvenet_int8.onnx"
        quantize_static(str(f32), str(i8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
        for name, path in (("ONNX Runtime FP32", f32), ("ONNX Runtime INT8 (static QDQ)", i8)):
            r0 = rss_mb()
            so = ort.SessionOptions()
            so.intra_op_num_threads = os.cpu_count()
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            run = lambda b, s=sess: s.run(None, {"polar": b.numpy()})[0]          # noqa: E731
            t = time_fn(lambda: run(one), args.runs)
            ev_x, ev_y = (x[n_cal:], y[n_cal:]) if "INT8" in name else (x, y)
            rows.append({"model": "PolarCurveNet", "config": name, "device": "CPU", **t,
                         "memory_mb": rss_mb() - r0, "memory_kind": "RAM added",
                         "metric": "grid error px (test)" + (f", {len(ev_x)} images not used for calibration" if "INT8" in name else ""),
                         "value": polar_grid_error(run, ev_x, ev_y), "size_mb": path.stat().st_size / 2 ** 20})
            if "INT8" in name:   # same images for the FP32 reference
                rows[-1]["value_fp32_same_images"] = polar_grid_error(coef_torch("cpu", False), ev_x, ev_y)
    except Exception as e:                              # noqa: BLE001
        rows.append({"model": "PolarCurveNet", "config": "ONNX Runtime", "device": "CPU", "error": repr(e)})

    if GPU:
        m.cuda()
        for name, half in (("PyTorch FP32", False), ("PyTorch FP16 (autocast)", True)):
            fn = coef_torch("cuda", half)
            t = time_fn(lambda f=fn: f(one), args.runs, cuda=True)
            mem, _ = gpu_peak(lambda f=fn: f(x[:64]))
            rows.append({"model": "PolarCurveNet", "config": name, "device": "GPU", **t,
                         "memory_mb": mem, "memory_kind": "VRAM peak, batch 64",
                         "metric": "grid error px (test)", "value": polar_grid_error(fn, x, y)})
        m.cpu()


# ----------------------------------------------------------------------------- detectors
def street_frames(n):
    """n undistorted, top-cropped 640-wide frames spread over the street video (the pipeline's detector input)."""
    cap = cv2.VideoCapture(str(VIDEO))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    side = int(min(cap.get(3), cap.get(4)))
    # lens from the sample frames with PolarCurveNet (same as the pipeline)
    from FisheyeDistortion.scripts.lens_estimator import LensEstimator
    est = LensEstimator("polar_run5", device="cuda" if GPU else "cpu")
    raw = []
    for i in np.linspace(0, total - 1, n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            h, w = fr.shape[:2]
            y0, x0 = (h - side) // 2, (w - side) // 2
            raw.append(cv2.resize(fr[y0:y0 + side, x0:x0 + side], (640, 640), interpolation=cv2.INTER_AREA))
    p = est.predict_median(raw[:40], scale_to=640)
    und = P.FisheyeUndistorter([p[c] for c in PARAMS], size=640, f_new=(p["fx"] + p["fy"]) / 2)
    return [np.ascontiguousarray(und(f)[256:]) for f in raw]


def lane_agreement(ref, other, tol_px=20.0):
    """Share of frames with the same lane count, and mean distance (px) between matched lanes' points."""
    same, dists = 0, []
    for a, b in zip(ref, other):
        same += len(a) == len(b)
        for la in a:
            pa = np.array(la["points"])
            best = min((np.abs(np.array(lb["points"])[:len(pa)] - pa[:len(lb["points"])]).mean() for lb in b), default=None)
            if best is not None:
                dists.append(best)
    return 100.0 * same / max(1, len(ref)), float(np.mean(dists)) if dists else None


def box_f1(ref, other, iou_t=0.5):
    tp = fp = fn = 0
    for a, b in zip(ref, other):
        used = set()
        for oa in a:
            best, bj = 0.0, None
            for j, ob in enumerate(b):
                if j in used or ob["class_id"] != oa["class_id"]:
                    continue
                x1, y1 = max(oa["bbox"][0], ob["bbox"][0]), max(oa["bbox"][1], ob["bbox"][1])
                x2, y2 = min(oa["bbox"][2], ob["bbox"][2]), min(oa["bbox"][3], ob["bbox"][3])
                inter = max(0, x2 - x1) * max(0, y2 - y1)
                ua = (oa["bbox"][2] - oa["bbox"][0]) * (oa["bbox"][3] - oa["bbox"][1])
                ub = (ob["bbox"][2] - ob["bbox"][0]) * (ob["bbox"][3] - ob["bbox"][1])
                iou = inter / max(1e-9, ua + ub - inter)
                if iou > best:
                    best, bj = iou, j
            if best >= iou_t:
                tp += 1
                used.add(bj)
            else:
                fn += 1
        fp += len(b) - len(used)
    return 100.0 * 2 * tp / max(1, 2 * tp + fp + fn)


def bench_detectors(args, rows):
    frames = street_frames(args.frames)
    pred = P.PipelinePredictor(device="cuda" if GPU else "cpu", lane_num_points=100, obj_conf_thresh=0.25)
    one = frames[:1]

    def run_all(fn):
        return [fn([f])[0] for f in frames]

    ref_lanes = ref_objs = None
    if GPU:
        for prec in ("fp32", "fp16"):
            pred.set_precision(prec)
            name = "PyTorch FP32" if prec == "fp32" else "PyTorch FP16 (autocast)"
            tl = time_fn(lambda: pred._run_lanes(one), args.runs, cuda=True)
            ml, _ = gpu_peak(lambda: pred._run_lanes(frames[:4]))
            lanes = run_all(pred._run_lanes)
            if prec == "fp32":
                ref_lanes = lanes
                agree = (100.0, 0.0)
            else:
                agree = lane_agreement(ref_lanes, lanes)
            rows.append({"model": "BezierLaneNet (ResNet-18)", "config": name, "device": "GPU", **tl,
                         "memory_mb": ml, "memory_kind": "VRAM peak, batch 4",
                         "metric": "same lane count as FP32 (% frames)", "value": agree[0],
                         "extra": f"mean point distance to FP32 lanes {agree[1]:.2f} px" if agree[1] is not None else ""})
            to = time_fn(lambda: pred._run_objects(one), args.runs, cuda=True)
            mo, _ = gpu_peak(lambda: pred._run_objects(frames[:4]))
            objs = run_all(pred._run_objects)
            if prec == "fp32":
                ref_objs = objs
            rows.append({"model": "YOLO26n", "config": name if prec == "fp32" else "PyTorch FP16", "device": "GPU",
                         **to, "memory_mb": mo, "memory_kind": "VRAM peak, batch 4, includes pre/post-processing",
                         "metric": "box F1 vs FP32 output (IoU 0.5)", "value": 100.0 if prec == "fp32" else box_f1(ref_objs, objs)})
        pred.set_precision("fp32")

    # CPU rows: PyTorch FP32 for both, ONNX Runtime for YOLO26n
    cpu_pred = P.PipelinePredictor(lane_model=pred.lane_model, object_model=pred.object_model, device="cpu",
                                   lane_num_points=100, obj_conf_thresh=0.25)
    torch.set_num_threads(os.cpu_count())
    runs_cpu = max(10, args.runs // 5)
    tl = time_fn(lambda: cpu_pred._run_lanes(one), runs_cpu, warmup=3)
    rows.append({"model": "BezierLaneNet (ResNet-18)", "config": "PyTorch FP32", "device": "CPU", **tl,
                 "metric": "-", "value": None})
    to = time_fn(lambda: cpu_pred._run_objects(one), runs_cpu, warmup=3)
    cpu_objs = [cpu_pred._run_objects([f])[0] for f in frames]
    rows.append({"model": "YOLO26n", "config": "PyTorch FP32", "device": "CPU", **to,
                 "metric": "box F1 vs GPU FP32 output (IoU 0.5)", "value": box_f1(ref_objs, cpu_objs) if ref_objs else None})
    try:
        from ultralytics import YOLO
        onnx_path = Path(YOLO(str(P.DEFAULT_OBJECT_CKPT)).export(format="onnx", imgsz=640, dynamic=False, simplify=True))
        r0 = rss_mb()
        onnx_model = YOLO(str(onnx_path), task="detect")
        onnx_pred = P.PipelinePredictor(lane_model=pred.lane_model, object_model=onnx_model, device="cpu",
                                        lane_num_points=100, obj_conf_thresh=0.25)
        to = time_fn(lambda: onnx_pred._run_objects(one), runs_cpu, warmup=3)
        onnx_objs = [onnx_pred._run_objects([f])[0] for f in frames]
        rows.append({"model": "YOLO26n", "config": "ONNX Runtime FP32", "device": "CPU", **to,
                     "memory_mb": rss_mb() - r0, "memory_kind": "RAM added",
                     "metric": "box F1 vs GPU FP32 output (IoU 0.5)", "value": box_f1(ref_objs, onnx_objs) if ref_objs else None,
                     "size_mb": onnx_path.stat().st_size / 2 ** 20})
    except Exception as e:                              # noqa: BLE001
        rows.append({"model": "YOLO26n", "config": "ONNX Runtime FP32", "device": "CPU", "error": repr(e)})


# ----------------------------------------------------------------------------- full pipeline
def bench_pipeline(args, rows):
    if not GPU:
        return
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(60 * fps))
    clip = OUT / "_bench_clip.mp4"
    w, h = int(cap.get(3)), int(cap.get(4))
    wr = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(args.pipeline_frames):
        ok, f = cap.read()
        if not ok:
            break
        wr.write(f)
    wr.release()
    cap.release()
    thr = {"pedestrian": 0.3544, "bicycle": 0.1221, "motorcycle": 0.2893, "vehicle": 0.25}
    for prec in ("fp32", "fp16"):
        pred = P.PipelinePredictor(lane_num_points=100, obj_conf_thresh=thr)
        pred.set_precision(prec)
        pipe = P.Pipeline(predictor=pred, show_object_filter=P.ShowObjectFilter(confirm_frames=3, iou_match_thresh=0.3),
                          batch_size=4, output_fps=30, show_window=False, enable_undistort=True, crop_top_ratio=0.4,
                          enable_warnings=True, turn_signal=None)
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        pipe.run(str(clip), str(OUT / f"_bench_out_{prec}.mp4"))
        dt = time.perf_counter() - t
        rows.append({"model": "Full pipeline", "config": "PyTorch " + prec.upper(), "device": "GPU",
                     "median_ms": 1e3 * dt / args.pipeline_frames, "fps": args.pipeline_frames / dt,
                     "runs": args.pipeline_frames, "memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
                     "memory_kind": "VRAM peak (all models)", "metric": "-", "value": None,
                     "note": f"{args.pipeline_frames} frames incl. lens estimation, video read/write and drawing"})
    for p_ in OUT.glob("_bench_*.mp4"):
        p_.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- report
def write_report(rows, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "optimization.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1), encoding="utf-8")
    base = {}
    for r in rows:
        if r.get("config") in ("PyTorch FP32",) and "median_ms" in r:
            base[(r["model"], r["device"])] = r
    lines = [f"# Inference optimisation benchmark", "", f"Machine: {meta['cpu']} · {meta['gpu'] or 'no GPU'} · "
             f"PyTorch {meta['torch']} · {meta['date']}", "",
             "| Model | Configuration | Device | Latency median (ms) | vs FP32 | Memory (MB) | Accuracy / agreement | Value |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['model']} | {r['config']} | {r['device']} | error: {r['error'][:80]} | | | | |")
            continue
        b = base.get((r["model"], r["device"]))
        speed = "" if not b or b is r else f"{100 * (r['median_ms'] - b['median_ms']) / b['median_ms']:+.0f} %"
        ok_mem = r.get("memory_mb") is not None and r["memory_mb"] >= 0     # RSS deltas can go negative (GC)
        mem = f"{r['memory_mb']:.1f} ({r['memory_kind']})" if ok_mem else "–"
        val = "–" if r.get("value") is None else f"{r['value']:.2f}"
        if r.get("value_fp32_same_images") is not None:
            val += f" (FP32 on the same images: {r['value_fp32_same_images']:.2f})"
        if r.get("extra"):
            val += f"; {r['extra']}"
        lat = f"{r['median_ms']:.2f}" + (f" ({r['fps']:.1f} fps)" if r.get("fps") else "")
        lines.append(f"| {r['model']} | {r['config']} | {r['device']} | {lat} | {speed} | {mem} | {r.get('metric', '-')} | {val} |")
    lines += ["", "Latency: batch 1, network only unless noted; YOLO26n rows include ultralytics pre/post-processing. "
              "Detector accuracy rows compare with the FP32 output on street-video frames (no labels on this machine)."]
    (OUT / "optimization.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--frames", type=int, default=200, help="street-video frames for detector agreement")
    ap.add_argument("--polar-images", type=int, default=0, help="test images for PolarCurveNet (0 = all)")
    ap.add_argument("--pipeline-frames", type=int, default=600)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip", default="", help="comma list: polar,detectors,pipeline")
    a = ap.parse_args()
    if a.quick:
        a.runs, a.frames, a.polar_images, a.pipeline_frames = 30, 30, 300, 120
    import datetime
    meta = {"cpu": platform.processor() or platform.machine(), "cpu_threads": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0) if GPU else None, "torch": torch.__version__,
            "date": datetime.date.today().isoformat(), "runs": a.runs}
    try:
        import onnxruntime
        meta["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        pass
    rows = []
    skip = set(a.skip.split(","))
    if "polar" not in skip:
        bench_polar(a, rows)
    if "detectors" not in skip:
        bench_detectors(a, rows)
    if "pipeline" not in skip:
        bench_pipeline(a, rows)
    write_report(rows, meta)


if __name__ == "__main__":
    main()
