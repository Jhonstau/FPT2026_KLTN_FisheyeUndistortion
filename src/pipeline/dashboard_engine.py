"""Live processing engine behind the dashboard (src/pipeline/dashboard.py).

One background thread reads a video file, a camera or a stream and runs the two flat-image detectors
(BezierLaneNet ResNet-18 lanes + YOLO26n vehicles) on up to two versions of every frame:

    fisheye      the centre square of the frame, straight from the lens
    undistorted  the frame after undistortion with the lens estimated by Our Model (or a baseline / ablation;
                 control "lens_model"), framed one of two ways (control "detector_view"):
                   virtual  (default) camera re-aimed along the driving direction, found once per source from
                            optical flow; lanes get an 800 x 288 view, vehicles a 640 x 360 view, both from the
                            whole original frame (src/undistortion/virtual_view.py). Crop top is not used.
                   square   the centre square undistorted with the camera's own aim, then the crop top cut

Both versions go through the detectors in one batch, then each has its own OC-SORT tracker, ego-lane filler,
risk assessor and statistics, so the two can be compared on the same frames. Controls are read before every
frame, so a toggle takes effect on the next frame without restarting the video. Every control change starts a
new "segment"; statistics are kept per segment, for the last 10 seconds and for the whole session.

There is no ground truth on these videos: the statistics are detection counts, confidences and tracking
behaviour, not accuracy.
"""
import csv
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # src/pipeline
PROJECT_ROOT = ROOT.parent.parent
for p in (ROOT.parent, ROOT):                    # ROOT first: "pipeline" is the module, not the folder
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
CACHE_DIR = PROJECT_ROOT / ".cache"
# keep Ultralytics settings / torch hub downloads inside the project (D:) instead of the user profile
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))

import cv2
import numpy as np
import torch

from pipeline import (DEFAULT_LANE_CKPT, DEFAULT_OBJECT_CKPT, DEFAULT_SAMPLE_VIDEO, VIRTUAL_HORIZON_MARGIN,
                      FisheyeUndistorter, Pipeline, PipelinePredictor, ShowObjectFilter, _yolo_precision,
                      find_sample_video, missing_sample_message)
from undistortion.lens_estimator import (ALL_MODELS as LENS_MODELS, DEFAULT_MODEL as DEFAULT_LENS_MODEL,
                                         LABELS as _LENS_NAMES, LensEstimator, checkpoint_path as lens_checkpoint)
from undistortion.virtual_view import VirtualViews, heading_from_pairs
from warning.risk_assessment import Detection, RiskAssessor, RiskConfig, lanes_from_pipeline

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "dashboard"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
RECORD_DIR = OUTPUT_DIR / "recordings"
# sample video: DASHBOARD_SAMPLE_VIDEO (set by docker-compose), else media/sample.mp4; when that file is missing, any
# video named sample_video (media/sample_video.mov, .mkv, ...) is used instead (pipeline.find_sample_video)
SAMPLE_VIDEO = Path(os.environ.get("DASHBOARD_SAMPLE_VIDEO") or DEFAULT_SAMPLE_VIDEO)


def sample_video() -> Path:
    """The sample video as it is now (looked up on every call, so a file dropped into media/ is found at once)."""
    return find_sample_video(SAMPLE_VIDEO)

# per-class confidence thresholds tuned for the street video (same values as src/pipeline/app.py)
CLASS_THRESH = {"pedestrian": 0.3544, "bicycle": 0.1221, "motorcycle": 0.2893, "vehicle": 0.25}
# lens models in menu order: our model, the two baselines, then the three ablations of our model
LENS_LABELS = {k: _LENS_NAMES[k] for k in LENS_MODELS}
# vehicle detector: YOLO26n (best.pt = epoch 9, highest Dev recall; 611 test images, mAP50 0.458)
DETECTOR_LABELS = {"yolo26n": "YOLO26n"}
DETECTOR_CKPTS = {"yolo26n": DEFAULT_OBJECT_CKPT}
BRANCHES = ("fisheye", "undistorted")
BRANCH_LABELS = {"fisheye": "Fisheye input", "undistorted": "Undistorted input"}
VIEW_BRANCHES = {"compare": BRANCHES, "fisheye": ("fisheye",), "undistorted": ("undistorted",)}
VIEW_LABELS = {"compare": "Side by side", "fisheye": "Fisheye only", "undistorted": "Undistorted only"}
PACING_LABELS = {"realtime": "Real time (skips frames)", "every": "Every frame", "max": "As fast as possible"}
PRECISION_LABELS = {"fp32": "FP32 (full precision)", "fp16": "FP16 (half precision, GPU only)"}
DETECTOR_VIEW_LABELS = {"virtual": "Re-aimed along the road", "square": "Square, camera's own aim"}
LANE_VIEW_SIZE, OBJ_VIEW_SIZE = (800, 288), (640, 360)     # detector_view="virtual" (width, height)
OBJ_VIEW_HORIZON = 0.45
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
WORK_SIDE = 640          # the centre square is resized to this before undistortion and detection
# video slots always get WORK_SIDE squares: a browser keeps the size of the first image of a stream, so a
# placeholder of another shape makes later frames show cropped
VIEW_SIZE = (WORK_SIDE, WORK_SIDE)
WINDOW_S = 10.0          # rolling statistics window
CHART_S = 60.0           # chart history
MAX_RECORDS = 200_000
RECORD_GAP_S = 2.0       # a longer jump in time while recording (seek, loop, pause) starts the recording clock again
DELAY_WINDOW_S = 1.0     # the delay gauges are the mean over the frames processed in the last second
# delay from the camera to the warning, in the order a frame goes through it (Prometheus label -> name). The
# camera-to-laptop part cannot be timed per frame (no shared clock with the camera): it is the latest screen-flash
# measurement (src/pipeline/measure_camera_delay.py); every other part is timed on every frame.
DELAY_STAGES = {"camera_to_laptop": "Camera to laptop (measured)", "frame_wait": "Reading the frame",
                "undistortion": "Undistortion", "lane_detector": "Lane detector",
                "vehicle_detector": "Vehicle detector", "warnings": "Tracking and warnings",
                "output": "Drawing and output"}
CAMERA_DELAYS = OUTPUT_DIR / "camera_delays.json"   # measured camera-to-laptop delay per camera, reused on open
ARRIVAL_GRID = 12        # live frames: a 12 x 12 grey thumbnail of every frame as it arrives, for the flash test
ARRIVAL_KEEP_S = 90.0

# controls that change what the detectors see or report: changing one starts a new segment
SEGMENT_KEYS = {"view": "Detector input", "crop_top": "Crop top", "lane_thresh": "Lane threshold",
                "conf_scale": "Vehicle thresholds", "warnings": "Warnings", "turn_signal": "Turn signal",
                "lens_model": "Lens model", "detector": "Vehicle detector", "vehicle_w": "Vehicle width", "precision": "Precision",
                "detector_view": "Undistorted framing"}


def _fmt_control(key, value):
    if key == "view":
        return VIEW_LABELS[value]
    if key == "detector_view":
        return DETECTOR_VIEW_LABELS[value]
    if key == "crop_top":
        return f"{value:.0%}"
    if key == "conf_scale":
        return f"×{value:.2f}"
    if key == "warnings":
        return "on" if value else "off"
    if key == "lens_model":
        return LENS_LABELS[value]
    if key == "detector":
        return DETECTOR_LABELS[value]
    if key == "vehicle_w":
        return f"{value:.1f} m"
    if key == "precision":
        return value.upper()
    return str(value)


def public(spec) -> str:
    """A source as shown on the page and in logs: a stream URL loses its login (rtsp://user:password@host -> rtsp://host)."""
    return re.sub(r"(?<=://)[^/@]*@", "", str(spec))


def delay_key(kind: str, spec) -> str:
    """Which camera a measured delay belongs to: the stream address without its login, or the camera number."""
    return f"camera {spec}" if kind == "camera" else public(spec)


def load_camera_delays() -> dict:
    try:
        return json.loads(CAMERA_DELAYS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def placeholder(text: str, sub: str = "", size=(640, 384)) -> bytes:
    """Plain grey card shown in a video slot that has nothing to show."""
    w, h = size
    img = np.full((h, w, 3), (52, 50, 48), np.uint8)
    cv2.rectangle(img, (6, 6), (w - 7, h - 7), (95, 92, 88), 1)
    for line, (scale, y, col) in ((text, (0.7, h // 2 - 6, (225, 222, 215))),
                                  (sub, (0.48, h // 2 + 24, (160, 156, 150)))):
        if line:
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.putText(img, line, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def to_browser_mp4(src: Path) -> Path:
    """cv2 writes mp4v, which browsers will not play; re-encode to H.264 with the ffmpeg binary bundled in
    imageio-ffmpeg. Falls back to the mp4v file if ffmpeg is missing or fails."""
    try:
        import imageio_ffmpeg
    except ImportError:
        return src
    dst = src.with_name(src.stem.replace("_raw", "") + ".mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", "-bf", "0",
           "-movflags", "+faststart", str(dst)]
    if subprocess.run(cmd).returncode != 0:
        return src
    src.unlink(missing_ok=True)
    return dst


# ----------------------------------------------------------------------------- sources
class Source:
    """A video file (seekable, paced against its own frame rate) or a live camera / stream (a reader thread
    keeps only the newest frame, so processing always works on the present)."""

    def __init__(self, kind: str, spec: str):
        self.kind, self.spec = kind, str(spec)
        self.live = kind != "file"
        if kind == "camera":
            self.cap = cv2.VideoCapture(int(spec), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(spec))
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(int(spec))
        elif self.live:
            # stream URL: decode on 1 thread (frame-threaded decoding holds back about one frame per thread);
            # short open / read timeouts so a dropped stream does not hang.
            params = [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                      cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000] if hasattr(cv2, "CAP_PROP_N_THREADS") else []
            self.cap = cv2.VideoCapture(self.spec, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(self.spec)
        else:
            self.cap = cv2.VideoCapture(self.spec)
        if not self.cap.isOpened():
            raise IOError(f"Could not open {kind}: {public(spec)}")
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.fps = fps if 1.0 < fps < 241.0 else 30.0
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.live else 0
        self.name = Path(self.spec).name if kind == "file" else (f"Camera {spec}" if kind == "camera" else public(self.spec))
        self.pos = 0                       # file: index of the next frame read() returns
        self.ended = False
        self.last_read_ms = 0.0            # last read(): file decode time, or how long a live frame waited
        self._clock = (time.perf_counter(), 0)
        if self.live:
            self._latest, self._latest_t, self._count, self._taken = None, 0.0, 0, 0
            # (arrival perf_counter, ARRIVAL_GRID^2 grey levels) of every frame the stream delivered
            self.arrivals = deque(maxlen=int(ARRIVAL_KEEP_S * min(self.fps, 60.0)) + 1)
            self._cond = threading.Condition()
            self._stop = threading.Event()
            self._t_open = time.perf_counter()
            self._reader = threading.Thread(target=self._read_loop, daemon=True)
            self._reader.start()

    # live ---------------------------------------------------------------
    def _read_loop(self):
        fails = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            t_arr = time.perf_counter()
            if not ok:
                fails += 1
                if fails > 50:
                    self.ended = True
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.02)
                continue
            fails = 0
            step = max(1, min(frame.shape[:2]) // (ARRIVAL_GRID * 8))   # subsample first: ~0.1 ms even at 2320 px
            g = cv2.resize(cv2.cvtColor(frame[::step, ::step], cv2.COLOR_BGR2GRAY), (ARRIVAL_GRID, ARRIVAL_GRID),
                           interpolation=cv2.INTER_AREA)
            self.arrivals.append((t_arr, g.ravel()))
            with self._cond:
                self._latest, self._latest_t, self._count = frame, t_arr, self._count + 1
                self._cond.notify_all()

    def _next_live(self, timeout=1.0):
        with self._cond:
            if self._count == self._taken and not self.ended:
                self._cond.wait(timeout)
            if self._count == self._taken:
                return None
            dropped = self._count - self._taken - 1
            self._taken = self._count
            now = time.perf_counter()
            self.last_read_ms = (now - self._latest_t) * 1e3
            return self._latest, self._count - 1, now - self._t_open, dropped

    # file ---------------------------------------------------------------
    def reset_clock(self):
        self._clock = (time.perf_counter(), self.pos)

    def seek(self, t_s: float):
        if self.live:
            return
        self.pos = int(np.clip(t_s * self.fps, 0, max(0, self.n_frames - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos)
        self.ended = False
        self.reset_clock()

    def read(self, pacing: str, speed: float):
        """-> (frame, index, video time in seconds, frames skipped) or None at the end / no frame yet."""
        if self.live:
            return self._next_live()
        dropped = 0
        if pacing != "max":
            t0, f0 = self._clock
            rate = self.fps * speed
            due = f0 + (time.perf_counter() - t0) * rate
            if self.pos > due:                      # ahead of the clock: wait (never play faster than set)
                time.sleep(min((self.pos - due) / rate, 0.25))
            elif pacing == "realtime" and due - self.pos >= 1:
                dropped = int(due - self.pos)
                if dropped > 90:                    # far behind: a seek is cheaper than decoding every frame
                    self.pos += dropped
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.pos)
                else:
                    for _ in range(dropped):
                        self.cap.grab()
                    self.pos += dropped
            elif pacing == "every" and due - self.pos > 2 * rate:
                self.reset_clock()                  # slower than real time: don't build an ever-growing debt
        t0 = time.perf_counter()
        ok, frame = self.cap.read()
        self.last_read_ms = (time.perf_counter() - t0) * 1e3
        if not ok:
            self.ended = True
            return None
        idx = self.pos
        self.pos += 1
        return frame, idx, idx / self.fps, dropped

    def calibration_frames(self, n: int) -> list:
        """n frames spread over the file, or the next n live frames (about 0.1 s apart)."""
        frames = []
        if self.live:
            t_end = time.perf_counter() + max(3.0, n * 0.15)
            while len(frames) < n and time.perf_counter() < t_end and not self.ended:
                got = self._next_live(timeout=1.0)
                if got is not None:
                    frames.append(got[0])
                    time.sleep(0.1)
            return frames
        pos0 = self.pos
        for i in np.linspace(0, max(self.n_frames - 1, 0), min(n, max(self.n_frames, 1))).astype(int):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = self.cap.read()
            if ok:
                frames.append(frame)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, pos0)
        self.pos = pos0
        self.reset_clock()
        return frames

    def motion_pairs(self, n: int = 30, gap: int = 3) -> list:
        """(frame, frame `gap` frames later) pairs for finding the driving direction: spread over the file, or
        the next live frames. 30 pairs moved the street video's direction by under 1.5 degrees against 60."""
        pairs = []
        if self.live:
            t_end = time.perf_counter() + max(3.0, n * 0.25)
            while len(pairs) < n and time.perf_counter() < t_end and not self.ended:
                a = self._next_live(timeout=1.0)
                time.sleep(gap / self.fps)
                b = self._next_live(timeout=1.0)
                if a is not None and b is not None:
                    pairs.append((a[0], b[0]))
            return pairs
        if self.n_frames <= gap + 1:
            return pairs
        pos0 = self.pos
        for i in np.linspace(self.n_frames * 0.05, self.n_frames * 0.95 - gap, n).astype(int):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))   # one seek per pair: seeking decodes from a keyframe
            ok_a, a = self.cap.read()
            for _ in range(gap - 1):
                self.cap.grab()
            ok_b, b = self.cap.read()
            pairs.append((a if ok_a else None, b if ok_b else None))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, pos0)
        self.pos = pos0
        self.reset_clock()
        return pairs

    def info(self) -> dict:
        return {"kind": self.kind, "name": self.name, "live": self.live, "w": self.w, "h": self.h,
                "fps": self.fps, "frames": self.n_frames,
                "duration": self.n_frames / self.fps if self.n_frames else 0.0}

    def close(self):
        if self.live:
            self._stop.set()
            self._reader.join(timeout=2)
        self.cap.release()


class ImageSource:
    """A single still image. It behaves like a one-frame video: the lens is
    estimated on the image itself, the detectors run once, and the result stays on screen."""

    def __init__(self, path: str):
        self.kind, self.spec, self.live = "image", str(path), False
        data = np.fromfile(self.spec, np.uint8)            # imread cannot open non-ASCII paths on Windows
        self.frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if self.frame is None:
            raise IOError(f"Could not read image: {path}")
        self.h, self.w = self.frame.shape[:2]
        self.fps, self.n_frames, self.pos, self.ended = 1.0, 1, 0, False
        self.last_read_ms = 0.0
        self.name = Path(self.spec).name

    def reset_clock(self):
        pass

    def seek(self, t_s: float):
        self.pos, self.ended = 0, False

    def read(self, pacing: str, speed: float):
        if self.pos > 0:
            self.ended = True
            return None
        self.pos = 1
        return self.frame.copy(), 0, 0.0, 0

    def calibration_frames(self, n: int) -> list:
        return [self.frame.copy()]

    def motion_pairs(self, n: int = 60, gap: int = 3) -> list:
        return []                                  # a still image has no motion: the view uses the lens axis

    def info(self) -> dict:
        return {"kind": "image", "name": self.name, "live": False, "w": self.w, "h": self.h, "fps": 1.0,
                "frames": 1, "duration": 0.0}

    def close(self):
        pass


def open_any(kind: str, spec: str):
    if kind == "image" or (kind == "file" and Path(spec).suffix.lower() in IMAGE_EXT):
        return ImageSource(spec)
    return Source(kind, spec)


def centre_square(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    sq = frame[y0:y0 + side, x0:x0 + side]
    return cv2.resize(sq, (WORK_SIDE, WORK_SIDE), interpolation=cv2.INTER_AREA) if side != WORK_SIDE else sq


# ----------------------------------------------------------------------------- statistics
STAT_FIELDS = ("lanes", "ego", "lane_conf", "dets", "det_conf", "tracks", "new_ids", "warn", "prep_ms")


class Accumulator:
    """Running sums for one branch over a span of frames (a segment or the whole session)."""

    def __init__(self):
        self.n = 0
        self.sums = dict.fromkeys(STAT_FIELDS, 0.0)
        self.counts = dict.fromkeys(STAT_FIELDS, 0)
        self.t_first = self.t_last = None

    def add(self, rec: dict, t: float, fps: float):
        self.n += 1
        if self.t_first is None:
            self.t_first = t
        self.t_last = t + 1.0 / fps
        for k in STAT_FIELDS:
            v = rec.get(k)
            if v is not None and v == v:          # skip None / NaN
                self.sums[k] += float(v)
                self.counts[k] += 1

    def summary(self) -> dict | None:
        if not self.n:
            return None
        mean = {k: (self.sums[k] / self.counts[k] if self.counts[k] else None) for k in STAT_FIELDS}
        span_min = max((self.t_last - self.t_first), 1e-6) / 60.0
        mean["new_ids_per_min"] = self.sums["new_ids"] / span_min if span_min > 1 / 600 else None
        mean["frames"] = self.n
        mean["ego"] = None if mean["ego"] is None else 100.0 * mean["ego"]
        mean["warn"] = None if mean["warn"] is None else 100.0 * mean["warn"]
        return mean


def summarize_rows(rows: list, key: str, fps: float) -> dict | None:
    acc = Accumulator()
    for r in rows:
        b = r["b"].get(key)
        if b is not None:
            acc.add(b, r["video_t"], fps)
    return acc.summary()


# ----------------------------------------------------------------------------- one detector branch
def _paste_into_full(vis, full):
    """Put the drawn crop back at the bottom of the whole frame, so the view shows the whole frame."""
    scale = vis.shape[1] / full.shape[1]              # the drawing may come back at any scale
    fh, fw = round(full.shape[0] * scale), vis.shape[1]
    canvas = cv2.resize(full, (fw, fh), interpolation=cv2.INTER_AREA)
    vh = min(vis.shape[0], fh)
    canvas[fh - vh:] = vis[-vh:]
    return canvas


def _no_status(*_args, **_kwargs):
    return None


class Branch:
    """Tracking, ego-lane fill, warnings and drawing for one version of the frame (fisheye or undistorted)."""

    def __init__(self, key: str, predictor: PipelinePredictor):
        self.key = key
        self.pipe = Pipeline(
            predictor=predictor, enable_undistort=False, fisheye_model=None,
            show_object_filter=ShowObjectFilter(confirm_frames=3, iou_match_thresh=0.3, max_missed=10,
                                                max_area_ratio=0.9, max_height_ratio=0.9,
                                                min_bottom_ratio=0.5, top_edge_ratio=0.05),
            lane_fill_hold_frames=10, draw_scale=0.6, line_thickness=2, lane_line_width=3,
            show_window=False, enable_warnings=False)
        self.active = False
        self.reset()

    def reset(self):
        self.pipe.reset()
        self.assessor = None
        self.shape = None
        self.seen_ids = set()
        self.last_risk = None

    def step(self, frame, lanes, objs, idx, t, fps, c, prep_ms, full=None):
        """frame: the cropped detector input. full: the whole square it was cut from; when given, the
        drawing is pasted back into it so the view shows the whole frame and not only the crop."""
        t_start = time.perf_counter()
        h, w = frame.shape[:2]
        if self.shape != (h, w):                   # crop changed: trackers and warnings start again
            self.reset()
            self.shape = (h, w)
        if not c["warnings"]:
            self.assessor = None
        elif self.assessor is None:
            self.assessor = RiskAssessor(RiskConfig(frame_w=w, frame_h=h, fps=fps, vehicle_width_m=c["vehicle_w"]))

        objects = self.pipe.show_object_filter.update(objs, (h, w))
        fill = self.pipe.ego_lane_filler.update(lanes, (h, w))
        risk = None
        if self.assessor is not None:
            dets = [Detection(tuple(o["bbox"]), o["class_name"], o["confidence"], o["id"]) for o in objects]
            risk = self.assessor.process(lanes_from_pipeline({"lanes": lanes}), dets, frame_idx=idx, t=t,
                                         turn_signal=None if c["turn_signal"] == "OFF" else c["turn_signal"])
        self.last_risk = risk
        ids = {o["id"] for o in objects}
        new_ids = len(ids - self.seen_ids)
        self.seen_ids |= ids
        warn_ms = (time.perf_counter() - t_start) * 1e3   # tracking, ego lane and warnings; drawing is not in it

        self.pipe._draw_status = _no_status              # drawn below, on the whole frame
        vis = self.pipe._draw_frame(frame, lanes, objects, fill_poly=fill, fps=fps, risk=risk)
        if full is not None and full.shape[0] > h:
            vis = _paste_into_full(vis, full)
        if c["hud"]:
            Pipeline._draw_status(self.pipe, vis, fps, risk)

        in_path_ttc = [o.ttc_s for o in risk.objects if o.in_path and o.ttc_s is not None] if risk else []
        rec = {
            "lanes": len(lanes),
            "lane_conf": float(np.mean([l["confidence"] for l in lanes])) if lanes else None,
            "ego": 1.0 if fill is not None else 0.0,
            "dets": len(objs),
            "det_conf": float(np.mean([o["confidence"] for o in objs])) if objs else None,
            "tracks": len(objects),
            "new_ids": new_ids,
            "level": risk.level if risk else "OFF",
            "warn": (1.0 if risk.level != "SAFE" else 0.0) if risk else None,
            "score": float(risk.score) if risk else None,
            "ttc_s": float(min(in_path_ttc)) if in_path_ttc else None,
            "fcw": risk.fcw.get("state", "-") if risk else "-",
            "ldw": risk.ldw.get("state", "-") if risk else "-",
            "message": " | ".join(risk.messages) if risk else "",
            "prep_ms": prep_ms,
            "warn_ms": warn_ms,
            "by_class": {n: sum(1 for o in objs if o["class_name"] == n) for n in CLASS_THRESH},
        }
        return vis, rec


# ----------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.RLock()
        self.controls = {"playing": False, "view": "compare", "pacing": "realtime", "speed": 1.0,
                         "crop_top": 0.4, "lane_thresh": 0.8, "conf_scale": 1.0, "warnings": True,
                         "turn_signal": "OFF", "vehicle_w": 1.8, "hud": False, "loop": True,
                         "lens_model": DEFAULT_LENS_MODEL, "detector": "yolo26n", "calib_samples": 40,
                         "precision": "fp32", "detector_view": "virtual"}
        self.cmds: queue.Queue = queue.Queue()
        self.status = {"state": "loading", "message": "Loading detectors..."}
        self.source: Source | None = None
        self.source_info = None
        self.undistorter = None
        self.virtual = None                # VirtualViews of the open source (detector_view="virtual")
        self.calib = None
        self.predictor = None
        self.branches: dict = {}
        self._lens_cache: dict = {}
        self.frame_cond = threading.Condition()
        self.frames = {"source": placeholder("No source open", "Choose a video, a camera or a stream"),
                       "fisheye": placeholder("No source open", size=VIEW_SIZE),
                       "undistorted": placeholder("No source open", size=VIEW_SIZE)}
        self.frame_seq = dict.fromkeys(self.frames, 0)
        self.perf = deque(maxlen=60)       # wall times of processed frames, for processing FPS
        self.position = {"t": 0.0, "frame": 0}
        self._reset_stats_locked("Session start")
        self.recording = None
        self.recordings: list = []
        self.camera_delay = None           # latest screen-flash measurement of the open live source
        self.error = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="dashboard-engine")
        self._thread.start()

    # -------------------------------------------------------------- public API (called from web threads)
    def open_source(self, kind: str, spec: str):
        self.cmds.put(("open", kind, spec))

    def seek(self, t_s: float):
        self.cmds.put(("seek", float(t_s)))

    def recalibrate(self):
        self.cmds.put(("calibrate",))

    def reset_stats(self):
        with self.lock:
            self._reset_stats_locked("Statistics reset")

    def set_record(self, on: bool):
        self.cmds.put(("record", bool(on)))

    def arrivals(self, since: float) -> dict:
        """Arrival time and grey thumbnail of every live frame after `since` (perf_counter seconds), for the
        screen-flash camera delay test. "now" lets the caller check it shares this clock (same machine)."""
        with self.lock:
            src = self.source
        live = src is not None and getattr(src, "live", False) and hasattr(src, "arrivals")
        frames = [[round(t, 6), g.tolist()] for t, g in list(src.arrivals) if t > since] if live else []
        return {"now": time.perf_counter(), "live": live, "grid": ARRIVAL_GRID, "frames": frames}

    def set_camera_delay(self, ms, flashes: int = 0, spread_ms=None):
        """Store a camera-to-laptop delay measured with screen flashes for the open live source; ms None clears it.
        It is also saved (CAMERA_DELAYS, keyed by delay_key) and shown again whenever that camera is opened.
        -> False when no live source is open."""
        with self.lock:
            if ms is None:
                self.camera_delay = None
                if self.source is not None and self.source.live:
                    saved = load_camera_delays()
                    if saved.pop(delay_key(self.source.kind, self.source.spec), None) is not None:
                        CAMERA_DELAYS.write_text(json.dumps(saved, indent=1), encoding="utf-8")
                return True
            if self.source is None or not self.source.live:
                return False
            key = delay_key(self.source.kind, self.source.spec)
            self.camera_delay = {"ms": float(ms), "flashes": int(flashes),
                                 "spread_ms": None if spread_ms is None else float(spread_ms),
                                 "source": key, "measured": datetime.now().isoformat(timespec="seconds")}
            saved = load_camera_delays()            # kept for this camera: shown again whenever it is opened
            saved[key] = {k: v for k, v in self.camera_delay.items() if k != "source"}
            CAMERA_DELAYS.parent.mkdir(parents=True, exist_ok=True)
            CAMERA_DELAYS.write_text(json.dumps(saved, indent=1), encoding="utf-8")
            return True

    def set_controls(self, changes: dict):
        clean = {}
        for k, v in changes.items():
            if k not in self.controls:
                continue
            cur = self.controls[k]
            if k == "view" and v not in VIEW_BRANCHES or k == "pacing" and v not in PACING_LABELS:
                continue
            if k == "turn_signal" and v not in ("OFF", "LEFT", "RIGHT"):
                continue
            if k == "lens_model" and (v not in LENS_LABELS or not lens_checkpoint(v).exists()):
                continue
            if k == "detector" and (v not in DETECTOR_LABELS or not DETECTOR_CKPTS[v].exists()):
                continue
            if k == "precision" and v not in PRECISION_LABELS:
                continue
            if k == "detector_view" and v not in DETECTOR_VIEW_LABELS:
                continue
            if isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, float):
                v = float(v)
            elif isinstance(cur, int):
                v = int(v)
            clean[k] = v
        with self.lock:
            changed = {k: (self.controls[k], v) for k, v in clean.items() if self.controls[k] != v}
            self.controls.update(clean)
            if "playing" in changed and self.source is not None:
                self.source.reset_clock()
            seg_changes = [f"{SEGMENT_KEYS[k]}: {_fmt_control(k, a)} → {_fmt_control(k, b)}"
                           for k, (a, b) in changed.items() if k in SEGMENT_KEYS]
            if seg_changes:
                self._new_segment("; ".join(seg_changes))
        if "lens_model" in changed:
            self.recalibrate()
        if "detector" in changed and self.predictor is not None:
            self._load_detector(self.controls["detector"])
        if "lane_thresh" in changed and self.predictor is not None:
            self.predictor.lane_thresh = self.controls["lane_thresh"]
        if "conf_scale" in changed and self.predictor is not None:
            self._apply_conf_scale()
        if "precision" in changed and self.predictor is not None:
            actual = self.predictor.set_precision(self.controls["precision"])
            if actual != self.controls["precision"]:          # FP16 asked on a CPU: say so and stay on FP32
                with self.lock:
                    self.controls["precision"] = actual
                self._set_status(self.status["state"], "FP16 needs a CUDA GPU; staying on FP32")
        return changed

    def wait_frame(self, view: str, last_seq: int, timeout: float = 1.0):
        with self.frame_cond:
            if self.frame_seq[view] == last_seq:
                self.frame_cond.wait(timeout)
            return self.frames[view], self.frame_seq[view]

    # -------------------------------------------------------------- statistics bookkeeping
    def _reset_stats_locked(self, reason: str):
        self.records: list = []
        self.segments: list = []
        self.session_acc = {k: Accumulator() for k in BRANCHES}
        self.totals = {"frames": 0, "dropped": 0}
        self.level_counts = {k: {} for k in BRANCHES}
        self._new_segment(reason)

    def _new_segment(self, change: str):
        if self.segments and self.segments[-1]["frames"] == 0:
            seg = self.segments[-1]                # nothing processed under the previous settings: merge
            seg["change"] = change if seg["change"] in ("Session start", "Statistics reset") else \
                f"{seg['change']}; {change}"
            seg["settings"] = self._settings_snapshot()
            return
        if self.segments:
            self.segments[-1]["end_video_t"] = self.position["t"]
        self.segments.append({
            "id": len(self.segments) + 1, "change": change, "wall": datetime.now().strftime("%H:%M:%S"),
            "wall_s": time.time(), "start_video_t": self.position["t"], "end_video_t": None,
            "frames": 0, "settings": self._settings_snapshot(),
            "acc": {k: Accumulator() for k in BRANCHES}})

    def _settings_snapshot(self):
        c = self.controls
        return {"view": VIEW_LABELS[c["view"]], "crop_top": c["crop_top"], "lane_thresh": c["lane_thresh"],
                "conf_scale": c["conf_scale"], "warnings": c["warnings"], "turn_signal": c["turn_signal"],
                "lens_model": LENS_LABELS[c["lens_model"]], "detector": DETECTOR_LABELS.get(c.get("detector"), "YOLO26n"),
                "precision": c.get("precision", "fp32"),
                "detector_view": DETECTOR_VIEW_LABELS[c.get("detector_view", "virtual")]}

    # -------------------------------------------------------------- model setup
    def _load_models(self):
        self.predictor = PipelinePredictor(lane_checkpoint=DEFAULT_LANE_CKPT,
                                           object_checkpoint=DETECTOR_CKPTS[self.controls["detector"]],
                                           device=self.device, lane_thresh=self.controls["lane_thresh"],
                                           lane_num_points=100, obj_conf_thresh=CLASS_THRESH)
        self._apply_conf_scale()
        dummy = np.zeros((384, 640, 3), np.uint8)
        self.predictor._run_lanes([dummy, dummy])
        self.predictor._run_objects([dummy, dummy])
        self.branches = {k: Branch(k, self.predictor) for k in BRANCHES}

    def _load_detector(self, name):
        """Swap the vehicle detector in place (same classes, same thresholds); the lane model and lens stay."""
        from ultralytics import YOLO
        self._set_status(self.status["state"], f"Loading {DETECTOR_LABELS[name]}")
        p = self.predictor
        model = YOLO(str(DETECTOR_CKPTS[name]))
        dummy = np.zeros((384, 640, 3), np.uint8)          # warm-up before the swap, so no frame waits for it
        model.predict(source=[dummy, dummy], imgsz=p.object_imgsz, conf=0.001, device=str(p.device),
                      **_yolo_precision(bool(getattr(p, "_half", False))), verbose=False)
        with self.lock:
            p.object_model = model
            names = model.names
            p.class_names = names if isinstance(names, dict) else dict(enumerate(names))
            self._apply_conf_scale()
        self._set_status(self.status["state"], f"Vehicle detector: {DETECTOR_LABELS[name]}")

    def _apply_conf_scale(self):
        s = self.controls["conf_scale"]
        p = self.predictor
        p._obj_conf_thresh_by_id = {cid: min(0.99, CLASS_THRESH.get(name, p.obj_conf_thresh_default) * s)
                                    for cid, name in p.class_names.items()}

    def _lens(self, name):
        if name not in self._lens_cache:
            self._lens_cache[name] = LensEstimator(name, device=self.device)
        return self._lens_cache[name]

    def _calibrate(self):
        src = self.source
        name = self.controls["lens_model"]
        n = self.controls["calib_samples"]
        self._set_status("calibrating", f"Estimating using {LENS_LABELS[name]}")
        t0 = time.perf_counter()
        frames = [centre_square(f) for f in src.calibration_frames(n)]
        if not frames:
            raise IOError("No frames could be read to estimate the lens")
        t_read = time.perf_counter() - t0
        est = self._lens(name)
        t1 = time.perf_counter()
        p = est.predict_median(frames, scale_to=WORK_SIDE)
        if self.device == "cuda":
            torch.cuda.synchronize()
        t_model = time.perf_counter() - t1
        params = [p[c] for c in ("k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy")]
        und = FisheyeUndistorter(params, size=WORK_SIDE, f_new=(params[4] + params[5]) / 2.0)
        # re-aimed views: the lens in pixels of the whole original frame (it was fitted on the resized centre
        # square), then the driving direction from optical flow
        t2 = time.perf_counter()
        side = min(src.w, src.h)
        s = side / WORK_SIDE
        full = params[:4] + [params[4] * s, params[5] * s, params[6] * s + (src.w - side) // 2,
                             params[7] * s + (src.h - side) // 2]
        heading, used = heading_from_pairs(src.motion_pairs(), full)
        virtual = VirtualViews(full, heading, lane_size=LANE_VIEW_SIZE, object_size=OBJ_VIEW_SIZE,
                               object_horizon=OBJ_VIEW_HORIZON)
        t_heading = time.perf_counter() - t2
        th = np.radians(np.linspace(0, 90, 46))
        k1, k2, k3, k4, f = params[0], params[1], params[2], params[3], params[4]
        r = f * (th + k1 * th ** 3 + k2 * th ** 5 + k3 * th ** 7 + k4 * th ** 9)
        with self.lock:
            self.undistorter = und
            self.virtual = virtual
            self.calib = {"model": LENS_LABELS[name], "model_key": name, "samples": len(frames),
                          "heading": {"yaw_deg": round(virtual.yaw_deg, 1), "pitch_deg": round(virtual.pitch_deg, 1),
                                      "pairs_used": used, "seconds": round(t_heading, 2)},
                          "params": {k: p[k] for k in ("fx", "k1", "k2", "k3", "k4", "cx", "cy")},
                          "std": {k: p["std"][k] for k in ("fx", "k1", "k2", "k3", "k4")},
                          "read_s": t_read, "model_s": t_model, "model_ms_per_frame": 1000 * t_model / len(frames),
                          "work_side": WORK_SIDE,
                          "curve": {"theta_deg": np.degrees(th).round(2).tolist(), "r_px": r.round(2).tolist()},
                          "when": datetime.now().strftime("%H:%M:%S")}
            for b in self.branches.values():
                b.reset()
            if self.segments and self.segments[-1]["frames"] > 0:
                self._new_segment(f"Lens re-estimated ({LENS_LABELS[name]})")
        self._set_status("ready", "Lens estimated")

    def _set_status(self, state, message):
        with self.lock:
            self.status = {"state": state, "message": message}

    # -------------------------------------------------------------- main loop
    def _run(self):
        try:
            self._load_models()
            self._set_status("idle", "No source open")
        except Exception as e:                      # noqa: BLE001 -- shown in the page
            self._set_status("error", f"Could not load the detectors: {e}")
            return
        while True:
            try:
                self._handle_commands()
                with self.lock:
                    c = dict(self.controls)
                    c["_segment"] = self.segments[-1]   # the frame counts under the settings it was run with
                    src = self.source
                if src is None or not c["playing"] or self.undistorter is None:
                    time.sleep(0.03)
                    continue
                got = src.read(c["pacing"], c["speed"])
                if got is None:
                    if src.ended:
                        if not src.live and c["loop"] and src.kind != "image":
                            src.seek(0.0)
                            for b in self.branches.values():
                                b.reset()
                            continue
                        with self.lock:
                            self.controls["playing"] = False
                        self._set_status("ended", "Image processed" if src.kind == "image" else
                                         "End of video" if not src.live else "Stream ended")
                    continue
                self._process(*got, c)
            except Exception as e:                  # noqa: BLE001 -- keep the engine alive, report in the page
                with self.lock:
                    self.controls["playing"] = False
                self._set_status("error", f"{type(e).__name__}: {e}")
                time.sleep(0.2)

    def _handle_commands(self):
        while True:
            try:
                cmd = self.cmds.get_nowait()
            except queue.Empty:
                return
            if cmd[0] == "open":
                self._open(cmd[1], cmd[2])
            elif cmd[0] == "seek" and self.source is not None:
                self.source.seek(cmd[1])
                with self.lock:
                    self.position = {"t": cmd[1], "frame": self.source.pos}
                    for b in self.branches.values():
                        b.reset()
                    self._new_segment(f"Jumped to {cmd[1]:.1f} s")
            elif cmd[0] == "calibrate" and self.source is not None:
                try:
                    self._calibrate()
                except Exception as e:              # noqa: BLE001
                    self._set_status("error", f"Lens estimation failed: {e}")
            elif cmd[0] == "record":
                self._toggle_record(cmd[1])

    def _open(self, kind, spec):
        self._toggle_record(False)
        with self.lock:
            if self.source is not None:
                self.source.close()
            self.source, self.source_info, self.undistorter, self.calib = None, None, None, None
            self.virtual = None
            self.camera_delay = None                # it belonged to the old source
            self.controls["playing"] = False
        self._set_status("opening", f"Opening {public(spec)}...")
        try:
            src = open_any(kind, spec)
        except Exception as e:                      # noqa: BLE001
            self._set_status("error", str(e))
            return
        with self.lock:
            self.source, self.source_info = src, src.info()
            if src.live:                            # this camera's earlier screen-flash measurement, if any
                d = load_camera_delays().get(delay_key(src.kind, src.spec))
                self.camera_delay = {**d, "source": delay_key(src.kind, src.spec)} if d else None
            self.position = {"t": 0.0, "frame": 0}
            self._reset_stats_locked(f"Opened {src.name}")
            for b in self.branches.values():
                b.reset()
        try:
            self._calibrate()
        except Exception as e:                      # noqa: BLE001
            self._set_status("error", f"Lens estimation failed: {e}")
            return
        with self.lock:
            self.controls["playing"] = True
            src.reset_clock()
        self._set_status("running", "Running")

    def _process(self, frame, idx, t, dropped, c):
        t_start = time.perf_counter()
        sq = centre_square(frame)
        run = VIEW_BRANCHES[c["view"]]
        top = int(WORK_SIDE * c["crop_top"])
        virtual = c["detector_view"] == "virtual" and self.virtual is not None
        inputs, lane_inputs, prep, whole = {}, {}, {}, {}
        for k in run:
            t0 = time.perf_counter()
            if k == "undistorted" and virtual:      # re-aimed views from the whole frame; no crop
                lane_inputs[k] = self.virtual.lane_view(frame)
                inputs[k] = self.virtual.object_view(frame)
                whole[k] = None
            else:
                img = sq if k == "fisheye" else self.undistorter(sq)
                whole[k] = img
                inputs[k] = lane_inputs[k] = np.ascontiguousarray(img[top:])
            prep[k] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        lanes = self.predictor._run_lanes([lane_inputs[k] for k in run])
        lane_ms = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        objs = self.predictor._run_objects([inputs[k] for k in run])
        obj_ms = (time.perf_counter() - t0) * 1e3
        if "undistorted" in run:
            und = self.branches["undistorted"]
            # re-aimed view: a car on the road has its bottom below the horizon (at 45%), and a near truck touches
            # the top edge and fills the height, so those two rules are off; square view: the Branch defaults
            f = und.pipe.show_object_filter
            f.min_bottom_ratio = OBJ_VIEW_HORIZON - VIRTUAL_HORIZON_MARGIN if virtual else 0.5
            f.top_edge_ratio = 0.0 if virtual else 0.05
            f.max_height_ratio = 1.0 if virtual else 0.9
            if virtual:                              # lane-view pixels -> the vehicle view that is drawn
                und.pipe.virtual_views = self.virtual
                i = run.index("undistorted")
                lanes[i] = und.pipe._lanes_to_object_view(lanes[i])

        now = time.perf_counter()
        self.perf.append(now)
        proc_fps = (len(self.perf) - 1) / (now - self.perf[0]) if len(self.perf) > 1 else 0.0
        fps = self.source.fps
        if self.source.live:
            t = now - self.source._t_open

        out, recs = {}, {}
        for k, ln, ob in zip(run, lanes, objs):
            br = self.branches[k]
            if not br.active:                       # resumed after being off: start its tracking afresh
                br.reset()
                br.active = True
            out[k], recs[k] = br.step(inputs[k], ln, ob, idx, t, fps, c, prep[k], full=whole[k])
        for k in BRANCHES:
            if k not in run and self.branches[k].active:
                self.branches[k].active = False
                self._publish(k, placeholder("Not processed", f"Detector input is set to {VIEW_LABELS[c['view']]}",
                                                         size=VIEW_SIZE))

        for k, vis in out.items():
            if vis.shape[0] != vis.shape[1]:        # 16:9 re-aimed view: pad to the square video slot
                pad = vis.shape[1] - vis.shape[0]
                vis = cv2.copyMakeBorder(vis, pad // 2, pad - pad // 2, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            self._publish(k, cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
        if self.totals["frames"] % 3 == 0:
            thumb = cv2.resize(frame, (320, int(frame.shape[0] * 320 / frame.shape[1])), interpolation=cv2.INTER_AREA)
            self._publish("source", cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
        if self.recording is not None:
            self._write_record(out, t)

        total_ms = (time.perf_counter() - t_start) * 1e3
        und_ms = sum(prep.values())             # undistortion map or re-aimed views (the fisheye crop is ~0 ms)
        warn_ms = sum(r["warn_ms"] for r in recs.values())
        row = {"n": self.totals["frames"], "wall_s": time.time(), "video_t": t, "frame": idx,
               "view": c["view"], "dropped": dropped, "lane_ms": lane_ms, "obj_ms": obj_ms,
               "total_ms": total_ms, "proc_fps": proc_fps, "b": recs,
               # delay parts (DELAY_STAGES); "output" is the rest of total_ms, so the parts add up to it exactly
               "read_ms": self.source.last_read_ms, "und_ms": und_ms, "warn_ms": warn_ms,
               "out_ms": max(0.0, total_ms - und_ms - lane_ms - obj_ms - warn_ms)}
        with self.lock:
            seg = c["_segment"]
            if not any(s is seg for s in self.segments[-3:]):   # statistics were reset meanwhile
                seg = self.segments[-1]
            row["seg"] = seg["id"]
            seg["frames"] += 1
            for k, r in recs.items():
                seg["acc"][k].add(r, t, fps)
                self.session_acc[k].add(r, t, fps)
                lc = self.level_counts[k]
                lc[r["level"]] = lc.get(r["level"], 0) + 1
            self.totals["frames"] += 1
            self.totals["dropped"] += dropped
            self.records.append(row)
            if len(self.records) > MAX_RECORDS:
                del self.records[:len(self.records) - MAX_RECORDS]
            self.position = {"t": t, "frame": idx}
            if self.status["state"] != "running":
                self.status = {"state": "running", "message": "Running"}

    def _publish(self, view, jpeg):
        with self.frame_cond:
            self.frames[view] = jpeg
            self.frame_seq[view] += 1
            self.frame_cond.notify_all()

    # -------------------------------------------------------------- recording
    def _toggle_record(self, on):
        if on and self.recording is None and self.source is not None:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            path = RECORD_DIR / f"session_{datetime.now():%Y%m%d_%H%M%S}_raw.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.source.fps, (1280, 400))
            self.recording = {"path": path, "writer": writer, "frames": 0, "since": time.time(),
                              "fps": self.source.fps, "t_last": None, "t0": 0.0, "f0": 0}
        elif not on and self.recording is not None:
            rec, self.recording = self.recording, None
            rec["writer"].release()
            entry = {"name": rec["path"].name, "frames": rec["frames"], "state": "encoding"}
            self.recordings.insert(0, entry)

            def encode():
                final = to_browser_mp4(rec["path"])
                entry.update(name=final.name, state="ready")
            threading.Thread(target=encode, daemon=True).start()

    def _write_record(self, out, t):
        """Write the side-by-side canvas as often as the time since the last processed frame needs, so the
        recording plays at the video's own speed even when frames were skipped to keep up."""
        canvas = np.full((400, 1280, 3), 30, np.uint8)
        for i, k in enumerate(BRANCHES):
            x0 = i * 640
            cv2.putText(canvas, BRANCH_LABELS[k].upper(), (x0 + 10, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (220, 220, 220), 1, cv2.LINE_AA)
            img = out.get(k)
            if img is None:
                cv2.putText(canvas, "not processed", (x0 + 260, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (140, 140, 140), 1, cv2.LINE_AA)
                continue
            h, w = img.shape[:2]
            s = min(640 / w, 384 / h)
            img = cv2.resize(img, (int(w * s), int(h * s)))
            canvas[16:16 + img.shape[0], x0:x0 + img.shape[1]] = img
        rec = self.recording
        dt = None if rec["t_last"] is None else t - rec["t_last"]
        rec["t_last"] = t
        if dt is None or not 0 < dt <= RECORD_GAP_S:
            rec["t0"], rec["f0"], n = t, rec["frames"], 1
        else:
            n = round((t - rec["t0"]) * rec["fps"]) + 1 - (rec["frames"] - rec["f0"])
        for _ in range(n):
            rec["writer"].write(canvas)
        rec["frames"] += max(n, 0)

    # -------------------------------------------------------------- state for the page
    def snapshot(self) -> dict:
        with self.lock:
            c = dict(self.controls)
            now = time.time()
            recent = []
            for r in reversed(self.records):
                if now - r["wall_s"] > CHART_S:
                    break
                recent.append(r)
            recent.reverse()
            fps = self.source.fps if self.source else 30.0
            window = [r for r in recent if now - r["wall_s"] <= WINDOW_S]
            seg = self.segments[-1]
            stats = {
                "segment": {k: seg["acc"][k].summary() for k in BRANCHES},
                "window": {k: summarize_rows(window, k, fps) for k in BRANCHES},
                "session": {k: self.session_acc[k].summary() for k in BRANCHES},
            }
            step = max(1, len(recent) // 400)
            chart = [{"ago": round(r["wall_s"] - now, 2),
                      **{f"{k}_{f}": (r["b"][k][f] if k in r["b"] else None)
                         for k in BRANCHES for f in ("dets", "lanes", "det_conf", "tracks")},
                      "ms": round(r["total_ms"], 1)} for r in recent[::step]]
            markers = [{"ago": round(s["wall_s"] - now, 2), "id": s["id"], "change": s["change"]}
                       for s in self.segments if now - s["wall_s"] <= CHART_S]
            last = self.records[-1] if self.records else None
            live = None
            if last:
                live = {"view": last["view"], "video_t": last["video_t"], "frame": last["frame"],
                        "proc_fps": last["proc_fps"], "lane_ms": last["lane_ms"], "obj_ms": last["obj_ms"],
                        "total_ms": last["total_ms"],
                        "b": {k: {f: v for f, v in r.items() if f != "by_class"} for k, r in last["b"].items()}}
            segments = [{"id": s["id"], "change": s["change"], "wall": s["wall"], "frames": s["frames"],
                         "start_video_t": s["start_video_t"],
                         "end_video_t": s["end_video_t"] if s["end_video_t"] is not None else self.position["t"],
                         "settings": s["settings"], "stats": {k: s["acc"][k].summary() for k in BRANCHES}}
                        for s in self.segments[-60:]]
            n = self.totals["frames"]
            return {
                "controls": c, "status": dict(self.status), "source": self.source_info, "calib": self.calib,
                "device": self.device, "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
                "position": dict(self.position), "live": live, "stats": stats, "chart": chart, "markers": markers,
                "segments": segments,
                "totals": {**self.totals, "dropped_pct": 100.0 * self.totals["dropped"] / max(1, n + self.totals["dropped"])},
                "recording": None if self.recording is None else
                {"frames": self.recording["frames"], "seconds": now - self.recording["since"]},
                "recordings": list(self.recordings[:10]),
                "delay": {"parts": self.delay_parts(), "labels": DELAY_STAGES},   # page's delay bar = Grafana's
                "camera_delay": None if self.camera_delay is None else
                {k: v for k, v in self.camera_delay.items() if k != "source"},
                "options": {"view": VIEW_LABELS, "pacing": PACING_LABELS,
                            "lens_model": {k: v for k, v in LENS_LABELS.items() if lens_checkpoint(k).exists()},
                            "detector": {k: v for k, v in DETECTOR_LABELS.items() if DETECTOR_CKPTS[k].exists()},
                            "precision": PRECISION_LABELS, "detector_view": DETECTOR_VIEW_LABELS},
            }

    # -------------------------------------------------------------- feedback + monitoring
    def feedback_context(self, view: str | None = None):
        """-> ({view: jpeg}, context) for the frame on screen now; view None = every processed version."""
        with self.lock:
            last = self.records[-1] if self.records else None
            if last is None:
                raise RuntimeError("Nothing has been processed yet")
            views = [v for v in last["b"] if view in (None, v)]
            if not views:
                raise RuntimeError(f"The {view} version is not being processed")
            keys = ("level", "lanes", "dets", "tracks", "ttc_s", "message", "lane_conf", "det_conf", "by_class")
            context = {
                "source": (self.source_info or {}).get("name"), "video_t": last["video_t"], "frame": last["frame"],
                "views": views,
                "per_view": {v: {k: last["b"][v].get(k) for k in keys} for v in views},
                "settings": self._settings_snapshot(),
                "lens": None if not self.calib else {"model": self.calib["model"], "params": self.calib["params"]},
            }
            main = last["b"][views[-1]]          # undistorted when both run: the pipeline's real output
            context["predicted"] = {"view": views[-1], "level": main.get("level"), "lanes": main.get("lanes"),
                                    "vehicles": main.get("tracks")}
        with self.frame_cond:
            frames = {v: self.frames[v] for v in views}
        return frames, context

    def delay_parts(self) -> dict:
        """Mean delay per stage (DELAY_STAGES keys, ms) over the frames processed in the last DELAY_WINDOW_S;
        {} when nothing was processed in that time (paused, stopped). camera_to_laptop only when measured."""
        with self.lock:
            now = time.time()
            rows = []
            for r in reversed(self.records):
                if now - r["wall_s"] > DELAY_WINDOW_S:
                    break
                rows.append(r)
            cam = self.camera_delay
            live = self.source is not None and self.source.live
        if not rows:
            return {}
        mean = lambda k: sum(r[k] for r in rows) / len(rows)          # noqa: E731
        out = {"camera_to_laptop": cam["ms"]} if cam and live else {}
        out.update(frame_wait=mean("read_ms"), undistortion=mean("und_ms"), lane_detector=mean("lane_ms"),
                   vehicle_detector=mean("obj_ms"), warnings=mean("warn_ms"), output=mean("out_ms"))
        return out

    def metric_gauges(self) -> list:
        delay = self.delay_parts()
        with self.lock:
            last = self.records[-1] if self.records else None
            t = dict(self.totals)
            lc = {k: dict(v) for k, v in self.level_counts.items()}
            state = self.status["state"]
            prec = self.controls.get("precision", "fp32")
            cam = self.camera_delay
        g = [
            ("dashboard_frames_processed_total", "Frames processed since the statistics were reset", "counter",
             [({}, t["frames"])]),
            ("dashboard_frames_dropped_total", "Frames skipped to keep up with real time", "counter",
             [({}, t["dropped"])]),
            ("dashboard_engine_running", "1 when the engine is processing a source", "gauge",
             [({"state": state, "precision": prec}, 1.0 if state == "running" else 0.0)]),
            ("dashboard_warning_frames_total", "Frames per warning level and detector input", "counter",
             [({"input": k, "level": lv}, n) for k, d in lc.items() for lv, n in sorted(d.items())]),
        ]
        if last:
            g += [
                ("dashboard_processing_fps", "Frames processed per second (last 60 frames)", "gauge",
                 [({}, last["proc_fps"])]),
                ("dashboard_stage_latency_ms", "Time per stage for the last frame", "gauge",
                 [({"stage": "lane_model"}, last["lane_ms"]), ({"stage": "vehicle_model"}, last["obj_ms"]),
                  ({"stage": "total"}, last["total_ms"])]),
                ("dashboard_detections", "Vehicle detections on the last frame", "gauge",
                 [({"input": k}, r["dets"]) for k, r in last["b"].items()]),
            ]
        if delay:
            g.append(("dashboard_delay_ms", f"Delay per stage from the camera to the warning, mean over the last "
                      f"{DELAY_WINDOW_S:g} s of frames (camera_to_laptop: latest screen-flash measurement)", "gauge",
                      [({"stage": k, "name": DELAY_STAGES[k]}, v) for k, v in delay.items()]))
        if cam:
            g.append(("dashboard_camera_delay_measured_ms", "Latest screen-flash measurement of the camera-to-laptop "
                      "delay of the open live source", "gauge", [({}, cam["ms"])]))
        return g

    # -------------------------------------------------------------- exports
    def log_csv(self) -> str:
        with self.lock:
            rows = list(self.records)
        buf = io.StringIO()
        fields = ["frame", "video_t", "seg", "view", "dropped", "lane_ms", "obj_ms", "total_ms", "proc_fps"]
        bfields = ["lanes", "lane_conf", "ego", "dets", "det_conf", "tracks", "new_ids", "level", "score",
                   "ttc_s", "fcw", "ldw", "prep_ms", "message"] + [f"n_{c}" for c in CLASS_THRESH]
        w = csv.writer(buf)
        w.writerow(fields + [f"{k}_{f}" for k in BRANCHES for f in bfields])
        for r in rows:
            line = [r[f] if not isinstance(r[f], float) else round(r[f], 4) for f in fields]
            for k in BRANCHES:
                b = r["b"].get(k)
                for f in bfields:
                    if b is None:
                        line.append("")
                    elif f.startswith("n_"):
                        line.append(b["by_class"][f[2:]])
                    else:
                        v = b[f]
                        line.append("" if v is None else round(v, 4) if isinstance(v, float) else v)
            w.writerow(line)
        return buf.getvalue()

    def segments_csv(self) -> str:
        snap = self.snapshot()["segments"]
        buf = io.StringIO()
        w = csv.writer(buf)
        metrics = ["frames", "lanes", "ego", "lane_conf", "dets", "det_conf", "tracks", "new_ids_per_min", "warn",
                   "prep_ms"]
        w.writerow(["segment", "wall_time", "change", "video_from_s", "video_to_s", "detector_input", "crop_top",
                    "lane_thresh", "conf_scale", "warnings", "turn_signal", "lens_model", "detector", "undistorted_framing"]
                   + [f"{k}_{m}" for k in BRANCHES for m in metrics])
        for s in snap:
            st = s["settings"]
            line = [s["id"], s["wall"], s["change"], round(s["start_video_t"], 2), round(s["end_video_t"], 2),
                    st["view"], st["crop_top"], st["lane_thresh"], st["conf_scale"], st["warnings"],
                    st["turn_signal"], st["lens_model"], st.get("detector", ""), st.get("detector_view", "")]
            for k in BRANCHES:
                sm = s["stats"][k] or {}
                line += ["" if sm.get(m) is None else round(sm[m], 4) for m in metrics]
            w.writerow(line)
        return buf.getvalue()
