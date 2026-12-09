"""This runs the full pipeline (undistortion, lanes, road users, warnings) once per lens model on the same video, so
the lens models can be compared side by side on real footage. The lens is estimated once per model from frames
spread over the whole video; the detector settings are the same as app.py.

To use it, download the checkpoints, then run:
    python src/pipeline/run_lens_models.py --video media/sample.mp4 --start 60 --duration 120
    python src/pipeline/run_lens_models.py --models OurModel,TinyCNN --duration 0        # whole video
You will expect the input of a fisheye video (default: the sample video), and the output of one video
outputs/lens_models/<video>_<model>.mp4 and its estimated lens <video>_<model>_camera.json per model.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pipeline import (FISHEYE_MODELS, PROJECT_ROOT, Pipeline, PipelinePredictor, ShowObjectFilter,  # noqa: E402
                      find_sample_video)
from undistortion.lens_estimator import checkpoint_path  # noqa: E402

THRESHOLDS = {"pedestrian": 0.3544, "bicycle": 0.1221, "motorcycle": 0.2893, "vehicle": 0.25}
PARAMS = ["k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy"]


def cut_clip(src, start_s, dur_s, dst):
    """The part [start_s, start_s + dur_s) of the video, same size and frame rate."""
    if dst.exists():
        return dst
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(int(round(dur_s * fps))):
        ok, f = cap.read()
        if not ok:
            break
        out.write(f)
    cap.release()
    out.release()
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=None, help="fisheye video (default: the sample video)")
    ap.add_argument("--models", default=",".join(FISHEYE_MODELS))
    ap.add_argument("--start", type=float, default=0.0, help="clip start (seconds)")
    ap.add_argument("--duration", type=float, default=60.0, help="clip length (seconds); 0 = whole video")
    ap.add_argument("--samples", type=int, default=100, help="frames used to estimate the lens")
    ap.add_argument("--detector-view", default="square", choices=["square", "virtual"])
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "lens_models")
    a = ap.parse_args()
    video = a.video or find_sample_video()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    clip = video if a.duration <= 0 else cut_clip(
        video, a.start, a.duration, a.out_dir / f"_{video.stem}_{int(a.start)}s_{int(a.duration)}s.mp4")
    predictor = PipelinePredictor(lane_thresh=0.8, lane_lmw=9, max_lane=0, lane_num_points=100,
                                  obj_conf_thresh=THRESHOLDS)
    for name in a.models.split(","):
        if not checkpoint_path(name).exists():
            print(f"skipped {name}: no checkpoint")
            continue
        pipe = Pipeline(
            predictor=predictor,
            show_object_filter=ShowObjectFilter(confirm_frames=3, iou_match_thresh=0.3, max_missed=10,
                                                max_area_ratio=0.9, max_height_ratio=0.9,
                                                min_bottom_ratio=0.50, top_edge_ratio=0.05),
            fisheye_model=name, fisheye_samples=a.samples,
            lane_fill_hold_frames=10, batch_size=4, output_fps=30, draw_scale=0.6, line_thickness=2,
            lane_line_width=4, show_window=False, enable_undistort=True, crop_top_ratio=0.4,
            crop_bottom_ratio=0.0, enable_warnings=True, turn_signal=None, detector_view=a.detector_view,
        )
        cap = cv2.VideoCapture(str(video))           # lens from the whole video, not only the clip
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        pipe.undistorter = pipe._default_undistorter(cap, w, h)
        cap.release()
        params = dict(zip(PARAMS, map(float, pipe.undistorter.params)))
        print(name, json.dumps({k: round(v, 4) for k, v in params.items()}), flush=True)
        out = a.out_dir / f"{video.stem}_{name}.mp4"
        pipe.run(str(clip), str(out))
        (a.out_dir / f"{video.stem}_{name}_camera.json").write_text(json.dumps(params, indent=1))
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
