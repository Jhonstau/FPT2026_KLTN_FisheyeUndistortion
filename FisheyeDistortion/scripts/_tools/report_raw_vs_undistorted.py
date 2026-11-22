"""Report figure: YOLO26n + BezierLaneNet on raw fisheye frames vs the same frames undistorted with PolarCurveNet.

Runs the real dashboard code path (Pipeline/dashboard_engine.py) headless:
  centre square -> 640, lens = median PolarCurveNet (polar_run5) prediction over 40 frames spread over the video,
  undistortion with f_new = predicted f, top 40 % cropped before detection, per-class thresholds, lane threshold
  0.8, OC-SORT / show filter / ego-lane fill / warnings exactly as in the dashboard.
Each target frame is reached by running the WARMUP frames before it, so tracked boxes are confirmed as they
would be in the live dashboard.

    .venv/Scripts/python FisheyeDistortion/scripts/_tools/report_raw_vs_undistorted.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Pipeline"))
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import dashboard_engine as de  # noqa: E402

VIDEO = ROOT / "media" / "sample.mp4"
FRAMES = [23930, 30550, 58]
WARMUP = 15
OUT = ROOT / "FisheyeDistortion" / "models" / "kout" / "street-compare" / "raw_vs_undistorted"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eng = de.Engine.__new__(de.Engine)            # use the engine's pieces without starting its thread
    de.Engine.__init__(eng)
    c = dict(eng.controls)
    eng._load_models()
    orig_update = de.ShowObjectFilter.update      # remember the boxes the show filter lets through

    def _update(self, objects, shape):
        self.last_shown = orig_update(self, objects, shape)
        return self.last_shown
    de.ShowObjectFilter.update = _update
    src = de.Source("file", str(VIDEO))

    # lens: same as Engine._calibrate
    frames = [de.centre_square(f) for f in src.calibration_frames(c["calib_samples"])]
    p = eng._lens(c["lens_model"]).predict_median(frames, scale_to=de.WORK_SIDE)
    params = [p[k] for k in ("k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy")]
    und = de.FisheyeUndistorter(params, size=de.WORK_SIDE, f_new=(params[4] + params[5]) / 2.0)

    top = int(de.WORK_SIDE * c["crop_top"])
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    results, tiles = [], []
    for target in FRAMES:
        for b in eng.branches.values():
            b.reset()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target - WARMUP))
        idx = max(0, target - WARMUP)
        while idx <= target:
            ok, frame = cap.read()
            if not ok:
                raise IOError(f"cannot read frame {idx}")
            sq = de.centre_square(frame)
            whole = {"fisheye": sq, "undistorted": und(sq)}
            inputs = {k: np.ascontiguousarray(v[top:]) for k, v in whole.items()}
            batch = [inputs[k] for k in de.BRANCHES]
            lanes = eng.predictor._run_lanes(batch)
            objs = eng.predictor._run_objects(batch)
            vis = {}
            for k, ln, ob in zip(de.BRANCHES, lanes, objs):
                vis[k], rec = eng.branches[k].step(inputs[k], ln, ob, idx, idx / fps, fps, c, 0.0, full=whole[k])
                if idx == target:
                    shown = [(o["class_name"], round(float(o["confidence"]), 3))
                             for o in eng.branches[k].pipe.show_object_filter.last_shown]
                    results.append({
                        "shown": shown,
                        "frame": target, "branch": k,
                        "lanes": [round(float(l["confidence"]), 3) for l in ln],
                        "detections": [(o["class_name"], round(float(o["confidence"]), 3), [round(float(v)) for v in o["bbox"]]) for o in ob],
                        "ego_lane": rec["ego"], "level": rec["level"], "message": rec["message"]})
            idx += 1
        for k in de.BRANCHES:
            cv2.imwrite(str(OUT / f"frame{target}_{k}.png"), vis[k])
        tiles.append([cv2.cvtColor(vis[k], cv2.COLOR_BGR2RGB) for k in de.BRANCHES])

    lens = {k: float(p[k]) for k in ("fx", "k1", "k2", "k3", "k4", "cx", "cy")}
    (OUT / "results.json").write_text(json.dumps({"lens": lens, "frames": results}, indent=1))

    fig, ax = plt.subplots(len(tiles), 2, figsize=(10, 5 * len(tiles)), dpi=150)
    for r, row in enumerate(tiles):
        for col, im in enumerate(row):
            ax[r, col].imshow(im)
            ax[r, col].axis("off")
    ax[0, 0].set_title("Raw fisheye", fontsize=15, fontweight="bold", loc="left")
    ax[0, 1].set_title("Undistorted with our model", fontsize=15, fontweight="bold", loc="left")
    fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=0.6)
    fig.savefig(OUT / "raw_vs_undistorted.jpg", pil_kwargs={"quality": 90})
    print(json.dumps({"lens": lens, "frames": results}, indent=1))


if __name__ == "__main__":
    main()
