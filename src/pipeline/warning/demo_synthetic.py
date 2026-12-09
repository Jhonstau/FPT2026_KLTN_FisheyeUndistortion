"""This is a synthetic test of the warning module (risk_assessment.py). It simulates a straight 2-lane road and
feeds the module lanes and boxes in the pipeline's formats, so no model is needed.

To use it, run from src/pipeline/warning/:
    python demo_synthetic.py drift          # drifts toward the right line, lead car brakes, car on the right
    python demo_synthetic.py lane_change    # signalled lane change to the left, no vehicles
You will expect no input, and the output of risk_<scenario>.mp4 and risk_<scenario>.jsonl next to this file.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from risk_assessment import (Camera, Detection, RiskAssessor, RiskConfig, draw_risk_overlay,
                             lanes_from_pipeline)

W = H = 720
F, CAM_H, HOR = 400.0, 1.4, 0.4 * 720
FPS, DT = 30.0, 1 / 30.0
ROI_TOP = int(0.5 * H)                       # same as pipeline ROI_top=0.5
rng = np.random.default_rng(0)


def proj(X, Z):
    return W / 2 + F * X / Z, HOR + F * CAM_H / Z


def lane_result(e):
    """Lane markings at X = -5.25,-1.75,1.75,5.25 (m, lane frame) seen by an ego displaced by e (m)."""
    lanes = []
    for i, X in enumerate((-5.25, -1.75, 1.75, 5.25)):
        Z = np.linspace(2.0, 70, 400)
        x, y = proj(X - e, Z)
        keep = (x > 0) & (x < W - 1) & (y >= ROI_TOP) & (y < H)          # model only sees the ROI/frame
        if keep.sum() < 5:
            continue
        pts = np.stack([x[keep] + rng.normal(0, 0.8, keep.sum()), y[keep] - ROI_TOP], 1)   # ROI coords
        lanes.append({"id": i, "confidence": 0.95, "points": pts.tolist(), "control_points": []})
    return {"num_lanes": len(lanes), "lanes": lanes}


def box(X, Z, w_m=1.8, h_m=1.5, cls="car", tid=None):
    xc, yb = proj(X, Z)
    w, h = F * w_m / Z, F * h_m / Z
    j = rng.normal(0, 0.6, 4)
    return Detection((xc - w / 2 + j[0], yb - h + j[1], xc + w / 2 + j[2], yb + j[3]), cls, 0.9, tid)


def scenario(name):
    T = 12.0 if name == "drift" else 8.0
    ego_v, lead_z, lead_v, e, ev = 20.0, 38.0, 17.0, 0.0, 0.0
    side_z = 12.0
    for k in range(int(T * FPS)):
        t = k * DT
        if name == "drift":
            ev = 0.5 if 2.0 <= t < 4.8 else (-0.6 if 4.8 <= t < 7.0 else 0.0)   # drift right, then correct
            lead_v = 17.0 if t < 5.0 else max(6.0, 17.0 - 4.0 * (t - 5.0))        # lead brakes at t=5
            lead_z += (lead_v - ego_v) * DT
            dets = []
            if lead_z > 3:
                dets.append(box(-e, lead_z, tid=7))                                      # lead car in ego lane
            dets.append(box(3.5 - e, side_z, cls="car", tid=9))                      # car in the right lane
            sig = None
        else:
            ev = -1.4 if 2.0 <= t < 4.5 else 0.0                                      # change to the left lane
            dets, sig = [], "LEFT" if 1.5 <= t < 5.5 else None
        e += ev * DT
        yield t, e, lane_result(e), dets, sig


def main(name):
    out_dir = Path(__file__).parent
    ra = RiskAssessor(RiskConfig(W, H, FPS, camera=Camera(F, CAM_H, HOR)))
    vw = cv2.VideoWriter(str(out_dir / f"risk_{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    jl = open(out_dir / f"risk_{name}.jsonl", "w")
    last, log = None, []
    for k, (t, e, lanes_raw, dets, sig) in enumerate(scenario(name)):
        lanes = lanes_from_pipeline(lanes_raw, crop_origin=(0, ROI_TOP))
        r = ra.process(lanes, dets, t=t, frame_idx=k, turn_signal=sig, ego_speed_mps=20.0)
        jl.write(json.dumps(r.to_dict()) + "\n")
        key = (r.level, r.fcw["state"], r.ldw["state"], r.ldw["side"], r.ldw["event"])
        if key != last:
            log.append((t, e, key, r.fcw["ttc_s"], r.ldw["left_edge_m"], r.ldw["right_edge_m"]))
            last = key
        img = np.full((H, W, 3), 60, np.uint8)
        cv2.rectangle(img, (0, 0), (W, int(HOR)), (140, 110, 90), -1)
        for L in lanes_raw["lanes"]:
            p = (np.array(L["points"]) + [0, ROI_TOP]).astype(np.int32)
            cv2.polylines(img, [p], False, (255, 255, 255), 3)
        for d in dets:
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (200, 120, 40), -1)
        vw.write(draw_risk_overlay(img, r))
    vw.release()
    jl.close()
    print(f"{'t(s)':>5} {'ego e(m)':>8}  level   FCW      LDW(side)         event            TTC  Ledge Redge")
    for t, e, (lv, f, l, s, ev), ttc, el, er in log:
        print(f"{t:5.2f} {e:8.2f}  {lv:7} {f:8} {l + ('-' + s if s else ''):17} {str(ev or ''):24}{ttc} {el} {er}")
    return log


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "drift")
