"""Risk assessment: Forward Collision Warning (FCW) + Lane Departure / Lane Change Warning (LDW/LCW).

Consumes lane-detection output (Bezier lane polylines) and object-detection output (boxes,
optionally tracked) and produces a frame-by-frame risk status. It performs no detection itself.

All coordinates are pixels in ONE common image frame (the undistorted frame). Lane points that
come from a cropped ROI must be shifted by the crop origin (see `lanes_from_pipeline`).

    ra = RiskAssessor(RiskConfig(frame_w=720, frame_h=720, fps=30, camera=Camera(f_px=400)))
    risk = ra.process(lanes, detections, t=frame_idx / fps)
    risk.level, risk.fcw["state"], risk.ldw["state"]
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SAFE, CAUTION, DANGER = "SAFE", "CAUTION", "DANGER"
RANK = {SAFE: 0, CAUTION: 1, DANGER: 2}
LEFT, RIGHT = "LEFT", "RIGHT"

# typical real-world widths (m) for the 7 classes in ObjectDetection/data.yaml
REAL_WIDTH_M = {"car": 1.8, "bus": 2.5, "truck": 2.5, "motorcyclist": 0.8,
                "bicycle": 0.6, "pedestrian": 0.5, "other_vehicle": 1.8}


# ----------------------------------------------------------------------------- config / inputs
@dataclass
class Camera:
    """Optional pinhole model of the (undistorted) frame; enables metric distance."""
    f_px: float
    height_m: float = 1.4
    horizon_y: Optional[float] = None


@dataclass
class RiskConfig:
    frame_w: int
    frame_h: int
    fps: float = 30.0
    camera: Optional[Camera] = None
    # --- ego / lane geometry
    ego_x_frac: float = 0.5          # camera x position as fraction of width (vehicle centre line)
    lane_ref_y_frac: float = 0.72    # image row where lateral position is measured
    lane_width_m: float = 3.5
    vehicle_width_m: float = 1.8
    min_lane_conf: float = 0.3
    max_extrap_frac: float = 0.35    # max extrapolation of a lane below its last point (x frame_h)
    lane_hold_frames: int = 15
    edge_ema: float = 0.6            # weight of the new sample when smoothing lane edges
    # --- LDW / LCW
    ldw_warn_dist_m: float = 0.10    # wheel-to-line distance -> PREPARE
    ldw_cross_dist_m: float = 0.0    # <= this -> CROSSING (wheel on the line)
    ldw_hyst_m: float = 0.05
    tlc_warn_s: float = 0.6          # time-to-lane-crossing -> PREPARE
    tlc_min_speed_mps: float = 0.35
    # a departure warning also needs motion toward the line: a steady offset (lane positioning, or a
    # wrong vehicle width / camera offset) must not warn for seconds on end. 0 disables the check.
    ldw_min_lateral_speed_mps: float = 0.15
    ldw_up_frames: int = 2
    ldw_down_frames: int = 4
    # --- FCW
    ttc_danger_s: float = 1.5
    ttc_caution_s: float = 3.0
    ttc_safe_s: float = 5.0
    headway_danger_s: float = 0.6    # only used when ego speed is supplied
    headway_caution_s: float = 1.2
    inpath_overlap: float = 0.4      # fraction of box base inside the ego corridor
    partial_overlap: float = 0.15
    min_box_w_px: float = 10.0
    ttc_window_s: float = 0.7
    min_ttc_samples: int = 5
    min_closing_rate: float = 0.05   # d ln(scale)/dt below this = not approaching
    track_iou: float = 0.3
    track_max_age_s: float = 0.5
    fcw_up_frames: int = 2
    fcw_down_frames: int = 8
    fcw_lead_lost_frames: int = 3    # vehicle behind a warning gone this long -> drop it, skip fcw_down_frames
    # --- side-conflict fusion
    adj_near_dist_m: float = 20.0
    adj_near_frac: float = 0.5       # used when no camera: box base below this fraction of (horizon..ref)
    default_halfwidth_frac: float = 0.18  # fallback corridor when no lane is available


@dataclass
class Detection:
    box: Tuple[float, float, float, float]   # x1, y1, x2, y2
    cls: str = "car"
    conf: float = 1.0
    track_id: Optional[int] = None


# ----------------------------------------------------------------------------- lane curves
class LaneCurve:
    """x = f(y) fitted to a lane polyline; linear extrapolation outside the observed y-range."""

    def __init__(self, pts, conf: float = 1.0):
        pts = np.asarray(pts, float).reshape(-1, 2)
        pts = pts[np.argsort(pts[:, 1])]
        self.conf = float(conf)
        self.valid = len(pts) >= 2 and (pts[-1, 1] - pts[0, 1]) > 5
        self.pts = pts
        if self.valid:
            self.y_min, self.y_max = float(pts[0, 1]), float(pts[-1, 1])
            deg = 2 if (len(pts) >= 6 and self.y_max - self.y_min > 40) else 1
            self.coef = np.polyfit(pts[:, 1], pts[:, 0], deg)
            self.dcoef = np.polyder(self.coef)

    def x_at(self, y):
        y = np.asarray(y, float)
        yc = np.clip(y, self.y_min, self.y_max)
        return np.polyval(self.coef, yc) + np.polyval(self.dcoef, yc) * (y - yc)


class _FuncCurve:
    def __init__(self, fn: Callable):
        self.fn, self.valid, self.conf = fn, True, 1.0

    def x_at(self, y):
        return self.fn(np.asarray(y, float))


def lanes_from_pipeline(lane_result: dict, crop_origin=(0, 0), min_conf: float = 0.0) -> List[LaneCurve]:
    """Convert BezierLanePredictor output (+ ROI crop origin) into LaneCurve objects in frame coords."""
    ox, oy = crop_origin
    out = []
    for l in lane_result.get("lanes", []):
        if l["confidence"] < min_conf:
            continue
        out.append(LaneCurve(np.asarray(l["points"], float) + [ox, oy], l["confidence"]))
    return out


def detections_from_ultralytics(result, class_names: Optional[Dict[int, str]] = None) -> List[Detection]:
    """Convert one ultralytics `Results` (predict or track) into Detection objects."""
    b = result.boxes
    if b is None or len(b) == 0:
        return []
    names = class_names or result.names
    xyxy, cls, conf = b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
    ids = b.id.cpu().numpy().astype(int) if getattr(b, "id", None) is not None else [None] * len(cls)
    return [Detection(tuple(map(float, bb)), names[c], float(s), None if i is None else int(i))
            for bb, c, s, i in zip(xyxy, cls, conf, ids)]


# ----------------------------------------------------------------------------- helpers
class _Debouncer:
    """Fast to raise, slow to release; keeps a warning state from flickering."""

    def __init__(self, init: str, rank: Dict[str, int], n_up: int, n_down: int):
        self.cur, self.rank, self.n_up, self.n_down = init, rank, n_up, n_down
        self.pend, self.cnt = None, 0

    def reset(self, state: str):
        self.cur, self.pend, self.cnt = state, None, 0

    def update(self, raw: str) -> str:
        if raw == self.cur:
            self.pend, self.cnt = None, 0
            return self.cur
        need = self.n_down if self.rank[raw] < self.rank[self.cur] else self.n_up
        self.cnt = self.cnt + 1 if raw == self.pend else 1
        self.pend = raw
        if self.cnt >= need:
            self.reset(raw)
        return self.cur


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


@dataclass
class _Track:
    id: int
    cls: str
    hist: deque = field(default_factory=lambda: deque(maxlen=64))   # (t, w, h, y_bottom)
    last_t: float = 0.0
    last_box: tuple = (0, 0, 0, 0)
    k_ema: Optional[float] = None


@dataclass
class _LaneState:
    available: bool
    left: object = None
    right: object = None
    meas_l: bool = False
    meas_r: bool = False
    xl: float = 0.0
    xr: float = 0.0
    width_px: float = 0.0
    quality: float = 0.0
    source: str = "none"
    event: Optional[str] = None


@dataclass
class ObjectRisk:
    id: int
    cls: str
    box: tuple
    path_overlap: float
    in_path: bool
    adjacent: Optional[str]
    near: bool
    distance_m: Optional[float]
    closing_mps: Optional[float]
    ttc_s: Optional[float]
    level: str


@dataclass
class RiskFrame:
    frame_idx: int
    t: float
    level: str
    score: float
    fcw: dict
    ldw: dict
    lane: dict
    objects: List[ObjectRisk]
    messages: List[str]
    left_boundary: Optional[np.ndarray] = None    # polylines for drawing
    right_boundary: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {"frame_idx": self.frame_idx, "t": round(self.t, 3), "level": self.level,
                "score": round(self.score, 3), "fcw": self.fcw, "ldw": self.ldw, "lane": self.lane,
                "objects": [o.__dict__ for o in self.objects], "messages": self.messages}


# ----------------------------------------------------------------------------- the assessor
class RiskAssessor:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        W, H = cfg.frame_w, cfg.frame_h
        self.x_ref, self.y_ref = cfg.ego_x_frac * W, cfg.lane_ref_y_frac * H
        cam = cfg.camera
        self.hor = cam.horizon_y if (cam and cam.horizon_y is not None) else 0.4 * H
        if self.hor >= self.y_ref - 20:
            raise ValueError("horizon must be well above lane_ref_y")
        self.reset()

    def reset(self):
        c = self.cfg
        self._n = 0
        self._prev_lane: Optional[_LaneState] = None
        self._lost = 0
        self._width_ema: Optional[float] = None
        self._edges: Optional[Tuple[float, float]] = None
        self._hist: deque = deque(maxlen=6)
        self._ldw_deb = _Debouncer("NORMAL", {"NORMAL": 0, "PREPARE_LEFT": 1, "PREPARE_RIGHT": 1,
                                              "CROSSING_LEFT": 2, "CROSSING_RIGHT": 2},
                                   c.ldw_up_frames, c.ldw_down_frames)
        self._fcw_deb = _Debouncer(SAFE, RANK, c.fcw_up_frames, c.fcw_down_frames)
        self._fcw_trigger: Optional[Tuple[int, str]] = None   # (id, class) of the object that raised FCW
        self._fcw_missing = 0
        self._tracks: Dict[int, _Track] = {}
        self._next_id = 100000          # ids for detections without a tracker id

    # ---- public entry point
    def process(self, lanes: Sequence[LaneCurve], detections: Sequence[Detection], t: Optional[float] = None,
                frame_idx: Optional[int] = None, turn_signal: Optional[str] = None,
                ego_speed_mps: Optional[float] = None) -> RiskFrame:
        frame_idx = self._n if frame_idx is None else frame_idx
        t = frame_idx / self.cfg.fps if t is None else t
        self._n = frame_idx + 1
        ls = self._update_lane(lanes)
        ldw = self._ldw(ls, t, turn_signal)
        crossing_side = ldw["side"] if ldw["state"] == "CROSSING" else None
        detected_lane_count = sum(
            lane.valid and lane.conf >= self.cfg.min_lane_conf for lane in lanes
        )
        include_all_screen = crossing_side is not None and detected_lane_count <= 1
        objs = self._update_objects(
            detections, t, ls, crossing_side=crossing_side,
            include_all_screen=include_all_screen,
        )
        fcw = self._fcw(objs, ego_speed_mps, crossing=bool(crossing_side))
        return self._fuse(frame_idx, t, ls, ldw, fcw, objs)

    # ---- lane stage
    def _pick_ego(self, lanes):
        H = self.cfg.frame_h
        cands = [(l, float(l.x_at(self.y_ref))) for l in lanes
                 if l.valid and l.conf >= self.cfg.min_lane_conf
                 and self.y_ref - l.y_max <= self.cfg.max_extrap_frac * H]
        for _ in range(2):
            left = [c for c in cands if c[1] < self.x_ref]
            right = [c for c in cands if c[1] > self.x_ref]
            L = max(left, key=lambda c: c[1]) if left else None
            R = min(right, key=lambda c: c[1]) if right else None
            if L and R and (R[1] - L[1]) < 0.15 * self.cfg.frame_w:      # duplicate of the same marking
                cands.remove(L if L[0].conf < R[0].conf else R)
                continue
            return L, R
        return None, None

    def _wscale(self, y):
        return (np.asarray(y, float) - self.hor) / (self.y_ref - self.hor)

    def _update_lane(self, lanes) -> _LaneState:
        c = self.cfg
        L, R = self._pick_ego(lanes)
        if L is None and R is None:
            self._lost += 1
            p = self._prev_lane
            if p is not None and p.available and self._lost <= c.lane_hold_frames:
                return _LaneState(True, p.left, p.right, False, False, p.xl, p.xr, p.width_px,
                                  p.quality * 0.9, "held")
            self._edges = None
            return _LaneState(False)
        self._lost = 0
        both = L is not None and R is not None
        if both:
            w = R[1] - L[1]
            self._width_ema = w if self._width_ema is None else 0.8 * self._width_ema + 0.2 * w
            xl, xr = L[1], R[1]
        else:
            w = self._width_ema or 0.55 * c.frame_w
            xl, xr = (L[1], L[1] + w) if L else (R[1] - w, R[1])
        wref = w
        left = L[0] if L else _FuncCurve(lambda y, r=R[0] if R else None: r.x_at(y) - wref * self._wscale(y))
        right = R[0] if R else _FuncCurve(lambda y, l=L[0] if L else None: l.x_at(y) + wref * self._wscale(y))

        event = None
        p = self._prev_lane
        if p is not None and p.available and p.source != "held" and self._edges is not None:
            jumps = ([xl - self._edges[0]] if L else []) + ([xr - self._edges[1]] if R else [])
            j = max(jumps, key=abs)
            if abs(j) > 0.5 * max(self._edges[1] - self._edges[0], 1.0):     # ego lane re-assigned
                side = LEFT if j < 0 else RIGHT                               # edges jump away from the move
                event = (f"LANE_CHANGE_COMPLETED_{side}"
                         if self._ldw_deb.cur.startswith("CROSSING") else "LANE_REASSIGNED")
                self._edges = None
                self._hist.clear()
                self._ldw_deb.reset("NORMAL")
        a = c.edge_ema
        self._edges = (xl, xr) if self._edges is None else (a * xl + (1 - a) * self._edges[0],
                                                           a * xr + (1 - a) * self._edges[1])
        q = (L[0].conf if L else 0) + (R[0].conf if R else 0)
        ls = _LaneState(True, left, right, L is not None, R is not None, self._edges[0], self._edges[1],
                        self._edges[1] - self._edges[0], q / 2.0, "both" if both else ("left_only" if L else "right_only"),
                        event)
        self._prev_lane = ls
        return ls

    def _lane_geometry(self, ls: _LaneState) -> dict:
        if not ls.available:
            return {"available": False}
        yr = self.y_ref
        xc = lambda y: 0.5 * (float(ls.left.x_at(y)) + float(ls.right.x_at(y)))
        slope = (xc(yr + 20) - xc(yr - 20)) / 40.0
        kappa = (xc(yr - 60) - 2 * xc(yr) + xc(yr + 60)) / 3600.0
        return {"available": True, "source": ls.source, "quality": round(ls.quality, 3),
                "left_x": round(ls.xl, 1), "right_x": round(ls.xr, 1),
                "center_x": round(0.5 * (ls.xl + ls.xr), 1), "width_px": round(ls.width_px, 1),
                "heading_deg": round(math.degrees(math.atan(-slope)), 2),     # >0: lane bends right ahead
                "curvature_1_per_px": round(kappa, 6)}

    # ---- LDW / LCW
    def _ldw(self, ls: _LaneState, t: float, signal: Optional[str]) -> dict:
        c = self.cfg
        signal_side = signal.upper() if signal and signal.upper() in (LEFT, RIGHT) else None
        out = {"state": "NORMAL", "side": None, "available": False, "offset_m": None, "left_edge_m": None,
               "right_edge_m": None, "tlc_s": None, "lateral_speed_mps": None, "intentional": False,
               "signal_side": signal_side, "event": ls.event}
        if not ls.available or ls.width_px < 1:
            self._ldw_deb.reset("NORMAL")
            self._hist.clear()
            return out
        s = c.lane_width_m / ls.width_px                          # metres per pixel at the reference row
        half_v = c.vehicle_width_m / 2
        dl = (self.x_ref - ls.xl) * s - half_v if ls.meas_l else math.nan
        dr = (ls.xr - self.x_ref) * s - half_v if ls.meas_r else math.nan
        out.update(available=ls.source != "held", offset_m=round((self.x_ref - 0.5 * (ls.xl + ls.xr)) * s, 3),
                   left_edge_m=None if math.isnan(dl) else round(dl, 3),
                   right_edge_m=None if math.isnan(dr) else round(dr, 3))
        if ls.source == "held":
            return out
        self._hist.append((t, dl, dr))
        vl = vr = 0.0                                               # speed TOWARD each boundary (m/s)
        if len(self._hist) >= 3 and self._hist[-1][0] - self._hist[0][0] >= 0.1:
            ts = np.array([h[0] for h in self._hist])
            for k, name in ((1, "l"), (2, "r")):
                ds = np.array([h[k] for h in self._hist])
                ok = ~np.isnan(ds)
                if ok.sum() >= 3:
                    v = -np.polyfit(ts[ok], ds[ok], 1)[0]
                    vl, vr = (v, vr) if name == "l" else (vl, v)
        cur = self._ldw_deb.cur

        def tlc(d, v):
            if math.isnan(d):
                return math.inf
            return 0.0 if d <= 0 else (d / v if v >= c.tlc_min_speed_mps else math.inf)

        tl, tr = tlc(dl, vl), tlc(dr, vr)
        best, best_key = "NORMAL", (0, 0.0)
        for side, d, tt, v in ((LEFT, dl, tl, vl), (RIGHT, dr, tr, vr)):
            if math.isnan(d) or v < c.ldw_min_lateral_speed_mps:
                continue
            h = c.ldw_hyst_m if cur.endswith(side) else 0.0
            if d <= c.ldw_cross_dist_m + (h if cur.startswith("CROSSING") else 0.0):
                state, key = f"CROSSING_{side}", (2, -d)
            elif d < c.ldw_warn_dist_m + h or tt < c.tlc_warn_s:
                state, key = f"PREPARE_{side}", (1, -min(d, 9.0))
            else:
                continue
            if key > best_key:
                best, best_key = state, key
        state = self._ldw_deb.update(best)
        side = None if state == "NORMAL" else state.split("_")[1]
        ts_ = None if side is None else (tl if side == LEFT else tr)
        out.update(state="CROSSING" if state.startswith("CROSSING") else state, side=side,
                   tlc_s=None if ts_ is None or math.isinf(ts_) else round(ts_, 2),
                   lateral_speed_mps=round(vl if side == LEFT else vr, 3) if side else round(max(vl, vr), 3),
                   intentional=bool(side and signal_side == side))
        return out

    # ---- object stage
    def _assign(self, dets, t) -> List[Tuple[Detection, _Track]]:
        c = self.cfg
        for k in [k for k, tr in self._tracks.items() if t - tr.last_t > c.track_max_age_s]:
            del self._tracks[k]
        pairs, used = [], set()
        for d in dets:                                         # tracker-provided ids first
            if d.track_id is not None:
                tr = self._tracks.setdefault(d.track_id, _Track(d.track_id, d.cls))
                used.add(tr.id)
                pairs.append((d, tr))
        cand = [(_iou(d.box, tr.last_box), i, tr) for i, d in enumerate(dets) if d.track_id is None
                for tr in self._tracks.values() if tr.id >= 100000 and tr.id not in used and tr.cls == d.cls]
        cand.sort(key=lambda x: -x[0])
        matched = set()
        for iou, i, tr in cand:                                # greedy IoU for the rest
            if iou < c.track_iou or i in matched or tr.id in used:
                continue
            matched.add(i)
            used.add(tr.id)
            pairs.append((dets[i], tr))
        for i, d in enumerate(dets):
            if d.track_id is None and i not in matched:
                self._next_id += 1
                tr = self._tracks.setdefault(self._next_id, _Track(self._next_id, d.cls))
                pairs.append((d, tr))
        return pairs

    def _distance(self, w, yb, cls) -> Optional[float]:
        cam = self.cfg.camera
        if cam is None:
            return None
        if yb - self.hor > 15:
            return cam.f_px * cam.height_m / (yb - self.hor)
        return cam.f_px * REAL_WIDTH_M.get(cls, 1.8) / max(w, 1.0)

    def _kinematics(self, tr: _Track):
        c = self.cfg
        h = [x for x in tr.hist if tr.last_t - x[0] <= c.ttc_window_s]
        if len(h) < c.min_ttc_samples or h[-1][0] - h[0][0] < 0.5 * c.ttc_window_s:
            return None, None, None
        t = np.array([x[0] for x in h])
        k = float(np.polyfit(t, np.log([math.sqrt(x[1] * x[2]) for x in h]), 1)[0])
        tr.k_ema = k if tr.k_ema is None else 0.5 * k + 0.5 * tr.k_ema
        ttc = 1.0 / tr.k_ema if tr.k_ema > c.min_closing_rate else math.inf
        dist = self._distance(h[-1][1], h[-1][3], tr.cls)
        closing = None
        if dist is not None:
            ds = [self._distance(x[1], x[3], tr.cls) for x in h]
            closing = float(-np.polyfit(t, ds, 1)[0])
            if closing > 0.3:
                ttc = min(ttc, dist / closing)
        return dist, closing, ttc

    def _corridor(self, ls: _LaneState):
        if ls.available:
            return ls.left, ls.right
        hw = self.cfg.default_halfwidth_frac * self.cfg.frame_w
        return (_FuncCurve(lambda y: self.x_ref - hw * self._wscale(y)),
                _FuncCurve(lambda y: self.x_ref + hw * self._wscale(y)))

    def _update_objects(self, dets, t, ls: _LaneState,
                        crossing_side: Optional[str] = None,
                        include_all_screen: bool = False) -> List[ObjectRisk]:
        c = self.cfg
        lc, rc = self._corridor(ls)
        dets = [d for d in dets if include_all_screen or (
            (d.box[2] - d.box[0]) >= c.min_box_w_px
            and (crossing_side is not None or d.box[3] > self.hor + 5)
        )]
        out = []
        for d, tr in self._assign(dets, t):
            x1, y1, x2, y2 = map(float, d.box)
            tr.hist.append((t, x2 - x1, y2 - y1, y2))
            tr.last_t, tr.last_box, tr.cls = t, d.box, d.cls
            L, R = float(lc.x_at(y2)), float(rc.x_at(y2))
            bw = max(x2 - x1, 1.0)
            ov = max(0.0, min(x2, R) - max(x1, L)) / bw
            lane_w = max(R - L, 1.0)
            ovl = max(0.0, min(x2, L) - max(x1, L - lane_w)) / bw
            ovr = max(0.0, min(x2, R + lane_w) - max(x1, R)) / bw
            adj = (LEFT if ovl >= ovr else RIGHT) if max(ovl, ovr) >= 0.3 and ov < c.inpath_overlap else None
            dist, closing, ttc = self._kinematics(tr)
            near = (dist < c.adj_near_dist_m) if dist is not None else \
                   (y2 > self.hor + c.adj_near_frac * (self.y_ref - self.hor))
            in_path = ov >= c.inpath_overlap
            center_x = 0.5 * (x1 + x2)
            on_crossing_side = (
                (crossing_side == LEFT and center_x < c.frame_w / 2)
                or (crossing_side == RIGHT and center_x >= c.frame_w / 2)
            )
            if not include_all_screen and crossing_side is not None and not in_path and not on_crossing_side:
                continue
            if crossing_side is None and not in_path and not (adj is not None and near):
                continue
            out.append(ObjectRisk(tr.id, d.cls, tuple(round(v, 1) for v in d.box), round(ov, 3),
                                  bool(in_path), adj, bool(near),
                                  None if dist is None else round(dist, 2),
                                  None if closing is None else round(closing, 2),
                                  None if ttc is None or math.isinf(ttc) else round(ttc, 2), SAFE))
        return out

    # ---- FCW
    def _fcw(self, objs: List[ObjectRisk], ego_speed: Optional[float], crossing: bool = False) -> dict:
        c = self.cfg
        for o in objs:
            hw = o.distance_m / ego_speed if (ego_speed and ego_speed > 1.0 and o.distance_m) else math.inf
            ttc = o.ttc_s if o.ttc_s is not None else math.inf
            if o.in_path or crossing:
                if ttc < c.ttc_danger_s or hw < c.headway_danger_s:
                    o.level = DANGER
                elif ttc < c.ttc_caution_s or hw < c.headway_caution_s:
                    o.level = CAUTION
                elif crossing and o.near:
                    o.level = CAUTION
            elif o.path_overlap >= c.partial_overlap and ttc < c.ttc_danger_s:
                o.level = CAUTION                                  # possible cut-in
        raw = max((o.level for o in objs), key=RANK.get, default=SAFE)
        if raw != SAFE:
            trig = max((o for o in objs if o.level != SAFE),
                       key=lambda o: (RANK[o.level], -(o.ttc_s if o.ttc_s is not None else math.inf)))
            self._fcw_trigger, self._fcw_missing = (trig.id, trig.cls), 0
        elif self._fcw_deb.cur != SAFE and self._fcw_trigger is not None:
            # the slow release (fcw_down_frames) is for a vehicle that is still there but jitters below
            # the threshold; once that vehicle is no longer tracked there is nothing left to warn about
            if any(o.id == self._fcw_trigger[0] for o in objs):
                self._fcw_missing = 0
            else:
                self._fcw_missing += 1
                if self._fcw_missing >= c.fcw_lead_lost_frames:
                    self._fcw_deb.reset(SAFE)
        state = self._fcw_deb.update(raw)
        if state == SAFE:
            self._fcw_trigger = None
        rel = [o for o in objs if o.in_path or o.level != SAFE]
        lead = min(rel, key=lambda o: (o.ttc_s if o.ttc_s is not None else math.inf, -o.box[3]), default=None)
        if state != SAFE and lead is None and self._fcw_trigger is not None:
            # still releasing: report the vehicle that raised the warning, if it is still tracked
            lead = next((o for o in objs if o.id == self._fcw_trigger[0]), None)
        lead_lost = state != SAFE and lead is None and self._fcw_trigger is not None
        lead_id, lead_cls = (self._fcw_trigger if lead_lost else
                             ((lead.id, lead.cls) if lead else (None, None)))
        return {"state": state, "lead_id": lead_id, "lead_class": lead_cls, "lead_lost": lead_lost,
                "ttc_s": lead.ttc_s if lead else None, "distance_m": lead.distance_m if lead else None,
                "closing_mps": lead.closing_mps if lead else None,
                "in_path_ids": [o.id for o in objs if o.in_path]}

    # ---- fusion
    def _fuse(self, idx, t, ls, ldw, fcw, objs) -> RiskFrame:
        c = self.cfg
        msgs: List[str] = []
        level = fcw["state"]
        if fcw["state"] != SAFE:
            ttc = ("track lost" if fcw.get("lead_lost") else
                   f"TTC {fcw['ttc_s']:.1f}s" if fcw["ttc_s"] is not None else "closing")
            msgs.append(f"FORWARD COLLISION {fcw['state']}: {fcw['lead_class']} #{fcw['lead_id']} ({ttc})")
        ldw_level = SAFE
        if ldw["state"] != "NORMAL":
            side = ldw["side"]
            ldw_level = CAUTION
            label = "PREPARE TO " + side if ldw["state"] == "PREPARE" else f"CROSSING {side} LINE"
            msgs.append(f"{'LANE CHANGE' if ldw['intentional'] else 'LANE DEPARTURE'}: {label}")
        signal_side = ldw.get("signal_side")
        if signal_side:
            conflicts = [o for o in objs if o.adjacent == signal_side and o.near and not o.in_path]
            if conflicts:
                ldw_level = DANGER
                msgs.append(
                    f"LANE CHANGE CONFLICT {signal_side}: "
                    f"{conflicts[0].cls} #{conflicts[0].id} in adjacent lane"
                )
        if ldw["event"]:
            msgs.append(ldw["event"])
        if level == SAFE or RANK[ldw_level] > RANK[level]:
            level = ldw_level if RANK[ldw_level] > RANK[level] else level
        # continuous 0..1 score
        in_ttc = [o.ttc_s for o in objs if o.in_path and o.ttc_s is not None]
        f_score = 0.0 if not in_ttc else float(np.clip((c.ttc_safe_s - min(in_ttc)) / (c.ttc_safe_s - c.ttc_danger_s), 0, 1))
        l_score = 0.0
        if ldw["available"]:
            ds = [d for d in (ldw["left_edge_m"], ldw["right_edge_m"]) if d is not None]
            if ds:
                l_score = float(np.clip(1.0 - min(ds) / 1.0, 0, 1))
            if ldw["tlc_s"] is not None:
                l_score = max(l_score, float(np.clip(1.0 - ldw["tlc_s"] / 2.0, 0, 1)))
            if ldw["intentional"]:
                l_score *= 0.5
        score = 1 - (1 - f_score) * (1 - l_score)
        lb = rb = None
        if ls.available:
            ys = np.linspace(self.hor + 0.25 * (self.y_ref - self.hor), self.cfg.frame_h - 1, 24)
            lb = np.stack([ls.left.x_at(ys), ys], 1)
            rb = np.stack([ls.right.x_at(ys), ys], 1)
        return RiskFrame(idx, t, level, score, fcw, ldw, self._lane_geometry(ls), objs, msgs, lb, rb)


# ----------------------------------------------------------------------------- drawing
_COL = {SAFE: (80, 200, 80), CAUTION: (0, 200, 255), DANGER: (0, 0, 255)}


def draw_risk_overlay(img, risk: RiskFrame):
    """Draw corridor, coloured boxes and a status banner on a BGR image (in place copy returned)."""
    import cv2
    out = img.copy()
    if risk.left_boundary is not None:
        poly = np.vstack([risk.left_boundary, risk.right_boundary[::-1]]).astype(np.int32)
        lay = out.copy()
        cv2.fillPoly(lay, [poly], _COL[risk.ldw and (DANGER if risk.ldw["state"] == "CROSSING" else
                                                      CAUTION if risk.ldw["state"] != "NORMAL" else SAFE)])
        out = cv2.addWeighted(lay, 0.25, out, 0.75, 0)
    for o in risk.objects:
        x1, y1, x2, y2 = map(int, o.box)
        col = _COL[o.level] if (o.in_path or o.level != SAFE) else (200, 200, 200)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        tag = f"{o.cls}#{o.id % 1000}" + (f" {o.distance_m:.0f}m" if o.distance_m else "") + \
              (f" TTC{o.ttc_s:.1f}" if o.ttc_s else "")
        cv2.putText(out, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 62), (30, 30, 30), -1)
    cv2.putText(out, f"RISK {risk.level}  ({risk.score:.2f})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                _COL[risk.level], 2, cv2.LINE_AA)
    l = risk.ldw
    off = f"{l['offset_m']:+.2f}m" if l["offset_m"] is not None else "n/a"
    cv2.putText(out, f"FCW {risk.fcw['state']} | LDW {l['state']}{'-' + l['side'] if l['side'] else ''} | offset {off}",
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for i, m in enumerate(risk.messages[:3]):
        cv2.putText(out, m, (10, 84 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _COL[risk.level], 1, cv2.LINE_AA)
    return out
