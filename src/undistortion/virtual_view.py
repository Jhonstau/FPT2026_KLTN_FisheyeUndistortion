"""
Virtual camera views for the frozen lane and object detectors (nothing is retrained).

A fisheye camera is often tilted: the street video looks about 31 degrees up, the highway clip about 39 degrees
down. A plain undistortion keeps that aim, so the road ends up at the edge of the picture (or is cut away by a fixed
top crop) and the detectors see sky, asphalt or the dashboard. Here the camera is re-aimed instead:

  1. Driving direction, once per video: while the car moves forward, image points stream away from the point the
     car is heading to (the focus of expansion). Optical flow between frame pairs, turned into lens rays with the
     predicted Kannala-Brandt lens, gives that point; the median over many pairs ignores turns.
  2. Each detector gets a rectilinear view whose optical axis is that direction, rendered straight at the shape it
     was trained on: lanes 800 x 288 (CULane-like, horizon at 40% of the height), objects 16:9 (BDD100K-like,
     horizon at 45%). One cv2.remap per view per frame, from the full original frame.

Both views share the optical axis and differ only in focal length and principal point, so a point moves from one
view to the other with a scale and an offset (lane_points_to_object).
"""

import cv2
import numpy as np

THETA_CAP = 1.9          # rad; rays past this (about 109 degrees off the lens axis) are left black


def _kb_radius(theta, k, f):
    t2 = theta * theta
    return f * theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def _theta_max(k, f):
    """Largest angle where the lens radius still grows (past it the polynomial folds back)."""
    th = np.linspace(1e-4, THETA_CAP, 4000)
    rising = np.cumprod(np.r_[True, np.diff(_kb_radius(th, k, f)) > 0]).astype(bool)
    return float(th[rising][-1])


def _read_at(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, frame = cap.read()
    return frame if ok else None


def _foe_one_pair(a, b, K, D, nmax, tol, min_in, rng):
    """Focus of expansion of one frame pair in normalised pinhole coordinates (x/z, y/z), or None."""
    g1, g2 = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    p1 = cv2.goodFeaturesToTrack(g1, 600, 0.01, 8)
    if p1 is None:
        return None
    p2, st, _ = cv2.calcOpticalFlowPyrLK(g1, g2, p1, None, winSize=(21, 21), maxLevel=3)
    moving = (st.ravel() == 1) & (np.linalg.norm((p2 - p1).reshape(-1, 2), axis=1) > 1.5)   # drops dashboard
    if moving.sum() < 30:
        return None
    n1 = cv2.fisheye.undistortPoints(p1[moving].reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
    n2 = cv2.fisheye.undistortPoints(p2[moving].reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
    keep = (np.linalg.norm(n1, axis=1) < nmax) & (np.linalg.norm(n2, axis=1) < nmax)
    n1, d = n1[keep], (n2 - n1)[keep]
    if len(n1) < 30:
        return None
    # each flow vector is a line through n1 along d; the FOE lies on all of them (RANSAC, then least squares)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1) / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    c = (nrm * n1).sum(1)
    best, best_n = None, 0
    for _ in range(300):
        i, j = rng.choice(len(n1), 2, replace=False)
        A = nrm[[i, j]]
        if abs(np.linalg.det(A)) < 1e-3:
            continue
        F = np.linalg.solve(A, c[[i, j]])
        inl = (np.abs(nrm @ F - c) < tol) & (((n1 - F) * d).sum(1) > 0)       # on the line AND moving away
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None or best_n < min_in:
        return None
    return np.linalg.lstsq(nrm[best], c[best], rcond=None)[0]


def heading_from_pairs(frame_pairs, params, seed: int = 0):
    """Driving direction of a fixed camera as a unit ray in camera coordinates (x right, y down, z forward).

    frame_pairs: list of (frame, a few frames later) while driving. params: [k1, k2, k3, k4, fx, fy, cx, cy] in
    pixels of those frames. Returns (ray, pairs_used); pairs_used == 0 means no forward motion was found and the
    ray is the lens axis.
    """
    k, f = np.asarray(params[:4], float), (params[4] + params[5]) / 2.0
    K = np.array([[f, 0, params[6]], [0, f, params[7]], [0, 0, 1.0]])
    D = k.reshape(4, 1)
    pairs = [(a, b) for a, b in frame_pairs if a is not None and b is not None]
    rng = np.random.default_rng(seed)
    foes = []
    # strict first; if a lens with a wide view leaves too few rays, accept more of the image
    for nmax, tol, min_in in ((2.5, 0.01, 20), (5.0, 0.03, 10)):
        foes = [F for F in (_foe_one_pair(a, b, K, D, nmax, tol, min_in, rng) for a, b in pairs) if F is not None]
        if foes:
            break
    if not foes:
        return np.array([0.0, 0.0, 1.0]), 0
    F = np.median(np.array(foes), 0)
    ray = np.array([F[0], F[1], 1.0])
    return ray / np.linalg.norm(ray), len(foes)


def estimate_heading(cap, params, pairs: int = 60, gap: int = 3, seed: int = 0):
    """heading_from_pairs on `pairs` frame pairs spread over a video file; the capture position is restored."""
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_total <= gap + 1:
        return np.array([0.0, 0.0, 1.0]), 0
    pos0 = cap.get(cv2.CAP_PROP_POS_FRAMES)
    frame_pairs = []
    for t in np.linspace(n_total * 0.05, n_total * 0.95 - gap, pairs).astype(int):
        a = _read_at(cap, t)                       # one seek per pair: seeking decodes from a keyframe
        for _ in range(gap - 1):
            cap.grab()
        ok, b = cap.read()
        frame_pairs.append((a, b if ok else None))
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos0)
    return heading_from_pairs(frame_pairs, params, seed=seed)


def _rotation_to(ray):
    """Rows = virtual camera axes in camera coordinates; optical axis = ray, x axis kept horizontal (no roll)."""
    z = ray / np.linalg.norm(ray)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


class VirtualViews:
    """Lane and object views of one fixed fisheye camera, aimed along the driving direction."""

    def __init__(self, params, heading, lane_size=(800, 288), lane_hfov: float = 80.0, lane_horizon: float = 0.40,
                 object_size=(1280, 720), object_hfov: float = 100.0, object_horizon: float = 0.45):
        """params: [k1..k4, fx, fy, cx, cy] in pixels of the frames that will be passed in (the full frame).
        heading: unit ray of the driving direction (estimate_heading). Sizes are (width, height); hfov in degrees;
        horizon = height fraction where the driving direction lands."""
        self.params = [float(v) for v in params]
        self.heading = np.asarray(heading, float)
        self.yaw_deg = float(np.degrees(np.arctan2(self.heading[0], self.heading[2])))
        self.pitch_deg = float(np.degrees(np.arcsin(np.clip(self.heading[1], -1, 1))))   # + = camera aimed up
        self._M = _rotation_to(self.heading)
        k, f = np.asarray(self.params[:4]), (self.params[4] + self.params[5]) / 2.0
        th_max = _theta_max(k, f)
        self.lane = self._view(lane_size, lane_hfov, lane_horizon, k, f, th_max)
        self.object = self._view(object_size, object_hfov, object_horizon, k, f, th_max)
        self.lane_size, self.object_size = tuple(lane_size), tuple(object_size)
        self.object_focal, self.object_horizon_y = self.object["f"], self.object["cy"]

    def _view(self, size, hfov, horizon, k, f, th_max):
        W, H = size
        fv = (W / 2.0) / np.tan(np.radians(hfov) / 2.0)
        cxv, cyv = W / 2.0, horizon * H
        u, v = np.meshgrid(np.arange(W) + 0.5 - cxv, np.arange(H) + 0.5 - cyv)
        rays = np.stack([u / fv, v / fv, np.ones_like(u)], -1) @ self._M          # into camera coordinates
        x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
        rho = np.hypot(x, y)
        th = np.arctan2(rho, z)
        r = _kb_radius(th, k, f)
        s = np.where(rho > 1e-9, r / np.maximum(rho, 1e-9), f / np.maximum(z, 1e-9))
        mx = (self.params[6] + s * x).astype(np.float32)
        my = (self.params[7] + s * y).astype(np.float32)
        mx[th > th_max], my[th > th_max] = -1.0, -1.0                              # outside the lens -> black
        m1, m2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
        return {"maps": (m1, m2), "f": fv, "cx": cxv, "cy": cyv}

    def _render(self, frame, view):
        return cv2.remap(frame, *view["maps"], interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def lane_view(self, frame):
        return self._render(frame, self.lane)

    def object_view(self, frame):
        return self._render(frame, self.object)

    def lane_points_to_object(self, pts):
        """(N, 2) lane-view pixels -> object-view pixels (same optical axis: scale + offset)."""
        a, b = self.lane, self.object
        s = b["f"] / a["f"]
        pts = np.asarray(pts, np.float64)
        return np.stack([b["cx"] + (pts[..., 0] - a["cx"]) * s, b["cy"] + (pts[..., 1] - a["cy"]) * s], -1)

    def describe(self) -> str:
        return (f"virtual views: heading yaw {self.yaw_deg:+.1f} deg, pitch {self.pitch_deg:+.1f} deg "
                f"(+ = camera aimed up); lanes {self.lane_size[0]}x{self.lane_size[1]}, "
                f"objects {self.object_size[0]}x{self.object_size[1]}")
