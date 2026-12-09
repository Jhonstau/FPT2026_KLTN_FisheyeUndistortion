"""This is the real-camera lens check. It calibrates a real fisheye camera with a checkerboard (OpenCV fisheye,
Kannala-Brandt model) and scores every lens model's prediction against that calibration: grid distance at the
640 x 640 frame, reprojection error of a pose-only fit on the board views (intrinsics fixed) and straightness of
the board lines after undistortion.

To use it, run the three steps in order:
    python src/undistortion/real_camera_calibration.py capture --url <stream URL> [--board 9x6] [--screen]
    python src/undistortion/real_camera_calibration.py calibrate --session <session folder>
    python src/undistortion/real_camera_calibration.py compare --session <session folder> [--models OurModel TinyCNN]
capture opens a live preview and saves board views automatically when the board is still and in a new pose
(keys: A auto on/off, SPACE save view, S save scene, P save photo, Q twice quit). --screen shows the board full
screen on this computer and you move the camera instead. Aim for 25-40 views, near the centre and the rim, tilted.
The stream URL can also come from the environment variable CAMERA_URL; it is never printed or saved.
You will expect the input of a square fisheye stream (raw frame), and the output of a session folder in
outputs/real_camera/ with views/, scenes/, calibration.json, compare.json, compare.csv and figures/.
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from undistortion.lens_estimator import (LABEL_COLS, LABELS, MODELS, ROOT, LensEstimator,  # noqa: E402
                                         checkpoint_path)

OUT = ROOT / "outputs" / "real_camera"
SIZE = 640                                      # the models' frame
DISPLAY = 900                                   # preview side (pixels)
DET_SIDE = 1160                                 # board detection side; corners refined at full size
SB_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)


def public(url):
    return re.sub(r"(?<=://)[^/@]*@", "", str(url))


def camera_url(arg):
    url = arg or os.environ.get("CAMERA_URL")
    if not url:
        sys.exit("no camera URL: pass --url or set CAMERA_URL")
    return url


def parse_board(s):
    c, r = (int(v) for v in s.lower().split("x"))
    return (c, r)


def object_points(board, square):
    c, r = board
    g = np.zeros((c * r, 3), np.float64)
    g[:, :2] = np.mgrid[0:c, 0:r].T.reshape(-1, 2) * square
    return g


def detect(img, board, det_side=DET_SIDE):
    """Board corners (N, 2) at full resolution, or None."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = min(1.0, det_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    ok, c = cv2.findChessboardCorners(small, board, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        ok, c = cv2.findChessboardCornersSB(small, board, SB_FLAGS)
    if not ok:
        return None
    c = (c.reshape(-1, 2) / s).astype(np.float32)
    w = max(5, int(round(3 / s)))
    c = cv2.cornerSubPix(gray, c.reshape(-1, 1, 2), (w, w), (-1, -1), SUBPIX)
    return c.reshape(-1, 2).astype(np.float64)


# ============================================================================================ capture
class Stream:
    """Newest frame of the stream, decoded on one thread."""

    PARAMS = [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]

    def __init__(self, url):
        self.url = url
        self.cap = None
        for _ in range(3):
            self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, self.PARAMS)
            if self.cap.isOpened():
                break
            time.sleep(2)
        if not self.cap.isOpened():
            sys.exit(f"could not open {public(url)}")
        self.frame, self.n, self.stop, self.status = None, 0, False, "live"
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        fails = 0
        while not self.stop:
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                if fails >= 2:
                    self.status = "reconnecting..."
                    print("stream lost, reconnecting", flush=True)
                    self.cap.release()
                    self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, self.PARAMS)
                    fails = 0
                time.sleep(0.05)
                continue
            fails, self.status = 0, "live"
            with self.lock:
                self.frame, self.n = f, self.n + 1

    def latest(self):
        with self.lock:
            return (None if self.frame is None else self.frame.copy()), self.n


def pose_desc(c, side):
    """Board centre, size and in-plane angle, normalised by the frame side."""
    ctr = c.mean(0) / side
    size = math.sqrt(cv2.contourArea(cv2.convexHull(c.astype(np.float32)))) / side
    d = c[-1] - c[0]
    return np.array([ctr[0], ctr[1], size, math.atan2(d[1], d[0]) / math.pi])


BOARD_CANDIDATES = sorted({(7, 7), (12, 9), (11, 8), (10, 7), (9, 7), (10, 6), (9, 6), (11, 7), (8, 6), (8, 5),
                           (7, 6), (7, 5), (7, 4), (6, 5), (6, 4), (5, 4), (5, 3), (4, 3)}, key=lambda b: -b[0] * b[1])


def capture(a):
    sess = Path(a.session) if a.session else OUT / time.strftime("session_%Y%m%d_%H%M")
    old = json.load(open(sess / "session.json")) if (sess / "session.json").exists() else {}
    bd = {"size": tuple(old["board"]) if old.get("board") else (None if a.board == "auto" else parse_board(a.board))}
    if a.screen and bd["size"] is None:
        sys.exit("screen mode draws the board, so it needs --board (e.g. --board 9x6)")
    for sub in ("views", "scenes", "figures/capture"):
        (sess / sub).mkdir(parents=True, exist_ok=True)
    url = camera_url(a.url)
    print(f"camera {public(url)} | board {bd['size'] or 'auto (hold the whole board in view)'} | session {sess}")
    st = Stream(url)
    t0 = time.time()
    while st.latest()[0] is None:
        if time.time() - t0 > 15:
            sys.exit("no frame from the camera in 15 s")
        time.sleep(0.1)
    frame, _ = st.latest()
    H, W = frame.shape[:2]

    def write_session():
        json.dump({"board": list(bd["size"]) if bd["size"] else None, "square_mm": a.square, "image_size": [W, H],
                   "camera": public(url), "started": old.get("started", time.strftime("%Y-%m-%d %H:%M:%S")),
                   "target": "screen" if a.screen else old.get("target", "printed board")},
                  open(sess / "session.json", "w"), indent=2)
    write_session()

    saved, coverage = [], []                     # pose descriptors and corners of the saved views
    for v in sorted(sess.glob("views/view_*.jpg")):
        j = v.with_suffix(".json")
        if j.exists():
            c = np.array(json.load(open(j))["corners"])
            saved.append(pose_desc(c, W))
            coverage.append(c)
    n_scene = len(list(sess.glob("scenes/scene_*.jpg")))
    det = {"c": None, "n": -1, "prev": None, "still": 0}
    last_save, msg, msg_t = 0.0, "", 0.0

    def detector():
        while not st.stop:
            f, n = st.latest()
            if f is None or n == det["n"]:
                time.sleep(0.01)
                continue
            if bd["size"] is None:
                for b in BOARD_CANDIDATES:
                    if detect(f, b, det_side=800) is not None:
                        bd["size"] = b
                        write_session()
                        print(f"board detected: {b[0]}x{b[1]} inner corners", flush=True)
                        break
                if bd["size"] is None:
                    det.update(c=None, n=n, f=f, prev=None, still=0)
                    continue
            c = detect(f, bd["size"])
            moved = 1e9 if c is None or det["prev"] is None else float(np.abs(c - det["prev"]).max())
            det.update(c=c, n=n, f=f, prev=c, still=(det["still"] + 1 if moved < a.still_px else 0))
    threading.Thread(target=detector, daemon=True).start()

    def save_view(f, c, how):
        nonlocal last_save, msg, msg_t
        k = len(saved)
        p = sess / "views" / f"view_{k:03d}.jpg"
        cv2.imwrite(str(p), f, [cv2.IMWRITE_JPEG_QUALITY, 98])
        json.dump({"corners": c.tolist(), "how": how, "time": time.strftime("%H:%M:%S")},
                  open(p.with_suffix(".json"), "w"))
        ov = f.copy()
        cv2.drawChessboardCorners(ov, bd["size"], c.reshape(-1, 1, 2).astype(np.float32), True)
        cv2.imwrite(str(sess / "figures" / "capture" / f"view_{k:03d}_corners.jpg"),
                    cv2.resize(ov, (1200, int(1200 * H / W)), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved.append(pose_desc(c, W))
        coverage.append(c)
        last_save, msg, msg_t = time.time(), f"saved view {k} ({how})", time.time()
        print(msg, flush=True)

    s = DISPLAY / max(W, H)
    import tkinter as tk                         # Tkinter window: works with headless OpenCV builds
    from PIL import Image, ImageTk
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:                        # noqa: BLE001
            pass
    root = tk.Tk()
    root.title("fisheye calibration   [A auto | SPACE view | S scene | P photo | Q quit]")
    if a.screen:
        root.attributes("-fullscreen", True)
        root.configure(bg="white")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        panel = 300
        sq = int(min((sw - panel) / (bd["size"][0] + 3), sh / (bd["size"][1] + 3)))
        nc, nr = bd["size"][0] + 1, bd["size"][1] + 1
        pat = np.full((sh, sw - panel), 255, np.uint8)
        x0, y0 = (sw - panel - nc * sq) // 2, (sh - nr * sq) // 2
        for i in range(nr):
            for j in range(nc):
                if (i + j) % 2 == 0:
                    pat[y0 + i * sq:y0 + (i + 1) * sq, x0 + j * sq:x0 + (j + 1) * sq] = 0
        cv2.imwrite(str(sess / "figures" / "screen_pattern.png"), pat)
        pat_im = ImageTk.PhotoImage(Image.fromarray(pat))
        tk.Label(root, image=pat_im, bd=0, bg="white").place(x=0, y=0)
        side = tk.Frame(root, bg="white", width=panel, height=sh)
        side.place(x=sw - panel, y=0)
        status = tk.Label(side, bg="white", fg="black", font=("Segoe UI", 13), justify="left", anchor="nw",
                          wraplength=panel - 20)
        status.place(x=10, y=10)
        covl = tk.Label(side, bg="white", bd=0)
        covl.place(x=10, y=250)
        label = tk.Label(root)
    else:
        label = tk.Label(root)
        label.pack()
    keys = []
    root.bind("<Key>", lambda e: keys.append(e.keysym.lower()))
    root.protocol("WM_DELETE_WINDOW", lambda: keys.append("q"))
    state = {"auto": True, "quit_t": 0.0, "n_saved": len(saved), "flash": 0.0}

    def tick():
        nonlocal msg, msg_t, n_scene
        f, _ = st.latest()
        c, still, fdet = det["c"], det["still"], det.get("f")
        disp = cv2.resize(f, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
        for cc in coverage:
            for x, y in (cc * s).astype(int):
                cv2.circle(disp, (x, y), 2, (0, 200, 255), -1)
        if c is not None:
            cv2.drawChessboardCorners(disp, bd["size"], (c * s).reshape(-1, 1, 2).astype(np.float32), True)
            if state["auto"] and still >= a.still_frames and time.time() - last_save > a.min_gap:
                d = pose_desc(c, W)
                if not saved or (np.abs(np.array(saved) - d) @ np.array([1, 1, 1.5, 0.5])).min() > a.novelty:
                    save_view(fdet, c, "auto")
        board_txt = f"board {bd['size'][0]}x{bd['size'][1]}: " if bd["size"] else "board size: searching... "
        txt = [f"views {len(saved)}  scenes {n_scene}  auto {'ON' if state['auto'] else 'off'}  stream {st.status}",
               board_txt + ("FOUND" + (" (still)" if still >= a.still_frames else "") if c is not None else "not found")]
        if time.time() - msg_t < 2.5:
            txt.append(msg)
        for i, t in enumerate(txt):
            cv2.putText(disp, t, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(disp, t, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        if a.screen:
            if len(saved) > state["n_saved"]:
                state["n_saved"], state["flash"] = len(saved), time.time()
                root.bell()
            bg = "#7CFC7C" if time.time() - state["flash"] < 0.4 else "white"
            side.configure(bg=bg)
            status.configure(bg=bg, text="\n".join(txt) + "\n\nmove the CAMERA: put the board near every edge of "
                                                          "the circle\nQ twice = quit")
            cm = np.full((280, 280, 3), 255, np.uint8)
            cv2.circle(cm, (140, 140), 138, (160, 160, 160), 1)
            for cc in coverage:
                for x, y in (cc * 280 / W).astype(int):
                    cv2.circle(cm, (x, y), 1, (0, 140, 255), -1)
            if c is not None:
                for x, y in (c * 280 / W).astype(int):
                    cv2.circle(cm, (x, y), 2, (0, 170, 0), -1)
            ci = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(cm, cv2.COLOR_BGR2RGB)))
            covl.configure(image=ci)
            covl.image = ci
        else:
            im = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
            label.configure(image=im)
            label.image = im
        while keys:
            k = keys.pop(0)
            if k == "q":
                if time.time() - state["quit_t"] < 2.0:
                    root.destroy()
                    return
                state["quit_t"] = time.time()
                msg, msg_t = "press Q again to quit", time.time()
            if k == "a":
                state["auto"] = not state["auto"]
            if k == "space" and c is not None:
                save_view(fdet, c, "manual")
            if k == "s":
                cv2.imwrite(str(sess / "scenes" / f"scene_{n_scene:03d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 98])
                msg, msg_t = f"saved scene {n_scene}", time.time()
                print(msg, flush=True)
                n_scene += 1
            if k == "p":
                p = sess / "figures" / "capture" / f"preview_{time.strftime('%H%M%S')}.jpg"
                cv2.imwrite(str(p), disp, [cv2.IMWRITE_JPEG_QUALITY, 92])
                msg, msg_t = f"photo {p.name}", time.time()
                print(msg, flush=True)
        root.after(30, tick)

    root.after(30, tick)
    root.mainloop()
    st.stop = True
    if coverage:
        coverage_figure(coverage, W, H, sess / "figures" / "coverage.png")
    print(f"done: {len(saved)} views, {n_scene} scenes in {sess}")


# ============================================================================================ calibrate
def coverage_figure(coverage, W, H, out, bg=None):
    img = (bg.copy() // 3) if bg is not None else np.full((H, W, 3), 245, np.uint8)
    r = max(3, W // 400)
    for i, cc in enumerate(coverage):
        col = tuple(int(v) for v in cv2.applyColorMap(np.uint8([[int(255 * i / max(1, len(coverage) - 1))]]),
                                                     cv2.COLORMAP_TURBO)[0, 0])
        for x, y in cc.astype(int):
            cv2.circle(img, (x, y), r, col, -1)
    cv2.imwrite(str(out), cv2.resize(img, (1200, int(1200 * H / W)), interpolation=cv2.INTER_AREA))


def load_views(sess, board, redetect=False):
    names, img_pts = [], []
    for p in sorted(sess.glob("views/view_*.jpg")):
        j = p.with_suffix(".json")
        c = np.array(json.load(open(j))["corners"]) if j.exists() and not redetect else detect(cv2.imread(str(p)), board)
        if c is not None and len(c) == board[0] * board[1]:
            names.append(p.name)
            img_pts.append(c)
    return names, img_pts


CRIT = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-10)
BASE_FLAGS = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_CHECK_COND | cv2.fisheye.CALIB_FIX_SKEW \
    | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS


def _calib(obj, pts, size, K, D, flags, crit=CRIT):
    return cv2.fisheye.calibrate([obj.reshape(-1, 1, 3) for _ in pts], [p.reshape(-1, 1, 2) for p in pts], size,
                                 K.copy(), D.copy(), flags=flags, criteria=crit)


def _starts(obj, pts, size, K, D):
    """True if OpenCV's initial pose works for this view from the lens (K, D)."""
    try:
        _calib(obj, [pts], size, K, D, cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
               | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS, (cv2.TERM_CRITERIA_COUNT, 1, 0))
        return True
    except cv2.error:
        return False


def _fit(obj, img_pts, idx, size, K, D, flags, dropped):
    """Calibrate on views idx, dropping ill-conditioned views until it runs."""
    idx = list(idx)
    while len(idx) >= 4:
        try:
            rms, K2, D2, rv, tv = _calib(obj, [img_pts[i] for i in idx], size, K, D, flags)
            return rms, K2, D2, rv, tv, idx
        except cv2.error as e:
            m = re.search(r"input array (\d+)", str(e))
            if m:
                dropped.append(idx.pop(int(m.group(1))))
                continue
            if "InitExtrinsics" not in str(e):
                raise
            bad = [i for i in idx if not _starts(obj, img_pts[i], size, K, D)]
            if not bad:
                raise
            for i in bad:
                idx.remove(i)
                dropped.append(i)
    raise RuntimeError("fewer than 4 usable views: add views with the board nearer the image centre")


def fisheye_calibrate(obj, img_pts, size, fix_centre=False):
    """Two passes: views that start cleanly from an equidistant guess, then all views from that lens."""
    W, H = size
    K0 = np.array([[W / math.pi, 0, W / 2], [0, W / math.pi, H / 2], [0, 0, 1]], np.float64)
    D0 = np.zeros((4, 1))
    first = [i for i in range(len(img_pts)) if _starts(obj, img_pts[i], size, K0, D0)]
    _, K, D, *_ = _fit(obj, img_pts, first, size, K0, D0, BASE_FLAGS, [])
    flags = BASE_FLAGS
    if fix_centre:
        K = K.copy()
        K[0, 2], K[1, 2] = W / 2, H / 2
        flags |= cv2.fisheye.CALIB_FIX_PRINCIPAL_POINT
    dropped = []
    rms, K, D, rv, tv, idx = _fit(obj, img_pts, range(len(img_pts)), size, K, D, flags, dropped)
    return rms, K, D, rv, tv, idx, dropped


def per_view_rms(obj, img_pts, idx, K, D, rv, tv):
    out = []
    for j, i in enumerate(idx):
        p, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv[j], tv[j], K, D)
        out.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - img_pts[i]) ** 2, 1)))))
    return out


def params640(K, D, W):
    s = SIZE / W
    return [float(D[0, 0]), float(D[1, 0]), float(D[2, 0]), float(D[3, 0]),
            float(K[0, 0] * s), float(K[1, 1] * s), float(K[0, 2] * s), float(K[1, 2] * s)]


def halves(c, board, axis):
    """The two flat halves of a board folded along its middle corner column ('col') or row ('row')."""
    cc, rr = board
    g = np.asarray(c).reshape(rr, cc, 2)
    if axis == "col":
        m = cc // 2
        return [g[:, :m + 1].reshape(-1, 2), g[:, m:].reshape(-1, 2)]
    m = rr // 2
    return [g[:m + 1].transpose(1, 0, 2).reshape(-1, 2), g[m:].transpose(1, 0, 2).reshape(-1, 2)]


def half_board(board):
    return (board[0] // 2 + 1, board[1])


def fold_axis(c, board, square, K, D):
    """The fold line: the split whose two halves are flattest (homography fit after undistortion)."""
    obj_h = object_points(half_board(board), square)[:, :2]
    res = {}
    for axis in ("col", "row"):
        tot = 0.0
        for h in halves(c, board, axis):
            u = cv2.fisheye.undistortPoints(h.reshape(-1, 1, 2), K, D).reshape(-1, 2)
            Hm, _ = cv2.findHomography(obj_h, u, 0)
            if Hm is None or not np.isfinite(u).all():
                tot = np.inf
                break
            pr = cv2.perspectiveTransform(obj_h.reshape(-1, 1, 2), Hm).reshape(-1, 2)
            tot += float(np.sqrt(np.mean(np.sum((pr - u) ** 2, 1)))) * K[0, 0]
        res[axis] = tot / 2
    return min(res, key=res.get), res


def calibrate(a):
    sess = Path(a.session)
    meta = json.load(open(sess / "session.json"))
    board, (W, H) = tuple(meta["board"]), meta["image_size"]
    obj = object_points(board, meta["square_mm"])
    names, img_pts = load_views(sess, board, a.redetect)
    print(f"{len(names)} views with the full board")
    if a.max_span:
        span = [float((c.max(0) - c.min(0)).max() / W) for c in img_pts]
        big = [n for n, sp in zip(names, span) if sp > a.max_span]
        names = [n for n, sp in zip(names, span) if sp <= a.max_span]
        img_pts = [c for c, sp in zip(img_pts, span) if sp <= a.max_span]
        print(f"left out {len(big)} views wider than {a.max_span:.2f} of the frame: {big}")
    folds = {}
    if a.fold and meta.get("target") != "screen":
        _, K0, D0, *_ = fisheye_calibrate(obj, img_pts, (W, H))
        hn, hp = [], []
        for n, c in zip(names, img_pts):
            axis, res = fold_axis(c, board, meta["square_mm"], K0, D0)
            folds[n] = {"axis": axis, "half_plane_rms_px": res}
            for tag, h in zip("AB", halves(c, board, axis)):
                hn.append(f"{n}:{tag}")
                hp.append(h)
        names, img_pts = hn, hp
        board = half_board(board)
        obj = object_points(board, meta["square_mm"])
        print("fold axis per view:", {n: f["axis"] for n, f in folds.items()})
    rms, K, D, rv, tv, idx, dropped = fisheye_calibrate(obj, img_pts, (W, H))
    err = per_view_rms(obj, img_pts, idx, K, D, rv, tv)
    med = float(np.median(err))
    outl = [idx[j] for j, e in enumerate(err) if e > a.outlier * med]
    if outl:
        keep = [img_pts[i] for i in range(len(img_pts)) if i not in outl and i not in dropped]
        keep_names = [names[i] for i in range(len(img_pts)) if i not in outl and i not in dropped]
        rms, K, D, rv, tv, idx2, _ = fisheye_calibrate(obj, keep, (W, H))
        names_used = [keep_names[i] for i in idx2]
        pts_used = [keep[i] for i in idx2]
    else:
        names_used = [names[i] for i in idx]
        pts_used = [img_pts[i] for i in idx]
    err = per_view_rms(obj, pts_used, list(range(len(pts_used))), K, D, rv, tv)
    print(f"RMS reprojection {rms:.3f} px on {len(pts_used)} views (dropped {len(dropped)}, outliers {len(outl)})")
    print("K =\n", K.round(2), "\nD =", D.ravel())

    rms_c, Kc, Dc, *_ = fisheye_calibrate(obj, pts_used, (W, H), fix_centre=True)

    # noise floor: calibrate on random halves of the views, grid distance to the full calibration
    rng = np.random.default_rng(0)
    p_full = np.array(params640(K, D, W))
    boot = []
    base = [n.split(":")[0] for n in names_used]
    groups = sorted(set(base))
    for _ in range(a.bootstrap):
        pick = set(rng.choice(groups, max(4, len(groups) // 2), replace=False))
        sub = [i for i, b in enumerate(base) if b in pick]
        try:
            _, Kb, Db, *_ = fisheye_calibrate(obj, [pts_used[i] for i in sub], (W, H))
            boot.append(np.array(params640(Kb, Db, W)))
        except (RuntimeError, cv2.error):
            pass
    boot_px = [grid_px(b, p_full) for b in boot]

    cal = {"image_size": [W, H], "board": list(board), "full_board": list(meta["board"]), "fold": folds,
           "square_mm": meta["square_mm"], "n_views": len(pts_used),
           "views": names_used, "rms_px": rms, "per_view_rms_px": dict(zip(names_used, err)),
           "dropped_ill_conditioned": len(dropped), "dropped_outliers": len(outl),
           "K": K.tolist(), "D": D.ravel().tolist(),
           "params_640": dict(zip(LABEL_COLS, p_full.tolist())),
           "fy_over_fx": float(K[1, 1] / K[0, 0]),
           "centre_offset_px_640": float(math.hypot(p_full[6] - SIZE / 2, p_full[7] - SIZE / 2)),
           "centre_fixed": {"rms_px": rms_c, "K": Kc.tolist(), "D": Dc.ravel().tolist(),
                            "params_640": params640(Kc, Dc, W)},
           "half_split_grid_px_640": {"n": len(boot_px), "mean": float(np.mean(boot_px)) if boot_px else None,
                                      "max": float(np.max(boot_px)) if boot_px else None},
           "fov_deg_at_image_circle": fov_at_radius(p_full, SIZE / 2)}
    json.dump(cal, open(sess / "calibration.json", "w"), indent=2)
    print(json.dumps({k: cal[k] for k in ("params_640", "fy_over_fx", "centre_offset_px_640",
                                          "half_split_grid_px_640", "fov_deg_at_image_circle")}, indent=2))

    figs = sess / "figures"
    figs.mkdir(exist_ok=True)
    views_used = list(dict.fromkeys(n.split(":")[0] for n in names_used))
    first = cv2.imread(str(sess / "views" / views_used[0]))
    coverage_figure(pts_used, W, H, figs / "coverage.png", bg=first)
    montage([figs / "capture" / n.replace(".jpg", "_corners.jpg") for n in views_used], figs / "views_montage.jpg")
    error_bars(err, rms, figs / "per_view_rms.png")
    for n in views_used[:3]:
        img = cv2.imread(str(sess / "views" / n))
        side_by_side([img, undistort(img, p_full, W)], ["fisheye input", "undistorted (checkerboard calibration)"],
                     figs / f"undistort_gt_{n}")
    print("figures in", figs)


# ============================================================================================ metrics
def kb_r(theta, k):
    t2 = theta * theta
    return theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def fov_at_radius(p, r_px):
    """Full field of view (degrees) that reaches r_px from the centre, for params at the 640 frame."""
    th = np.linspace(0, 1.75, 2000)
    r = kb_r(th, p[:4]) * min(p[4], p[5])
    ok = np.nonzero((r <= r_px) & np.r_[True, np.diff(r) > 0])[0]
    return float(2 * np.degrees(th[ok[-1]])) if len(ok) else None


def grid_px(pp, pt, n_theta=32, n_phi=32, r_lim=320.0, cap=1.75):
    """Grid distance (as in grid_distance.py) for one predicted / true pair at the 640 frame."""
    pp, pt = np.asarray(pp, float), np.asarray(pt, float)
    t = np.linspace(0, cap, 256)
    r = kb_r(t, pt[:4]) * min(pt[4], pt[5])
    ok = np.cumprod(np.r_[True, r[1:] > r[:-1]]).astype(bool) & (r <= r_lim)
    tl = max(t[np.nonzero(ok)[0][-1]], cap / 256)
    th = (tl * (np.arange(n_theta) + 0.5) / n_theta)[:, None]
    ph = (np.arange(n_phi) * 2 * np.pi / n_phi)[None]

    def proj(p):
        r = kb_r(th, p[:4])
        return p[4] * r * np.cos(ph) + p[6], p[5] * r * np.sin(ph) + p[7]
    xp, yp = proj(pp)
    xt, yt = proj(pt)
    return float(np.sqrt((xp - xt) ** 2 + (yp - yt) ** 2).mean())


def KD_full(p640, W):
    s = W / SIZE
    K = np.array([[p640[4] * s, 0, p640[6] * s], [0, p640[5] * s, p640[7] * s], [0, 0, 1]], np.float64)
    return K, np.array(p640[:4], np.float64).reshape(4, 1)


def pose_only_rms(obj, pts, p640, W):
    """Intrinsics fixed, only the board pose fitted per view; RMS reprojection per view (full-resolution pixels)."""
    K, D = KD_full(p640, W)
    errs = []
    for c in pts:
        n = cv2.fisheye.undistortPoints(c.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        ok, rv, tv = cv2.solvePnP(obj, n, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            errs.append(np.nan)
            continue
        p, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv, tv, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - c) ** 2, 1)))))
    return errs


def straightness(pts, board, p640, W, f_new):
    """Mean RMS distance of the board rows and columns from a straight line after undistortion (pixels)."""
    K, D = KD_full(p640, W)
    P = np.array([[f_new, 0, W / 2], [0, f_new, W / 2], [0, 0, 1]], np.float64)
    c_, r_ = board
    out = []
    for c in pts:
        u = cv2.fisheye.undistortPoints(c.reshape(-1, 1, 2), K, D, P=P).reshape(r_, c_, 2)
        for L in [u[i] for i in range(r_)] + [u[:, j] for j in range(c_)]:
            _, sv, _ = np.linalg.svd(L - L.mean(0), full_matrices=False)
            out.append(float(sv[-1] / math.sqrt(len(L))))
    return float(np.mean(out))


# ============================================================================================ compare
def compare(a):
    sess = Path(a.session)
    cal = json.load(open(sess / "calibration.json"))
    W, H = cal["image_size"]
    board = tuple(cal["board"])
    gt = np.array(list(cal["params_640"].values()))
    gt_c = gt.copy()
    gt_c[6:] = SIZE / 2                         # same lens, centre at the frame centre (the models' assumption)
    obj = object_points(board, cal["square_mm"])
    names, pts = load_views(sess, board)
    pts = [p for n, p in zip(names, pts) if n in cal["views"]]
    scenes = sorted(sess.glob("scenes/scene_*.jpg"))
    sets = {"scenes": scenes} if scenes else {}
    sets["board views"] = sorted(sess / "views" / n for n in {v.split(":")[0] for v in cal["views"]})
    f_new = gt[4] * W / SIZE
    models = [m for m in a.models if checkpoint_path(m).exists()]
    for m in set(a.models) - set(models):
        print(f"skipped {m}: no checkpoint at {checkpoint_path(m)}")

    rows, curves = [], {"checkerboard calibration": gt}
    rows.append({"model": "checkerboard calibration", "set": "-", "n_frames": cal["n_views"],
                 "grid_px_640": 0.0, "grid_px_640_centre_fixed": grid_px(gt_c, gt_c),
                 "pose_only_rms_px_full": float(np.nanmean(pose_only_rms(obj, pts, gt, W))),
                 "line_rms_px_full": straightness(pts, board, gt, W, f_new),
                 **{c: float(v) for c, v in zip(LABEL_COLS, gt)}})
    preds = {}
    for name in models:
        est = LensEstimator(name)
        for set_name, files in sets.items():
            imgs = [cv2.imread(str(p)) for p in files]
            assert all(im.shape[0] == im.shape[1] for im in imgs), "frames must be square (the raw fisheye frame)"
            per = np.concatenate([est.predict_params(imgs[i:i + 16]) for i in range(0, len(imgs), 16)])
            med = est.predict_median(imgs)
            p = np.array([med[c] for c in LABEL_COLS])
            preds[(name, set_name)] = p
            rows.append({"model": LABELS[name], "set": set_name, "n_frames": len(imgs),
                         "grid_px_640": grid_px(p, gt), "grid_px_640_centre_fixed": grid_px(p, gt_c),
                         "grid_px_640_per_frame_mean": float(np.mean([grid_px(q, gt) for q in per])),
                         "pose_only_rms_px_full": float(np.nanmean(pose_only_rms(obj, pts, p, W))),
                         "line_rms_px_full": straightness(pts, board, p, W, f_new),
                         **{c: float(v) for c, v in zip(LABEL_COLS, p)}})
            r = rows[-1]
            print(f"{LABELS[name]:12s} {set_name:12s} grid {r['grid_px_640']:.2f} px | pose-only "
                  f"{r['pose_only_rms_px_full']:.2f} px | lines {r['line_rms_px_full']:.2f} px | f {p[4]:.1f} vs {gt[4]:.1f}")
        curves[LABELS[name]] = preds[(name, next(iter(sets)))]
        del est
    out = sess / "compare.json"
    json.dump({"reference": "checkerboard calibration", "half_split_grid_px_640": cal["half_split_grid_px_640"],
               "rows": rows}, open(out, "w"), indent=2)
    with open(sess / "compare.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list({k: 0 for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)

    figs = sess / "figures"
    figs.mkdir(exist_ok=True)
    curve_figure(curves, figs / "lens_curves.png")
    for p in (scenes[:2] if scenes else []) + [sets["board views"][0]]:
        img = cv2.imread(str(p))
        ims, titles = [img, undistort(img, gt, W, f_new)], ["fisheye input", "checkerboard calibration"]
        for name in models:
            ims.append(undistort(img, preds[(name, next(iter(sets)))], W, f_new))
            titles.append(LABELS[name])
        side_by_side(ims, titles, figs / f"undistort_compare_{p.stem}.jpg")
    print("wrote", out, "and figures in", figs)


# ============================================================================================ figures
def undistort(img, p640, W, f_new=None):
    K, D = KD_full(p640, W)
    f_new = f_new or K[0, 0]
    Kn = np.array([[f_new, 0, W / 2], [0, f_new, W / 2], [0, 0, 1]], np.float64)
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kn, (W, W), cv2.CV_16SC2)
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def side_by_side(ims, titles, out, side=640):
    tiles = []
    for im, t in zip(ims, titles):
        im = cv2.resize(im, (side, side), interpolation=cv2.INTER_AREA)
        bar = np.full((40, side, 3), 255, np.uint8)
        cv2.putText(bar, t, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, im]))
    cv2.imwrite(str(out), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])


def montage(paths, out, cols=6, tile=320):
    ims = [cv2.imread(str(p)) for p in paths if Path(p).exists()][:36]
    if not ims:
        return
    ims = [cv2.resize(i, (tile, tile), interpolation=cv2.INTER_AREA) for i in ims]
    while len(ims) % cols:
        ims.append(np.full_like(ims[0], 255))
    cv2.imwrite(str(out), np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


def error_bars(err, rms, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(6, len(err) * 0.28), 3.2))
    ax.bar(range(len(err)), err, color="#4C78A8")
    ax.axhline(rms, color="#E45756", lw=1, label=f"overall RMS {rms:.2f} px")
    ax.set_xlabel("checkerboard view")
    ax.set_ylabel("reprojection RMS (pixels)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def curve_figure(curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    th = np.linspace(0, np.radians(100), 200)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for i, (name, p) in enumerate(curves.items()):
        ax.plot(np.degrees(th), kb_r(th, p[:4]) * p[4], lw=2.2 if i == 0 else 1.4,
                color="black" if i == 0 else None, ls="-" if i == 0 else "--", label=name)
    ax.axhline(SIZE / 2, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("ray angle from the optical axis (degrees)")
    ax.set_ylabel("image radius (pixels, 640 frame)")
    ax.set_ylim(0, 400)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("capture")
    c.add_argument("--board", default="auto", help="inner corners COLSxROWS, e.g. 9x6, or auto")
    c.add_argument("--square", type=float, default=25.0, help="square side in mm (only scales the poses)")
    c.add_argument("--url", help="stream URL (else the environment variable CAMERA_URL)")
    c.add_argument("--session", help="session folder (default outputs/real_camera/session_<time>)")
    c.add_argument("--screen", action="store_true", help="show the board full screen and move the camera")
    c.add_argument("--still-px", type=float, default=3.0, help="max corner motion between detections to count as still")
    c.add_argument("--still-frames", type=int, default=3)
    c.add_argument("--min-gap", type=float, default=1.5, help="seconds between auto saves")
    c.add_argument("--novelty", type=float, default=0.08, help="min pose difference for an auto save")
    k = sp.add_parser("calibrate")
    k.add_argument("--session", required=True)
    k.add_argument("--redetect", action="store_true")
    k.add_argument("--outlier", type=float, default=3.0, help="drop views with RMS above this x the median")
    k.add_argument("--bootstrap", type=int, default=20)
    k.add_argument("--max-span", type=float, default=0.0,
                   help="leave out views whose board is wider than this fraction of the frame (0 = keep all)")
    k.add_argument("--no-fold", dest="fold", action="store_false",
                   help="the printed board is one flat sheet (default: folded in the middle)")
    m = sp.add_parser("compare")
    m.add_argument("--session", required=True)
    m.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    {"capture": capture, "calibrate": calibrate, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
