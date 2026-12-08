"""Measure the camera-to-laptop delay of the live source open in the dashboard, with screen flashes.

The delay from the camera to the laptop cannot be timed per frame: the camera and the laptop share no clock. This
script measures it instead. A window on this screen flashes white at known times while the camera films the screen.
The dashboard timestamps every frame as it arrives (/api/arrivals). The delay is "screen turned white" to "first
frame where those pixels are bright", the median over all flashes. It is then stored in the dashboard
(/api/camera_delay), saved for this camera and shown as the first part of the "Delay from camera to warning"
bar (dashboard page and Grafana) whenever this camera is opened again: measure once per camera.

    1. open the camera or stream in the dashboard
    2. point the camera at this screen (30-50 cm; the window should cover a good part of the picture)
    3. python src/pipeline/measure_camera_delay.py [--dashboard http://127.0.0.1:8501]

Run it on the same computer as the dashboard (it compares the two programs' clocks). The result includes the
screen's own display delay (about 10-30 ms) and the camera's exposure time.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np

SCHEDULE = [1.6, 1.3, 2.0, 1.45, 1.8, 1.35, 1.9, 1.5, 1.7, 1.4, 2.1, 1.55, 1.65, 1.3, 1.95, 1.5]   # s between flashes
ON_S = 0.45                    # each flash stays white this long
MAX_DELAY_S = 3.0              # longest delay searched for
EARLY_S = 0.25                 # per flash, look from this much before the found lag (< shortest gap - ON_S)


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def flash(size):
    """Show the flash window and return the perf_counter time of each switch to white. tkinter, not OpenCV: the
    project's OpenCV is the headless build, which has no windows."""
    import tkinter as tk
    root = tk.Tk()
    root.title("Camera delay test - point the camera at this window")
    root.geometry(f"{size[0]}x{size[1]}+0+0")
    root.configure(bg="black")
    root.attributes("-topmost", True)

    def wait(seconds):
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            root.update()
            time.sleep(0.003)

    def show(colour):
        root.configure(bg=colour)
        root.update_idletasks()
        root.update()

    show("black")
    wait(3.0)                                          # the window settles and the camera adjusts its exposure
    flashes = []
    for gap in SCHEDULE:
        wait(gap - ON_S)
        show("white")
        flashes.append(time.perf_counter())
        wait(ON_S)
        show("black")
    wait(MAX_DELAY_S)                                  # the last flash still has to reach the dashboard
    root.destroy()
    return flashes


def analyse(T, F, flashes):
    """T: arrival times (n,), F: grey thumbnails (n, cells). -> dict with the delay per flash."""
    fl = np.asarray(flashes)

    def screen(t):                                     # 1 while the screen is white
        on = np.zeros_like(t)
        for a in fl:
            on[(t >= a) & (t < a + ON_S)] = 1
        return on

    Fz = (F - F.mean(0)) / (F.std(0) + 1e-6)
    best = (-1.0, 0.0, None)
    for lag in np.arange(0.0, MAX_DELAY_S, 0.01):      # which cells follow the flashes, and at which lag
        s = screen(T - lag)
        if s.std() == 0:
            continue
        s = (s - s.mean()) / s.std()
        c = (Fz * s[:, None]).mean(0)
        k = max(3, F.shape[1] // 24)
        score = float(np.sort(c)[-k:].mean())
        if score > best[0]:
            best = (score, lag, np.argsort(c)[-k:])
    score, lag, cells = best
    if cells is None:
        return {"error": "no frames during the flashes"}
    b = F[:, cells].mean(1)
    lit = screen(T - lag) > 0
    on_lv, off_lv = float(np.median(b[lit])), float(np.median(b[~lit]))
    thr = (on_lv + off_lv) / 2
    delays = []
    for a in fl:      # only around the found lag: further out, the previous or next flash's light is arriving
        idx = np.where((T > a + lag - EARLY_S) & (T < a + lag + ON_S) & (b > thr))[0]
        if len(idx):
            delays.append((T[idx[0]] - a) * 1e3)
    d = np.array(delays)
    return {"match": round(score, 2), "contrast": round(on_lv - off_lv, 1), "flashes_seen": len(d),
            "flashes": len(fl), "fps": round(1 / float(np.median(np.diff(T))), 1) if len(T) > 1 else None,
            "delay_ms": round(float(np.median(d)), 1) if len(d) else None,
            "spread_ms": round(float(np.percentile(d, 90) - np.percentile(d, 10)), 1) if len(d) > 2 else None,
            "min_ms": round(float(d.min()), 1) if len(d) else None, "max_ms": round(float(d.max()), 1) if len(d) else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dashboard", default="http://127.0.0.1:8501")
    ap.add_argument("--size", default="1000x700", help="flash window size in pixels, WIDTHxHEIGHT")
    ap.add_argument("--no-store", action="store_true", help="only print the result, do not send it to the dashboard")
    a = ap.parse_args()
    base = a.dashboard.rstrip("/")

    t_local = time.perf_counter()
    info = get(f"{base}/api/arrivals?since={t_local + 1e9}")       # no frames, only the dashboard's clock
    if not info.get("live"):
        sys.exit("Open a live camera or stream in the dashboard first.")
    if abs(info["now"] - time.perf_counter()) > 0.5:
        sys.exit("The dashboard's clock differs from this computer's: run this script on the computer that runs "
                 "the dashboard (not inside Docker or on another machine).")

    flashes = flash(tuple(int(v) for v in a.size.lower().split("x")))
    got = get(f"{base}/api/arrivals?since={flashes[0] - 2.0}")
    if len(got["frames"]) < 20:
        sys.exit(f"Only {len(got['frames'])} frames arrived during the test: is the stream running?")
    T = np.array([f[0] for f in got["frames"]])
    F = np.array([f[1] for f in got["frames"]], np.float32)
    res = analyse(T, F, flashes)
    print(json.dumps(res, indent=1))

    # store only a clean result: most flashes seen, clearly matched, consistent from flash to flash, none negative
    if (res.get("delay_ms") is None or res["flashes_seen"] < 0.75 * len(flashes) or res["contrast"] < 15
            or res["match"] < 0.7 or (res["spread_ms"] or 0) > 150 or res["min_ms"] < 0):
        sys.exit("The flashes were not seen clearly: point the camera at the window (closer, less room light) "
                 "and run it again. Nothing was stored.")
    if a.no_store:
        return
    r = post(f"{base}/api/camera_delay", {"ms": res["delay_ms"], "flashes": res["flashes_seen"],
                                          "spread_ms": res["spread_ms"]})
    print("Stored in the dashboard." if r.get("ok") else f"Not stored: {r.get('error')}")


if __name__ == "__main__":
    main()
