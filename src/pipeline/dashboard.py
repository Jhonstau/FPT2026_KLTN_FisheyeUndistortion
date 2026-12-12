"""Dashboard for the fisheye driving-assistance pipeline: a small web server around dashboard_engine.Engine.

    python src/pipeline/dashboard.py                 # then open http://127.0.0.1:8501
    python src/pipeline/dashboard.py --device cpu --port 8600 --host 0.0.0.0

Live tab: open the sample video, a local file, an upload, a camera or a stream URL. The lens is
estimated once with the lens model (MobileViTv2 by default), then the lane and vehicle detectors run on the fisheye frame, the undistorted
frame or both (side by side). Every control can be changed while the video plays; the statistics are kept per
setting (segment), for the last 10 seconds and for the whole session.

Also served: a still image as input, saved predictions with thumbs up / down and corrected ground truth
(/api/history), Prometheus metrics (/metrics) and /api/health. /metrics includes dashboard_delay_ms, the delay
per stage from the camera to the warning (Grafana's "Delay from camera to warning" bar); its camera-to-laptop part
comes from the screen-flash test, src/pipeline/measure_camera_delay.py (/api/arrivals, /api/camera_delay).
"""
import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flask import Flask, Response, abort, g, jsonify, request, send_file, send_from_directory  # noqa: E402

import dashboard_engine as de  # noqa: E402
import dashboard_extras as dx  # noqa: E402

STATIC = ROOT / "dashboard_static"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
IMAGE_EXT = de.IMAGE_EXT

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3          # uploads up to 2 GB
engine: de.Engine | None = None
feedback = dx.FeedbackStore(de.OUTPUT_DIR / "feedback")
metrics = dx.Metrics()


@app.before_request
def _t0():
    g.t0 = time.perf_counter()


@app.after_request
def _timed(resp):
    if request.endpoint not in (None, "stream", "static_file"):   # MJPEG streams never finish
        metrics.observe_request(request.endpoint, request.method, resp.status_code, time.perf_counter() - g.t0)
    return resp


def _clean(o):
    """NaN / inf are not valid JSON."""
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _json(o):
    return Response(json.dumps(_clean(o)), mimetype="application/json")


@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_file(name):
    return send_from_directory(STATIC, name)


# ------------------------------------------------------------------ API documentation
@app.get("/api/docs")
def api_docs():
    return send_from_directory(STATIC, "docs.html")


@app.get("/api/openapi.json")
def api_openapi():
    return send_from_directory(STATIC, "openapi.json", mimetype="application/json")


_state_cache = {"t": 0.0, "body": b"", "status": None}
_state_lock = threading.Lock()
STATE_TTL_S = 0.1     # every open tab polls every 250 ms: one snapshot per 100 ms is shared by all of them


def _cached_state():
    """The engine snapshot takes the engine lock and walks the last 60 s of records; building it once per 100 ms
    instead of once per request keeps the video processing rate steady however many viewers poll."""
    with _state_lock:
        now = time.monotonic()
        if now - _state_cache["t"] > STATE_TTL_S:
            snap = engine.snapshot()
            sample = de.sample_video()
            snap["sample"] = {"path": str(sample), "exists": sample.is_file(),
                              "error": None if sample.is_file() else de.missing_sample_message(sample)}
            _state_cache.update(t=now, body=json.dumps(_clean(snap)).encode(), status=snap["status"])
        return _state_cache["body"], _state_cache["status"]


@app.get("/api/state")
def state():
    body, _ = _cached_state()
    return Response(body, mimetype="application/json")


@app.post("/api/open")
def open_source():
    body = request.get_json(force=True)
    kind, spec = body.get("kind"), str(body.get("spec", "")).strip().strip('"')
    if kind == "sample":
        sample = de.sample_video()
        if not sample.is_file():
            return jsonify(ok=False, error=de.missing_sample_message(sample)), 400
        kind, spec = "file", str(sample)
    if kind == "file" and not Path(spec).is_file():
        return jsonify(ok=False, error=f"File not found: {spec}"), 400
    if kind == "camera" and not spec.isdigit():
        return jsonify(ok=False, error="Camera must be a number (0 is the first camera)"), 400
    if kind not in ("file", "camera", "url") or not spec:
        return jsonify(ok=False, error="Choose a source"), 400
    engine.open_source(kind, spec)
    return jsonify(ok=True)


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(ok=False, error="No file"), 400
    name = Path(f.filename).name
    ext = Path(name).suffix.lower()
    if ext not in VIDEO_EXT | IMAGE_EXT:
        return jsonify(ok=False, error=f"Not a video or image file: {name}"), 400
    de.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dst = de.UPLOAD_DIR / name
    f.save(dst)
    engine.open_source("image" if ext in IMAGE_EXT else "file", str(dst))
    return jsonify(ok=True, path=str(dst), kind="image" if ext in IMAGE_EXT else "video")


@app.get("/api/health")
def health():
    _, st = _cached_state()
    ok = st["state"] not in ("loading", "error")
    return jsonify(ok=ok, state=st["state"], message=st["message"]), (200 if ok else 503)


# ------------------------------------------------------------------ saved predictions + feedback
@app.post("/api/feedback")
def add_feedback():
    body = request.get_json(force=True) or {}
    view = body.get("view") or None
    try:
        frames, ctx = engine.feedback_context(view if view in de.BRANCHES else None)
        entry = feedback.add(frames, ctx, body.get("rating") or None, body.get("note", ""), body.get("truth"))
    except (RuntimeError, ValueError) as e:
        return jsonify(ok=False, error=str(e)), 400
    return _json({"ok": True, "entry": entry})


@app.get("/api/history")
def history():
    return _json({"entries": feedback.list(int(request.args.get("limit", 200))), "summary": feedback.summary()})


@app.post("/api/history/<fid>")
def edit_history(fid):
    body = request.get_json(force=True) or {}
    try:
        entry = feedback.update(fid, rating=body["rating"] or None if "rating" in body else ...,
                                note=body.get("note"), truth=body.get("truth"))
    except ValueError as e:
        return jsonify(ok=False, error=str(e)), 400
    return _json({"ok": True, "entry": entry}) if entry else (jsonify(ok=False, error="Not found"), 404)


@app.delete("/api/history/<fid>")
def delete_history(fid):
    return jsonify(ok=feedback.delete(fid))


@app.get("/feedback/img/<name>")
def feedback_image(name):
    path = feedback.root / Path(name).name
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/jpeg")


@app.get("/download/history.json")
def download_history():
    return Response(json.dumps(feedback.list(10 ** 9), ensure_ascii=False, indent=1), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=dashboard_history.json"})


# ------------------------------------------------------------------ monitoring
@app.get("/metrics")
def prometheus_metrics():
    fb = feedback.summary()
    extra = [("dashboard_feedback_total", "Saved predictions by rating", "counter",
              [({"rating": "up"}, fb["up"]), ({"rating": "down"}, fb["down"]),
               ({"rating": "none"}, fb["saved"] - fb["up"] - fb["down"])])]
    text = metrics.render(engine.metric_gauges() + dx.system_gauges() + extra)
    return Response(text, mimetype="text/plain; version=0.0.4")


@app.post("/api/control")
def control():
    changed = engine.set_controls(request.get_json(force=True) or {})
    return jsonify(ok=True, changed=list(changed))


@app.post("/api/seek")
def seek():
    engine.seek(float(request.get_json(force=True)["t"]))
    return jsonify(ok=True)


@app.post("/api/recalibrate")
def recalibrate():
    engine.recalibrate()
    return jsonify(ok=True)


@app.post("/api/reset_stats")
def reset_stats():
    engine.reset_stats()
    return jsonify(ok=True)


@app.post("/api/record")
def record():
    engine.set_record(bool(request.get_json(force=True).get("on")))
    return jsonify(ok=True)


# ------------------------------------------------------------------ camera delay (screen-flash test)
@app.get("/api/arrivals")
def arrivals():
    """Arrival time + grey thumbnail of every live frame since ?since= (perf_counter s): measure_camera_delay.py."""
    try:
        since = float(request.args.get("since", 0.0))
    except ValueError:
        return jsonify(ok=False, error="since must be a number"), 400
    return _json({"ok": True, **engine.arrivals(since)})


@app.post("/api/camera_delay")
def camera_delay():
    """Store the measured camera-to-laptop delay (ms) of the open live source; {"ms": null} clears it."""
    body = request.get_json(force=True) or {}
    ms = body.get("ms")
    if ms is not None and (not isinstance(ms, (int, float)) or isinstance(ms, bool) or not 0 < ms < 10000):
        return jsonify(ok=False, error="ms must be a number between 0 and 10000, or null"), 400
    spread = body.get("spread_ms")
    if spread is not None and (not isinstance(spread, (int, float)) or isinstance(spread, bool)):
        return jsonify(ok=False, error="spread_ms must be a number"), 400
    try:
        flashes = int(body.get("flashes", 0))
    except (TypeError, ValueError):
        return jsonify(ok=False, error="flashes must be a whole number"), 400
    if not engine.set_camera_delay(ms, flashes, spread):
        return jsonify(ok=False, error="No live camera or stream is open"), 409
    return jsonify(ok=True)


@app.get("/stream/<view>")
def stream(view):
    if view not in engine.frames:
        abort(404)

    def gen():
        last = -1
        while True:
            # an idle stream resends its last frame every 2 s: writing is the only way to notice the browser
            # has gone (it reconnects on every view change), otherwise the thread would wait forever
            jpeg, last = engine.wait_frame(view, last, timeout=2.0)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                   + b"\r\n\r\n" + jpeg + b"\r\n")

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.get("/download/log.csv")
def download_log():
    return Response(engine.log_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=dashboard_frames.csv"})


@app.get("/download/segments.csv")
def download_segments():
    return Response(engine.segments_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=dashboard_segments.csv"})


@app.get("/download/recording/<name>")
def download_recording(name):
    path = (de.RECORD_DIR / Path(name).name)
    if not path.is_file():
        abort(404)
    return send_file(path, as_attachment=True)


def main():
    global engine
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--open", help="open this video file right away (or 'sample')")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--server", choices=("waitress", "flask"), default="waitress",
                    help="waitress (default, production WSGI server) or the Flask development server")
    ap.add_argument("--threads", type=int, default=64, help="waitress worker threads (each video stream holds one)")
    a = ap.parse_args()

    engine = de.Engine(device=a.device)
    if a.open == "sample" and not de.sample_video().is_file():
        print(de.missing_sample_message(de.sample_video()), flush=True)
    elif a.open:
        engine.open_source("file", str(de.sample_video()) if a.open == "sample" else a.open)
    url = f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}"
    print(f"Dashboard: {url}", flush=True)
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)   # no log line per poll / frame request
    if a.server == "waitress":
        try:
            from waitress import serve
        except ImportError:
            print("waitress is not installed; using the Flask development server", flush=True)
            a.server = "flask"
    if a.server == "waitress":
        # production WSGI server: HTTP keep-alive (one connection per tab instead of one per poll) and a thread
        # pool large enough for the long-lived MJPEG streams (3 per open tab)
        serve(app, host=a.host, port=a.port, threads=a.threads, connection_limit=1000, channel_timeout=120,
              max_request_body_size=app.config["MAX_CONTENT_LENGTH"],   # waitress default is 1 GB
              ident="fisheye-adas")
    else:
        app.run(host=a.host, port=a.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
