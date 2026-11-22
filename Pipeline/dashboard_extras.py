"""Feedback / prediction history and Prometheus metrics for the dashboard.

Kept apart from dashboard_engine.py so the processing loop stays readable. Everything is stored as plain files
under Pipeline/outputs/dashboard/ (JSON lines + JPEG), so no database server is needed:

    feedback/feedback.jsonl   one line per saved prediction (thumbs up / down, note, corrected ground truth)
    feedback/<id>_<view>.jpg  the annotated frame(s) that were on screen when it was saved

Checklist items covered: 1.3 (history + feedback + edit ground truth), 2.3 (monitoring).
"""
import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

LEVELS = ("SAFE", "CAUTION", "DANGER")


# ----------------------------------------------------------------------------- feedback + history
class FeedbackStore:
    """Saved predictions. Each entry keeps what the models output, the settings and lens used, the user's rating
    and, optionally, the corrected ground truth (warning level, lane count, vehicle count)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.file = self.root / "feedback.jsonl"
        self.lock = threading.Lock()

    def _read(self) -> list:
        if not self.file.exists():
            return []
        out = []
        for line in self.file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def _write_all(self, rows: list):
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(self.file)

    def add(self, frames: dict, context: dict, rating: str | None, note: str = "", truth: dict | None = None) -> dict:
        """frames: {view: jpeg bytes}. rating: 'up', 'down' or None (a plain saved prediction)."""
        if rating not in (None, "up", "down"):
            raise ValueError("rating must be 'up', 'down' or empty")
        self.root.mkdir(parents=True, exist_ok=True)
        fid = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        images = {}
        for view, jpeg in frames.items():
            name = f"{fid}_{view}.jpg"
            (self.root / name).write_bytes(jpeg)
            images[view] = name
        entry = {"id": fid, "saved_at": datetime.now().isoformat(timespec="seconds"), "rating": rating,
                 "note": str(note or "")[:2000], "truth": clean_truth(truth or {}), "images": images, **context}
        with self.lock:
            with self.file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def update(self, fid: str, rating=..., note=None, truth=None) -> dict | None:
        with self.lock:
            rows = self._read()
            for r in rows:
                if r["id"] == fid:
                    if rating is not ...:
                        if rating not in (None, "up", "down"):
                            raise ValueError("rating must be 'up', 'down' or empty")
                        r["rating"] = rating
                    if note is not None:
                        r["note"] = str(note)[:2000]
                    if truth is not None:
                        r["truth"] = clean_truth(truth)
                    r["edited_at"] = datetime.now().isoformat(timespec="seconds")
                    self._write_all(rows)
                    return r
        return None

    def delete(self, fid: str) -> bool:
        with self.lock:
            rows = self._read()
            keep = [r for r in rows if r["id"] != fid]
            if len(keep) == len(rows):
                return False
            for r in rows:
                if r["id"] == fid:
                    for name in r.get("images", {}).values():
                        (self.root / Path(name).name).unlink(missing_ok=True)
            self._write_all(keep)
            return True

    def list(self, limit: int = 200) -> list:
        with self.lock:
            rows = self._read()
        return list(reversed(rows))[:limit]

    def summary(self) -> dict:
        rows = self.list(limit=10 ** 9)
        up = sum(r.get("rating") == "up" for r in rows)
        down = sum(r.get("rating") == "down" for r in rows)
        with_truth = [r for r in rows if r.get("truth")]
        agree = [r for r in with_truth if r["truth"].get("level") and r.get("predicted", {}).get("level")]
        level_ok = sum(r["truth"]["level"] == r["predicted"]["level"] for r in agree)
        return {"saved": len(rows), "up": up, "down": down,
                "approval_pct": 100.0 * up / (up + down) if up + down else None,
                "with_ground_truth": len(with_truth),
                "warning_level_accuracy_pct": 100.0 * level_ok / len(agree) if agree else None,
                "warning_level_checked": len(agree)}


def clean_truth(t: dict) -> dict:
    out = {}
    if t.get("level") in LEVELS:
        out["level"] = t["level"]
    for k in ("lanes", "vehicles"):
        v = t.get(k)
        if v not in (None, ""):
            try:
                v = int(v)
            except (TypeError, ValueError):
                continue
            if 0 <= v <= 200:
                out[k] = v
    return out


# ----------------------------------------------------------------------------- Prometheus metrics
class Metrics:
    """Minimal Prometheus text exposition (no client library needed). Counters and per-endpoint request timing are
    kept here; engine gauges are added when /metrics is scraped."""

    def __init__(self):
        self.lock = threading.Lock()
        self.req_count: dict = {}      # (endpoint, method, status) -> n
        self.req_time: dict = {}       # endpoint -> [sum_seconds, count, max]
        self.started = time.time()

    def observe_request(self, endpoint: str, method: str, status: int, seconds: float):
        with self.lock:
            k = (endpoint, method, str(status))
            self.req_count[k] = self.req_count.get(k, 0) + 1
            s = self.req_time.setdefault(endpoint, [0.0, 0, 0.0])
            s[0] += seconds
            s[1] += 1
            s[2] = max(s[2], seconds)

    def render(self, gauges: list) -> str:
        """gauges: list of (name, help, type, [(labels dict, value), ...])."""
        lines = []

        def block(name, help_, typ, samples):
            lines.append(f"# HELP {name} {help_}")
            lines.append(f"# TYPE {name} {typ}")
            for labels, value in samples:
                if value is None:
                    continue
                lab = ",".join(f'{k}="{_esc(v)}"' for k, v in labels.items())
                lines.append(f"{name}{{{lab}}} {float(value):.6g}" if lab else f"{name} {float(value):.6g}")

        with self.lock:
            block("dashboard_http_requests_total", "HTTP requests served", "counter",
                  [({"endpoint": e, "method": m, "status": s}, n) for (e, m, s), n in sorted(self.req_count.items())])
            block("dashboard_http_request_duration_seconds_sum", "Total time spent serving requests", "counter",
                  [({"endpoint": e}, v[0]) for e, v in sorted(self.req_time.items())])
            block("dashboard_http_request_duration_seconds_count", "Requests timed", "counter",
                  [({"endpoint": e}, v[1]) for e, v in sorted(self.req_time.items())])
            block("dashboard_http_request_duration_seconds_max", "Slowest request since start", "gauge",
                  [({"endpoint": e}, v[2]) for e, v in sorted(self.req_time.items())])
        block("dashboard_uptime_seconds", "Seconds since the dashboard started", "gauge", [({}, time.time() - self.started)])
        for g in gauges:
            block(*g)
        return "\n".join(lines) + "\n"


def _esc(v) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


class CpuSampler:
    """CPU use since the previous call, shared by every server thread.

    psutil.cpu_percent(interval=None) keeps its previous reading per thread and a fresh psutil.Process() returns 0
    on its first call, so with a pool of worker threads both read 0 almost every time. Here the CPU times are
    compared with the previous scrape directly, under a lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.last = None

    def sample(self, psutil) -> tuple[float, float]:
        """-> (process percent of one core, whole-machine percent); (0, 0) on the first call."""
        now = time.monotonic()
        proc = psutil.Process().cpu_times()
        proc_s = proc.user + proc.system
        sys_t = psutil.cpu_times()
        sys_busy, sys_all = sum(sys_t) - sys_t.idle - getattr(sys_t, "iowait", 0.0), sum(sys_t)
        with self.lock:
            prev, self.last = self.last, (now, proc_s, sys_busy, sys_all)
        if prev is None or now - prev[0] <= 0 or sys_all - prev[3] <= 0:
            return 0.0, 0.0
        return (100.0 * (proc_s - prev[1]) / (now - prev[0]),
                100.0 * (sys_busy - prev[2]) / (sys_all - prev[3]))


_cpu = CpuSampler()


def system_gauges() -> list:
    """CPU / RAM of this process and GPU memory / utilisation, when the libraries are there."""
    out = []
    try:
        import psutil
        proc_cpu, sys_cpu = _cpu.sample(psutil)
        out.append(("dashboard_process_cpu_percent", "CPU use of the dashboard process (percent of one core)", "gauge",
                    [({}, proc_cpu)]))
        out.append(("dashboard_process_resident_memory_bytes", "Resident memory of the dashboard process", "gauge",
                    [({}, psutil.Process().memory_info().rss)]))
        out.append(("dashboard_system_cpu_percent", "Whole-machine CPU use", "gauge", [({}, sys_cpu)]))
        out.append(("dashboard_system_memory_used_percent", "Whole-machine RAM use", "gauge",
                    [({}, psutil.virtual_memory().percent)]))
    except Exception:                                   # noqa: BLE001 -- metrics must never break the page
        pass
    try:
        import torch
        if torch.cuda.is_available():
            out.append(("dashboard_gpu_memory_allocated_bytes", "GPU memory held by PyTorch tensors", "gauge",
                        [({"gpu": "0"}, torch.cuda.memory_allocated(0))]))
            out.append(("dashboard_gpu_memory_reserved_bytes", "GPU memory reserved by the PyTorch allocator", "gauge",
                        [({"gpu": "0"}, torch.cuda.memory_reserved(0))]))
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        u = pynvml.nvmlDeviceGetUtilizationRates(h)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        out.append(("dashboard_gpu_utilization_percent", "GPU core utilisation", "gauge", [({"gpu": "0"}, u.gpu)]))
        out.append(("dashboard_gpu_memory_used_bytes", "GPU memory used by all processes", "gauge", [({"gpu": "0"}, m.used)]))
    except Exception:                                   # noqa: BLE001
        pass
    return out
