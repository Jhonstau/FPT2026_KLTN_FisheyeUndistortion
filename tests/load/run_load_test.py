"""Run the Locust load test at several user counts and write one summary table.

    .venv/Scripts/python.exe tests/load/run_load_test.py --host http://127.0.0.1:8501 --users 10,50,100,200 --time 60s

Writes Pipeline/outputs/loadtest/<users>_stats.csv per step and Pipeline/outputs/loadtest/summary.md.
The dashboard must already be running (with a video playing, so the processing loop competes for the machine).
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Pipeline" / "outputs" / "loadtest"
LOCUST = Path(sys.executable).with_name("locust.exe" if sys.platform == "win32" else "locust")


def state(host):
    try:
        with urllib.request.urlopen(host + "/api/state", timeout=5) as r:
            s = json.load(r)
        return s.get("live") or {}
    except Exception:                                   # noqa: BLE001
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8501")
    ap.add_argument("--users", default="10,50,100,200")
    ap.add_argument("--time", default="60s")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for u in [int(x) for x in a.users.split(",")]:
        prefix = OUT / f"u{u}"
        fps_before = state(a.host).get("proc_fps")
        cmd = [str(LOCUST), "-f", str(ROOT / "tests" / "load" / "locustfile.py"), "--host", a.host, "--headless",
               "-u", str(u), "-r", str(max(1, u // 5)), "-t", a.time, "--csv", str(prefix), "--only-summary"]
        print(">>", " ".join(cmd), flush=True)
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        fps_samples = []
        while proc.poll() is None:
            time.sleep(5)
            f = state(a.host).get("proc_fps")
            if f is not None and time.time() - t0 > 15:
                fps_samples.append(f)
        with open(f"{prefix}_stats.csv", newline="") as fh:
            stats = list(csv.DictReader(fh))
        agg = next(r for r in stats if r["Name"] == "Aggregated")
        st = next((r for r in stats if r["Name"] == "/api/state"), agg)
        n = int(agg["Request Count"])
        rows.append({
            "users": u, "requests": n, "rps": float(agg["Requests/s"]),
            "fail_pct": 100.0 * int(agg["Failure Count"]) / max(1, n),
            "avg_ms": float(agg["Average Response Time"]), "p50_ms": float(agg["50%"]), "p95_ms": float(agg["95%"]),
            "p99_ms": float(agg["99%"]), "max_ms": float(agg["Max Response Time"]),
            "state_p95_ms": float(st["95%"]),
            "video_fps_before": fps_before,
            "video_fps_during": sum(fps_samples) / len(fps_samples) if fps_samples else None,
        })
        print(rows[-1], flush=True)
        time.sleep(5)
    lines = ["# Dashboard load test (Locust)", "",
             f"Host {a.host}, {a.time} per step. Users poll /api/state every ~250 ms like an open dashboard tab; "
             "1 extra user scrapes /metrics every 5 s.", "",
             "| Concurrent users | Requests | Throughput (RPS) | Failure rate | Average (ms) | Median (ms) | 95th pct (ms) | 99th pct (ms) | Max (ms) | Video processing FPS during test |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fps = f"{r['video_fps_during']:.1f} (before {r['video_fps_before']:.1f})" if r["video_fps_during"] and r["video_fps_before"] else "–"
        lines.append(f"| {r['users']} | {r['requests']:,} | {r['rps']:.1f} | {r['fail_pct']:.2f} % | {r['avg_ms']:.1f} | "
                     f"{r['p50_ms']:.0f} | {r['p95_ms']:.0f} | {r['p99_ms']:.0f} | {r['max_ms']:.0f} | {fps} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
