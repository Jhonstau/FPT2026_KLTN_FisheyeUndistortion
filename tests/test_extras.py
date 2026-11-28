"""Feedback / history store and Prometheus rendering (src/pipeline/dashboard_extras.py)."""
import pytest

import dashboard_extras as dx


def test_feedback_add_update_delete(tmp_path):
    fb = dx.FeedbackStore(tmp_path)
    ctx = {"source": "clip.mp4", "video_t": 1.5, "predicted": {"level": "CAUTION", "lanes": 2, "vehicles": 1}}
    e = fb.add({"undistorted": b"\xff\xd8jpeg"}, ctx, "down", "missed a bike", {"level": "DANGER", "lanes": "2"})
    assert (tmp_path / e["images"]["undistorted"]).exists()
    assert e["truth"] == {"level": "DANGER", "lanes": 2}
    s = fb.summary()
    assert s["saved"] == 1 and s["down"] == 1 and s["warning_level_accuracy_pct"] == 0.0
    fb.update(e["id"], truth={"level": "CAUTION"})
    assert fb.summary()["warning_level_accuracy_pct"] == 100.0
    assert fb.update("missing", note="x") is None
    assert fb.delete(e["id"]) is True
    assert fb.list() == [] and not any(tmp_path.glob("*.jpg"))


def test_feedback_rejects_bad_rating(tmp_path):
    with pytest.raises(ValueError):
        dx.FeedbackStore(tmp_path).add({}, {}, "maybe")


def test_clean_truth_drops_invalid_values():
    assert dx.clean_truth({"level": "BAD", "lanes": "x", "vehicles": "-3"}) == {}
    assert dx.clean_truth({"level": "SAFE", "lanes": 3, "vehicles": "4"}) == {"level": "SAFE", "lanes": 3, "vehicles": 4}


def test_prometheus_text_format():
    m = dx.Metrics()
    m.observe_request("state", "GET", 200, 0.004)
    m.observe_request("state", "GET", 200, 0.006)
    text = m.render([("x_total", "help text", "counter", [({"a": 'q"uote'}, 3)])])
    assert '# TYPE dashboard_http_requests_total counter' in text
    assert 'dashboard_http_requests_total{endpoint="state",method="GET",status="200"} 2' in text
    assert 'dashboard_http_request_duration_seconds_count{endpoint="state"} 2' in text
    assert 'x_total{a="q\\"uote"} 3' in text
    assert text.endswith("\n")


def test_cpu_sampler_reads_across_threads():
    """Each scrape runs on a different server thread; the reading must still cover the time since the last one."""
    import threading
    import time

    psutil = pytest.importorskip("psutil")
    s = dx.CpuSampler()
    assert s.sample(psutil) == (0.0, 0.0)              # first call: nothing to compare with
    end = time.perf_counter() + 0.5
    while time.perf_counter() < end:                   # keep one core busy
        pass
    out = {}
    t = threading.Thread(target=lambda: out.update(v=s.sample(psutil)))
    t.start()
    t.join()
    proc, system = out["v"]
    assert proc > 20.0                                 # about 100 % of one core, minus scheduling noise
    assert 0.0 < system <= 100.0
