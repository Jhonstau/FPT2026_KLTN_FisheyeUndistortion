"""Integration tests of the dashboard HTTP API with a stub engine (no models, no GPU, runs in CI)."""
import io
import sys
import types

import pytest


class StubEngine:
    def __init__(self):
        self.controls = {"playing": False, "view": "compare", "precision": "fp32"}
        self.opened = []
        self.frames = {"source": b"", "fisheye": b"", "undistorted": b""}

    def snapshot(self):
        return {"status": {"state": "idle", "message": "No source open"}, "controls": dict(self.controls)}

    def open_source(self, kind, spec):
        self.opened.append((kind, spec))

    def set_controls(self, c):
        changed = {k: v for k, v in c.items() if k in self.controls and self.controls[k] != v}
        self.controls.update(changed)
        return changed

    def feedback_context(self, view=None):
        if view == "fisheye":
            raise RuntimeError("The fisheye version is not being processed")
        return {"undistorted": b"\xff\xd8stub"}, {"source": "stub.mp4", "video_t": 2.0,
                                                  "predicted": {"level": "SAFE", "lanes": 2, "vehicles": 1}}

    def metric_gauges(self):
        return [("dashboard_frames_processed_total", "frames", "counter", [({}, 12)])]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # dashboard_engine imports torch / ultralytics / the models; replace it with a light stand-in module
    fake = types.ModuleType("dashboard_engine")
    fake.Engine = StubEngine
    fake.OUTPUT_DIR = tmp_path
    fake.UPLOAD_DIR = tmp_path / "uploads"
    fake.RECORD_DIR = tmp_path / "recordings"
    fake.SAMPLE_VIDEO = tmp_path / "missing.mp4"
    fake.sample_video = lambda: fake.SAMPLE_VIDEO
    fake.missing_sample_message = lambda path: f"Missing {path.name} in {path.parent}"
    fake.BRANCHES = ("fisheye", "undistorted")
    fake.IMAGE_EXT = {".jpg", ".jpeg", ".png"}
    monkeypatch.setitem(sys.modules, "dashboard_engine", fake)
    sys.modules.pop("dashboard", None)
    import dashboard
    dashboard.engine = StubEngine()
    dashboard.app.config["TESTING"] = True
    yield dashboard.app.test_client(), dashboard
    sys.modules.pop("dashboard", None)


def test_index_and_health(client):
    c, _ = client
    assert c.get("/").status_code == 200
    r = c.get("/api/health")
    assert r.status_code == 200 and r.get_json()["ok"] is True


def test_control_changes_only_known_keys(client):
    c, d = client
    r = c.post("/api/control", json={"precision": "fp16", "nonsense": 1})
    assert r.get_json() == {"ok": True, "changed": ["precision"]}
    assert d.engine.controls["precision"] == "fp16"


def test_open_validates_input(client):
    c, d = client
    assert c.post("/api/open", json={"kind": "file", "spec": "Z:/no/such/file.mp4"}).status_code == 400
    assert c.post("/api/open", json={"kind": "camera", "spec": "abc"}).status_code == 400
    r = c.post("/api/open", json={"kind": "sample"})
    assert r.status_code == 400 and r.get_json()["error"].startswith("Missing missing.mp4 in ")
    assert c.post("/api/open", json={"kind": "camera", "spec": "0"}).status_code == 200
    assert d.engine.opened == [("camera", "0")]


def test_upload_accepts_video_and_image_rejects_other(client):
    c, d = client
    r = c.post("/api/upload", data={"file": (io.BytesIO(b"x"), "notes.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400
    r = c.post("/api/upload", data={"file": (io.BytesIO(b"x"), "frame.jpg")}, content_type="multipart/form-data")
    assert r.get_json()["kind"] == "image" and d.engine.opened[-1][0] == "image"
    r = c.post("/api/upload", data={"file": (io.BytesIO(b"x"), "clip.mp4")}, content_type="multipart/form-data")
    assert r.get_json()["kind"] == "video" and d.engine.opened[-1][0] == "file"


def test_feedback_history_roundtrip(client):
    c, _ = client
    r = c.post("/api/feedback", json={"rating": "up", "note": "ok", "truth": {"level": "SAFE"}})
    entry = r.get_json()["entry"]
    assert entry["rating"] == "up"
    assert c.get("/feedback/img/" + entry["images"]["undistorted"]).status_code == 200
    h = c.get("/api/history").get_json()
    assert h["summary"]["saved"] == 1 and h["summary"]["approval_pct"] == 100.0
    r = c.post("/api/history/" + entry["id"], json={"truth": {"level": "DANGER"}, "note": "missed"})
    assert r.get_json()["entry"]["truth"] == {"level": "DANGER"}
    assert c.post("/api/feedback", json={"rating": "meh"}).status_code == 400
    assert c.post("/api/feedback", json={"view": "fisheye"}).status_code == 400
    assert c.delete("/api/history/" + entry["id"]).get_json()["ok"] is True
    assert c.post("/api/history/nope", json={"note": "x"}).status_code == 404


def test_metrics_endpoint(client):
    c, _ = client
    c.get("/api/health")
    text = c.get("/metrics").get_data(as_text=True)
    assert "dashboard_frames_processed_total 12" in text
    assert 'dashboard_http_requests_total{endpoint="health",method="GET",status="200"}' in text


def test_api_docs_cover_every_route(client):
    c, dashboard = client
    assert c.get("/api/docs").status_code == 200
    spec = c.get("/api/openapi.json").get_json()
    assert spec["openapi"].startswith("3.")
    documented = {(p, m.upper()) for p, ops in spec["paths"].items() for m in ops}
    page_routes = {"/", "/static/{name}", "/api/docs"}          # the web page itself, not part of the API
    for rule in dashboard.app.url_map.iter_rules():
        path = rule.rule.replace("<path:", "{").replace("<", "{").replace(">", "}")
        path = path.replace("{fid}", "{id}")
        if path in page_routes:
            continue
        for method in rule.methods - {"HEAD", "OPTIONS"}:
            assert (path, method) in documented, f"{method} {path} is missing from openapi.json"
