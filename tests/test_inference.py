"""Model inference pipeline: real checkpoints, real frames. Skipped when the checkpoints are not in the repo
(for example in CI); run locally with `pytest -m slow`."""
import numpy as np
import pytest

P = pytest.importorskip("pipeline", reason="full model stack (boxmot, ultralytics) not installed")

pytestmark = pytest.mark.slow
needs_ckpt = pytest.mark.skipif(not (P.DEFAULT_LANE_CKPT.exists() and P.DEFAULT_OBJECT_CKPT.exists()),
                                reason="lane / vehicle checkpoints not present")


@pytest.fixture(scope="module")
def predictor():
    return P.PipelinePredictor(lane_num_points=50, obj_conf_thresh=0.25)


def street_frame():
    import cv2
    video = P.find_sample_video()
    if not video.exists():
        pytest.skip("no sample video (media/sample.mp4 or media/sample_video.*)")
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(3000, n // 2))
    ok, fr = cap.read()
    side = min(fr.shape[:2])
    return cv2.resize(fr[:, :side], (640, 640))[256:]


@needs_ckpt
def test_predict_output_structure(predictor):
    out = predictor.predict_batch([np.zeros((384, 640, 3), np.uint8)] * 2)
    assert len(out) == 2
    for o in out:
        assert set(o) == {"lane", "object"}
        for lane in o["lane"]:
            assert 0.0 <= lane["confidence"] <= 1.0 and len(lane["points"]) == 50
        for obj in o["object"]:
            x1, y1, x2, y2 = obj["bbox"]
            assert x2 > x1 and y2 > y1 and obj["class_name"] in ("pedestrian", "bicycle", "motorcycle", "vehicle")


@needs_ckpt
def test_lane_model_is_resnet18_with_report_threshold(predictor):
    assert type(predictor.lane_model).__name__ == "BezierLaneNet"
    assert predictor.lane_thresh == 0.8
    assert 4.0e6 < sum(p.numel() for p in predictor.lane_model.parameters()) < 4.3e6


@needs_ckpt
def test_street_frame_finds_lanes(predictor):
    out = predictor.predict(street_frame())
    assert len(out["lane"]) >= 1


@needs_ckpt
@pytest.mark.gpu
def test_fp16_matches_fp32(predictor):
    img = street_frame()
    predictor.set_precision("fp32")
    a = predictor.predict(img)
    predictor.set_precision("fp16")
    b = predictor.predict(img)
    predictor.set_precision("fp32")
    assert len(a["lane"]) == len(b["lane"])
    assert abs(len(a["object"]) - len(b["object"])) <= 1


def test_undistorter_identity_shape():
    und = P.FisheyeUndistorter([0, 0, 0, 0, 200.0, 200.0, 320.0, 320.0], size=640)
    out = und(np.zeros((640, 640, 3), np.uint8))
    assert out.shape[2] == 3 and out.shape[0] > 0


def test_sample_video_falls_back_to_any_video_named_sample_video(tmp_path):
    preferred = tmp_path / "sample.mp4"
    assert P.find_sample_video(preferred) == preferred           # nothing there: reported as missing
    (tmp_path / "sample_video.txt").write_text("not a video")
    (tmp_path / "sample_video.MOV").write_bytes(b"")
    assert P.find_sample_video(preferred) == tmp_path / "sample_video.MOV"
    preferred.write_bytes(b"")
    assert P.find_sample_video(preferred) == preferred           # sample.mp4 itself wins when it exists
