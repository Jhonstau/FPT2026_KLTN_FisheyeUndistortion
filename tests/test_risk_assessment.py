"""Unit tests for the rule-based warning module (src/pipeline/warning/risk_assessment.py). No models needed."""
import numpy as np
import pytest

from warning.risk_assessment import Detection, RiskAssessor, RiskConfig, lanes_from_pipeline

W = H = 720


def lane(x_bottom, x_top, y_bottom=719, y_top=320, n=40):
    y = np.linspace(y_bottom, y_top, n)
    x = np.linspace(x_bottom, x_top, n)
    return {"points": np.stack([x, y], 1).tolist(), "confidence": 0.95}


def straight_road(shift=0.0):
    """Two lane lines of the ego lane; positive shift moves the road to the right (the car drifts left)."""
    return lanes_from_pipeline({"lanes": [lane(200 + shift, 330 + shift), lane(520 + shift, 390 + shift)]})


def run(assessor, frames, lanes_fn, dets_fn=lambda i: [], turn=None):
    out = []
    for i in range(frames):
        out.append(assessor.process(lanes_fn(i), dets_fn(i), frame_idx=i, t=i / 30.0, turn_signal=turn))
    return out


def new():
    return RiskAssessor(RiskConfig(frame_w=W, frame_h=H, fps=30.0))


def test_empty_road_is_safe():
    frames = run(new(), 30, lambda i: straight_road())
    assert all(f.level == "SAFE" for f in frames)
    assert frames[-1].lane  # an ego lane was found


def test_no_lanes_no_objects_is_safe():
    frames = run(new(), 10, lambda i: [])
    assert {f.level for f in frames} == {"SAFE"}


def test_fast_approaching_vehicle_in_path_gives_danger():
    def box(i):   # a car in the ego lane whose box grows 6 % per frame (time to collision well under 1.5 s)
        s = 40 * 1.06 ** i
        cx, bottom = 360, 470 + 0.4 * i
        return [Detection((cx - s / 2, bottom - 0.8 * s, cx + s / 2, bottom), "vehicle", 0.9, track_id=7)]
    frames = run(new(), 40, lambda i: straight_road(), box)
    levels = [f.level for f in frames]
    assert "DANGER" in levels
    assert levels[0] == "SAFE"          # debounce: never DANGER on the very first frame


def test_static_vehicle_is_not_a_collision_threat():
    def box(i):   # same size every frame: not approaching
        return [Detection((330, 420, 390, 470), "vehicle", 0.9, track_id=3)]
    frames = run(new(), 40, lambda i: straight_road(), box)
    assert "DANGER" not in [f.level for f in frames]


def test_vehicle_two_lanes_away_is_ignored():
    def box(i):   # approaching fast but far to the right, outside the ego lane and the adjacent lane
        s = 40 * 1.06 ** i
        return [Detection((690 - s, 440 - 0.8 * s, 690, 440), "vehicle", 0.9, track_id=4)]
    frames = run(new(), 40, lambda i: straight_road(), box)
    assert "DANGER" not in [f.level for f in frames]


def test_drift_across_the_line_gives_caution():
    frames = run(new(), 90, lambda i: straight_road(shift=4.0 * i))   # road moves right 4 px per frame
    assert any(f.level in ("CAUTION", "DANGER") for f in frames)


@pytest.mark.parametrize("turn", ["LEFT", "RIGHT"])
def test_turn_signal_is_accepted(turn):
    frames = run(new(), 5, lambda i: straight_road(), turn=turn)
    assert frames[-1].level in ("SAFE", "CAUTION", "DANGER")
