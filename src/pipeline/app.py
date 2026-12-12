import sys
from pathlib import Path

from pipeline import (
    PROJECT_ROOT,
    find_sample_video,
    missing_sample_message,
    PipelinePredictor,
    Pipeline,
    ShowObjectFilter,
)

# usage: python src/pipeline/app.py [input video] [output video]
# default input: media/sample.mp4, or any video named sample_video (media/sample_video.mov, ...) when it is missing
VIDEO = Path(sys.argv[1]) if len(sys.argv) > 1 else find_sample_video()
if not VIDEO.is_file():
    sys.exit(missing_sample_message(VIDEO) if len(sys.argv) <= 1 else f"File not found: {VIDEO}")
OUTPUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJECT_ROOT / "outputs" / "output.mp4"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

optimal_thresholds = {
    "pedestrian": 0.3544,
    "bicycle": 0.1221,
    "motorcycle": 0.2893,
    "vehicle": 0.25,
}

# ---- Hai model suy luận độc lập: làn đường và phương tiện ----
predictor = PipelinePredictor(
    lane_thresh=0.8,         # ngưỡng sigmoid giữ 1 lane (chọn trên tập dev)
    lane_lmw=9,             # cửa sổ NMS 1D (cực đại địa phương) theo cột cho lane
    max_lane=0,             # số lane tối đa giữ lại, 0 = không giới hạn
    lane_num_points=100,     # số điểm sample trên mỗi đường cong Bézier
    obj_conf_thresh=optimal_thresholds,   # ngưỡng confidence riêng theo từng class object
)

# ---- ShowObjectFilter: OC-SORT -- bbox chỉ vẽ khi khớp vị trí (IoU) đủ 3 frame liên tục ----
show_object_filter = ShowObjectFilter(
    confirm_frames=3,        # số frame khớp liên tục (OC-SORT min_hits) để bbox được vẽ
    iou_match_thresh=0.3,    # IoU tối thiểu để OC-SORT ghép bbox với track cũ
    max_missed=10,            # số frame mất dấu liên tiếp tối đa (OC-SORT max_age) trước khi xoá track
    max_area_ratio=0.9,      # bbox chiếm > 90% diện tích khung hình -> bỏ
    max_height_ratio=0.9,    # bbox cao > 90% chiều cao khung hình -> bỏ
    min_bottom_ratio=0.50,   # đáy bbox nằm trong 15% phía trên ảnh (trời/nóc nhà, không phải làn đường) -> bỏ
    top_edge_ratio=0.05,     # cạnh trên bbox nằm trong 5% trên cùng ảnh -> bỏ
)

pipeline = Pipeline(
    predictor=predictor,
    show_object_filter=show_object_filter,
    lane_fill_hold_frames=10,   # làn 1 bên mất dấu: giữ nguyên vùng tô thêm 5 frame trước khi tắt hẳn (chống nhấp nháy)
    batch_size=4,          # số frame gộp lại trước khi đẩy vào model 1 lần
    output_fps=30,         # fps ghi video output -- cố định, không phụ thuộc fps thật của video nguồn
    draw_scale=0.6,        # vẽ trên canvas thu nhỏ theo tỉ lệ này rồi upscale lại (object/FPS, không áp dụng cho lane)
    line_thickness=2,      # độ dày nét vẽ object (px)
    lane_line_width=4,     # độ dày nét vẽ lane -- vẽ riêng, giống hệt FPT2026_KLTN/pipeline.py, không downscale
    show_window=True,      # hiện cửa sổ preview trong lúc chạy (nhấn 'q' để dừng sớm)
    enable_undistort=True,
    preview_size=(640, 640),
    crop_top_ratio=0.4,     # cắt bầu trời/nóc xe
    crop_bottom_ratio=0.0, # cắt viền đen 2 góc dưới do undistort FOV 150° không phủ hết khung vuông
    enable_warnings=True,
    turn_signal=None,       # Use "LEFT"/"RIGHT" or a per-frame (frame_idx, frame) callback.
    # "square" = the camera keeps its own aim, then the crop ratios above.
    # "virtual" = re-aim the camera along the driving direction and give each detector the framing it was trained
    # on (lanes 800x288, objects 1280x720); the crop ratios above are then not used.
    detector_view="square",
)
pipeline.run(str(VIDEO), str(OUTPUT))
