import queue
import importlib
import importlib.util
import sys
import types
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent          # src/pipeline
SRC = ROOT.parent                                # src
PROJECT_ROOT = SRC.parent
for _p in (SRC, ROOT):          # ROOT ends up first, so "pipeline" is this module, not the folder
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from boxmot import OcSort

from undistortion.undistort import params_to_KD, build_undistort_maps, undistort_frame
from undistortion.lens_estimator import MODELS as FISHEYE_MODELS, DEFAULT_MODEL as DEFAULT_FISHEYE_MODEL, LensEstimator
from undistortion.virtual_view import VirtualViews, estimate_heading

DETECTOR_VIEWS = ("square", "virtual")
VIRTUAL_HORIZON_MARGIN = 0.20   # detector_view="virtual": object filter keeps boxes whose bottom is this far above the horizon

# src/pipeline/utils (lane decoding helpers copied from the lane detection code)
from utils.bezier_dataset import IMAGENET_MEAN, IMAGENET_STD
from utils.curve_utils import BezierSampler
from utils.lane_pruning import Lane_Pruning

# Lane model: BezierLaneNet ResNet-18 (test F1 0.845 at threshold 0.8).
# Checkpoints: models/<name>/<name>.pt, lens models models/<name>/<name>_seed<seed>.pt (see README, section 1). Lane model code: src/lane_detection/model.
MODELS_DIR = PROJECT_ROOT / "models"
LANE_MODEL_DIR = SRC / "lane_detection" / "model"
DEFAULT_LANE_CKPT = MODELS_DIR / "BezierLaneNet" / "BezierLaneNet.pt"
DEFAULT_LANE_THRESH = 0.8   # existence threshold picked on the dev set for this run (threshold_sweep_dev.csv)
DEFAULT_OBJECT_CKPT = MODELS_DIR / "YOLO26n_run2" / "YOLO26n_run2.pt"  # YOLO26n, the detector the dashboard uses
# Lens model: "OurModel" (default), "TinyCNN" or "SingleNet" (baselines), or an ablation of our model,
# see src/undistortion/lens_estimator.py

MEDIA_DIR = PROJECT_ROOT / "media"
DEFAULT_SAMPLE_VIDEO = MEDIA_DIR / "sample.mp4"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".wmv", ".flv", ".mpg", ".mpeg", ".ts"}


def find_sample_video(preferred: Path | str | None = None) -> Path:
    """The sample video used by the dashboard and app.py.

    `preferred` (DASHBOARD_SAMPLE_VIDEO, default media/sample.mp4) when that file exists; otherwise the first video
    named sample_video, with any extension (sample_video.mov, sample_video.MKV ...), in the folder of `preferred`
    or in media/. When there is none, `preferred` is returned anyway so the caller can report it as missing."""
    preferred = Path(preferred) if preferred else DEFAULT_SAMPLE_VIDEO
    if preferred.is_file():
        return preferred
    for folder in dict.fromkeys([preferred.parent, MEDIA_DIR]):
        if folder.is_dir():
            found = sorted(p for p in folder.iterdir() if p.is_file() and p.stem.lower() == "sample_video"
                           and p.suffix.lower() in VIDEO_EXTENSIONS)
            if found:
                return found[0]
    return preferred


def missing_sample_message(path: Path | str) -> str:
    """The error shown when the sample video is not there, e.g. "Missing sample.mp4 in D:/.../media"."""
    path = Path(path)
    return f"Missing {path.name} in {path.parent}"


def _load_lane_model(checkpoint: Path, device: torch.device):
    """Load BezierLaneNet ResNet-18 (src/lane_detection/model/bezierlanenet.py) and its checkpoint.

    src/lane_detection/model has no __init__.py and its name clashes with other `model` modules on
    sys.path, so it is mounted as a private package; its relative imports (.utils.*) still work.
    """
    pkg_name = "_pipeline_lane_r18"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(LANE_MODEL_DIR)]
        sys.modules[pkg_name] = pkg
    module = importlib.import_module(f"{pkg_name}.bezierlanenet")

    model = module.BezierLaneNet(backbone_name="resnet18", backbone_pretrained=False)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint_data.get("model", checkpoint_data) if isinstance(checkpoint_data, dict) else checkpoint_data
    state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}   # saved from a torch.compile'd model
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(profiling=True)   # profiling=True drops the training-only segmentation head


def _yolo_precision(half: bool) -> dict:
    """Newer ultralytics (8.4.17x) replaced predict(half=) with quantize=; older versions only know half=."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16 if half else 32}
    except ImportError:
        pass
    return {"half": half}


class FisheyeUndistorter:
    """Builds remap tables once per camera (params), then undistorts frames cheaply."""

    def __init__(self, params, size: int = 640, fov_deg: float = 150.0, f_new: float | None = None):
        self.size = size
        self.fov_deg = fov_deg
        self.f_new = f_new
        self.set_params(params)

    def set_params(self, params) -> None:
        """Recompute K/D and remap tables for a new parameter set."""
        self.params = params
        self.K, self.D = params_to_KD(params)
        self.map1, self.map2, self.Knew = build_undistort_maps(
            params, size=self.size, fov_deg=self.fov_deg, f_new=self.f_new
        )

    def undistort(self, frame):
        return undistort_frame(frame, self.map1, self.map2)

    __call__ = undistort


class PipelinePredictor:
    """Run independent lane and vehicle models and return detections in frame pixels."""

    INPUT_SIZE = (288, 800)   # H, W

    def __init__(self, lane_model=None, object_model=None,
                 lane_checkpoint: Path = DEFAULT_LANE_CKPT,
                 object_checkpoint: Path = DEFAULT_OBJECT_CKPT,
                 device=None, input_size=INPUT_SIZE, object_imgsz: int = 640,
                 lane_thresh: float = DEFAULT_LANE_THRESH, lane_lmw: int = 9, max_lane: int = 0,
                 lane_num_points: int = 50, obj_conf_thresh: float | dict = 0.25,
                 obj_conf_thresh_default: float = 0.25):
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.lane_model = lane_model or _load_lane_model(Path(lane_checkpoint), self.device)
        self.lane_model = self.lane_model.to(self.device).eval()

        if object_model is None:
            from ultralytics import YOLO
            object_model = YOLO(str(object_checkpoint))
        self.object_model = object_model
        self.object_imgsz = object_imgsz
        names = self.object_model.names
        self.class_names = names if isinstance(names, dict) else dict(enumerate(names))

        self.input_size = input_size
        self.lane_thresh = lane_thresh
        self.lane_lmw = lane_lmw
        self.max_lane = max_lane
        # obj_conf_thresh: 1 float dùng chung cho mọi class, HOẶC dict {class_name: threshold}
        # để mỗi class có ngưỡng riêng (vd tối ưu theo PR-curve/F1 trên tập val) -- class có tên
        # không nằm trong dict sẽ dùng `obj_conf_thresh_default`. Áp dụng ở `_objects_from_result`,
        # TRƯỚC mọi bước lọc khác, để detection của class có ngưỡng thấp không bị chặn nhầm.
        self.obj_conf_thresh = obj_conf_thresh
        self.obj_conf_thresh_default = obj_conf_thresh_default
        if isinstance(obj_conf_thresh, dict):
            self._obj_conf_thresh_by_id = {
                cls_id: obj_conf_thresh.get(name, obj_conf_thresh_default)
                for cls_id, name in self.class_names.items()
            }
        else:
            self._obj_conf_thresh_by_id = None

        self.sampler = BezierSampler(order=3, num_sample_points=lane_num_points).to(self.device)
        self._mean = torch.from_numpy(IMAGENET_MEAN)[:, None, None].to(self.device)
        self._std = torch.from_numpy(IMAGENET_STD)[:, None, None].to(self.device)

    def _preprocess_one(self, frame: np.ndarray, bgr: bool = True) -> torch.Tensor:
        """Giống `preprocess()` nhưng không thêm chiều batch -- dùng để ghép nhiều frame lại
        thành 1 tensor trước khi forward, thay vì gọi model từng frame một."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if bgr else frame
        h, w = self.input_size
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1)
        t = t.to(self.device).float().div_(255.0)
        return (t - self._mean) / self._std

    def preprocess(self, frame: np.ndarray, bgr: bool = True) -> torch.Tensor:
        return self._preprocess_one(frame, bgr=bgr).unsqueeze(0)

    def preprocess_batch(self, frames: list, bgr: bool = True) -> torch.Tensor:
        return torch.stack([self._preprocess_one(f, bgr=bgr) for f in frames])

    def _decode_lane(self, lane_out, b: int = 0):
        """sigmoid + NMS 1D (cực đại địa phương theo cột) + sample điểm Bézier, cho ảnh thứ `b`
        trong batch (NMS/pruning đã vector hoá theo batch dim, chỉ cắt kết quả cuối theo `b`)."""
        conf = lane_out["logits"].sigmoid()
        exist = conf > self.lane_thresh
        if self.lane_lmw > 0:
            _, mx = F.max_pool1d(conf.unsqueeze(1), self.lane_lmw, 1, (self.lane_lmw - 1) // 2,
                                 return_indices=True)
            mx = mx.squeeze(1)
            ar = torch.arange(conf.shape[1], device=conf.device).unsqueeze(0).expand_as(mx)
            exist = exist & (mx == ar)
        if self.max_lane:
            exist, _ = Lane_Pruning(exist, conf.clone(), self.max_lane)

        pts = self.sampler.get_sample_points(lane_out["curves"]).float().cpu().numpy()[b]  # Q x n x 2, [0,1]
        ctrl = lane_out["curves"].float().cpu().numpy()[b]  # Q x 4 x 2, [0,1]
        e, c = exist.cpu().numpy()[b], conf.float().cpu().numpy()[b]
        order = np.argsort(-c[e])
        return pts[e][order], ctrl[e][order], c[e][order]

    def _lanes_from_decoded(self, pts, ctrl, lane_conf, frame_shape: tuple) -> list:
        h0, w0 = frame_shape
        scale = np.array([w0, h0], dtype=np.float32)
        return [{"points": (p * scale).tolist(), "control_points": cp.tolist(), "confidence": float(c)}
                for p, cp, c in zip(pts, ctrl, lane_conf)]

    def _objects_from_result(self, result) -> list:
        objects = []
        if result.boxes is None:
            return objects
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf, cls in zip(boxes, confidences, class_ids):
            thresh = (self._obj_conf_thresh_by_id[cls] if self._obj_conf_thresh_by_id is not None
                      else self.obj_conf_thresh)
            if conf < thresh:
                continue
            objects.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": float(conf),
                "class_id": cls,
                "class_name": self.class_names.get(cls, str(cls)),
            })
        return objects

    # ------------------------------------------------------------ inference precision
    @property
    def precision(self) -> str:
        return "fp16" if getattr(self, "_half", False) else "fp32"

    def set_precision(self, precision: str) -> str:
        """'fp32' (default) or 'fp16'. FP16 runs both detectors in half precision on a CUDA GPU; on CPU it is
        ignored (PyTorch CPU kernels gain nothing from it). The lane model runs under CUDA autocast (FP16 maths, FP32
        weights kept, numerically sensitive ops stay FP32); YOLO26n uses ultralytics' own FP16 path."""
        self._half = precision == "fp16" and self.device.type == "cuda"
        return self.precision

    def _run_lanes(self, frames: list, bgr: bool = True) -> list:
        with torch.no_grad():
            x = self.preprocess_batch(frames, bgr=bgr)
            if getattr(self, "_half", False):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = self.lane_model(x)
                lane_out = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            else:
                lane_out = self.lane_model(x)
        lanes = []
        for b, frame in enumerate(frames):
            pts, ctrl, lane_conf = self._decode_lane(lane_out, b=b)
            lanes.append(self._lanes_from_decoded(pts, ctrl, lane_conf, frame.shape[:2]))
        return lanes

    def _run_objects(self, frames: list, bgr: bool = True) -> list:
        object_frames = frames if bgr else [cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) for frame in frames]
        results = self.object_model.predict(
            source=object_frames,
            imgsz=self.object_imgsz,
            conf=0.001,
            device=str(self.device),
            **_yolo_precision(getattr(self, "_half", False)),
            verbose=False,
        )
        return [self._objects_from_result(result) for result in results]

    def predict(self, frame: np.ndarray, bgr: bool = True) -> dict:
        return self.predict_batch([frame], bgr=bgr)[0]

    def predict_batch(self, frames: list, bgr: bool = True) -> list:
        """N frame -> 1 lần forward model (rẻ hơn gọi `predict()` N lần trên GPU: 1 lần chuyển
        dữ liệu lên device + 1 lần chạy kernel thay vì N lần). Trả về list dict cùng thứ tự
        `frames`, mỗi phần tử có shape giống hệt output của `predict()`."""
        if not frames:
            return []
        lane_predictions = self._run_lanes(frames, bgr=bgr)
        object_predictions = self._run_objects(frames, bgr=bgr)
        return [
            {"lane": lane, "object": objects}
            for lane, objects in zip(lane_predictions, object_predictions)
        ]

    def predict_views(self, lane_frames: list, object_frames: list, bgr: bool = True) -> list:
        """Like predict_batch, but each model gets its own picture of the same moment (detector_view="virtual"):
        lanes come back in pixels of `lane_frames`, objects in pixels of `object_frames`."""
        if not lane_frames:
            return []
        lane_predictions = self._run_lanes(lane_frames, bgr=bgr)
        object_predictions = self._run_objects(object_frames, bgr=bgr)
        return [
            {"lane": lane, "object": objects}
            for lane, objects in zip(lane_predictions, object_predictions)
        ]

    __call__ = predict


FullModelPredictor = PipelinePredictor        # same class; the docstrings below use this name


class ShowObjectFilter:
    """Quyết định bbox nào nên vẽ lên frame: theo dõi bằng OC-SORT (thư viện `boxmot`, không tự
    viết lại thuật toán), chỉ vẽ (`show=1`) detection khớp VỊ TRÍ liên tục đủ `confirm_frames`
    frame -- không còn bước lọc nào khác ngoài ngưỡng confidence per-class đã áp dụng sẵn trong
    `FullModelPredictor._objects_from_row` và loại bbox quá khổ (`max_area_ratio`, `max_height_ratio`).

    Thứ tự xử lý mỗi frame:
      1. Bỏ bbox có điểm giữa-đáy (bottom-center, chính là `(x2-x1)/2, y2`) nằm CAO HƠN
         `min_bottom_ratio` chiều cao khung hình (tính từ trên xuống) -- tức đáy bbox nằm trọn
         trong `min_bottom_ratio` phần trên của ảnh, nơi chỉ có trời/nóc nhà/cây chứ không có làn
         đường nào cả. Không xe nào bay ra khỏi làn đường, nên bbox kiểu này gần như chắc chắn là
         detection ma -- lọc bằng `y2 < min_bottom_ratio * h`, không quan tâm x vì chỉ cần biết
         "đáy bbox có chạm được xuống vùng có thể là đường hay không".
      2. Bỏ bbox có cạnh trên (`y1`) nằm trong `top_edge_ratio` phần trên cùng khung hình -- vd
         bbox lấn quá sát mép trên (thường là detect vỡ/cắt cụt object ở rìa ảnh, hoặc lan can/
         mái nhà bị nhận nhầm) -- lọc bằng `y1 < top_edge_ratio * h`.
      3. Bỏ bbox có diện tích > `max_area_ratio` diện tích khung hình, HOẶC chiều cao >
         `max_height_ratio` chiều cao khung hình (thường là lỗi detect -- bbox phủ gần hết ảnh).
      4. Bbox còn lại đưa thẳng vào `boxmot.OcSort` (Kalman vận tốc không đổi + so khớp IoU dựa
         trên quan sát thật gần nhất khi mất dấu -- observation-centric recovery -- + hướng di
         chuyển làm tiêu chí phụ -- observation-centric momentum; `per_class=True` để không ghép
         nhầm object khác hạng mục).
      5. `OcSort.update()` chỉ trả về track vừa khớp NGAY frame này (`time_since_update == 0`) và
         đã khớp VỊ TRÍ (IoU) liên tục >= `confirm_frames` lần kể từ lúc tạo (`min_hits` của thư
         viện) -- tức hàng nào xuất hiện trong kết quả trả về đã khớp đủ số frame liên tiếp, nên
         mọi hàng ở đây đều được đánh `show = 1`.

    Lưu ý: trong vài frame đầu của cả video (`frame_count <= confirm_frames`), boxmot nới lỏng
    điều kiện `confirm_frames` cho MỌI track (kể cả track vừa tạo) để tránh không có gì hiển thị
    lúc khởi động -- hành vi gốc của SORT/OC-SORT, không phải bug.
    """

    def __init__(self, confirm_frames: int = 3, iou_match_thresh: float = 0.3,
                 max_missed: int = 5, max_area_ratio: float = 0.8, max_height_ratio: float = 0.9,
                 min_bottom_ratio: float = 0.0, top_edge_ratio: float = 0.0, **ocsort_kwargs):
        self.max_area_ratio = max_area_ratio     # bbox chiếm > tỉ lệ này diện tích khung hình -> bỏ
        self.max_height_ratio = max_height_ratio # bbox cao > tỉ lệ này chiều cao khung hình -> bỏ
        self.min_bottom_ratio = min_bottom_ratio # đáy bbox nằm trong tỉ lệ này TỪ TRÊN xuống -> bỏ (0 = tắt)
        self.top_edge_ratio = top_edge_ratio     # cạnh trên bbox nằm trong tỉ lệ này TỪ TRÊN xuống -> bỏ (0 = tắt)
        self.tracker = OcSort(
            det_thresh=0.0,          # confidence đã lọc ở FullModelPredictor, không lọc lại
            min_hits=confirm_frames, # số frame khớp vị trí (IoU) liên tục để bbox được vẽ
            iou_threshold=iou_match_thresh,
            max_age=max_missed,
            per_class=True,
            **ocsort_kwargs,
        )

    def reset(self) -> None:
        self.tracker.reset()

    def update(self, objects: list[dict], frame_shape: tuple) -> list[dict]:
        """objects: output 'object' của `FullModelPredictor` cho 1 frame (bbox pixel gốc).
        `frame_shape`: (h, w) của frame, dùng để loại bbox quá khổ. Trả về list dict
        {'id','class_id','class_name','confidence','bbox','show'} -- chỉ gồm bbox đã khớp vị trí
        đủ `confirm_frames` frame liên tiếp (`show` luôn = 1)."""
        h, w = frame_shape
        if self.min_bottom_ratio > 0 and h > 0:
            min_y = self.min_bottom_ratio * h
            objects = [o for o in objects if o["bbox"][3] >= min_y]
        if self.top_edge_ratio > 0 and h > 0:
            top_y = self.top_edge_ratio * h
            objects = [o for o in objects if o["bbox"][1] >= top_y]
        frame_area = h * w
        if frame_area > 0:
            objects = [o for o in objects
                      if ((o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1])) / frame_area
                      <= self.max_area_ratio]
        if h > 0:
            objects = [o for o in objects
                      if (o["bbox"][3] - o["bbox"][1]) / h <= self.max_height_ratio]

        if objects:
            dets = np.array([[*o["bbox"], o["confidence"], o["class_id"]] for o in objects], dtype=np.float32)
        else:
            dets = np.empty((0, 6), dtype=np.float32)
        tracks = self.tracker.update(dets)   # M x 8: x1,y1,x2,y2,track_id,score,class_id,detection_index

        out = []
        for x1, y1, x2, y2, track_id, score, class_id, det_idx in tracks:
            out.append({
                "id": int(track_id),
                "class_id": int(class_id),
                "class_name": objects[int(det_idx)]["class_name"],
                "confidence": float(score),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "show": 1,
            })
        return out


class EgoLaneFiller:
    """Xác định + LÀM MƯỢT vùng làn đường xe đang chạy (2 lane gần tâm khung hình nhất, 1 trái 1
    phải trong số lane THÔ của `FullModelPredictor`) để tô màu. Lane detection không qua OC-SORT
    như object, dự đoán ĐỘC LẬP mỗi frame nên hay nhấp nháy (1 bên biến mất rồi có lại ngay frame
    sau) -- lớp này giữ nguyên lane cũ của bên vừa mất thêm `hold_frames` frame trước khi tắt hẳn,
    thay vì tắt/bật đúng theo từng frame model trả về.

    Mỗi frame (`update()`):
      1. So sánh toạ độ x tại điểm ĐÁY (y lớn nhất trong các điểm sample -- gần camera, đáng tin
         cậy nhất) của từng lane với tâm khung hình (`w / 2`): lane có x đáy < tâm VÀ gần tâm nhất
         -> `cur_left`; lane có x đáy >= tâm VÀ gần tâm nhất -> `cur_right`. Lane khác (thuộc phần
         đường xa hơn) bị bỏ qua -- chỉ quan tâm 2 biên của làn xe đang đi.
      2. Bên nào tìm được ở bước 1 -> cập nhật lane đang giữ + reset bộ đếm mất dấu về 0. Bên nào
         KHÔNG tìm được -> tăng bộ đếm mất dấu, nhưng CHƯA xoá lane đang giữ ngay -- chỉ xoá (tắt
         hẳn) khi bộ đếm > `hold_frames`, nhờ vậy 1-2 frame nhấp nháy không làm vùng tô biến mất.
      3. Cả 2 bên đều có (mới thấy hoặc đang trong thời gian giữ) -> polygon tô giữa 2 đường cong
         đó. Chỉ 1 bên có -> KÉO RỘNG vùng tô ra tới MÉP khung hình phía bên còn thiếu (mất biên
         trái -> tô tới `x=0`; mất biên phải -> tô tới `x=w`), vì không có căn cứ nào để đoán biên
         thiếu nằm ở đâu ngoài việc nó còn trong khung hình. Cả 2 bên đều không có (kể cả sau khi
         hết thời gian giữ) -> không tô gì (`update()` trả `None`).
    """

    def __init__(self, hold_frames: int = 5):
        self.hold_frames = hold_frames   # số frame giữ nguyên lane cũ sau khi 1 bên mất dấu, trước khi tắt hẳn
        self._left = None    # np.ndarray (N, 2) pixel, đã sort theo y -- lane trái đang giữ, hoặc None
        self._right = None
        self._missed_left = 0
        self._missed_right = 0

    def reset(self) -> None:
        self._left = None
        self._right = None
        self._missed_left = 0
        self._missed_right = 0

    @staticmethod
    def _sorted_points(points) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        return pts[np.argsort(pts[:, 1])]   # sort theo y tăng dần -- điểm cuối luôn là điểm đáy

    @staticmethod
    def _edge_line(ref: np.ndarray, edge_x: float) -> np.ndarray:
        """Biên thay thế khi chỉ xác định được 1 bên: đường thẳng đứng tại MÉP khung hình
        (`edge_x` = 0 hoặc `w`, tuỳ bên thiếu), cùng dải y với lane còn lại (để ghép thành polygon
        khép kín hợp lệ)."""
        line = ref.copy()
        line[:, 0] = edge_x
        return line

    def update(self, lanes: list, frame_shape: tuple):
        """lanes: output THÔ 'lane' của `FullModelPredictor` cho 1 frame (points đã ở pixel).
        Trả về polygon (M x 2 float32, pixel) để `_fill_ego_lane` tô -- nối lane trái (trên->dưới)
        với lane phải đảo ngược (dưới->trên) thành 1 vòng khép kín -- hoặc `None` nếu không có gì
        để tô."""
        h, w = frame_shape
        center_x = w / 2.0

        cur_left, cur_right = None, None
        best_left_x, best_right_x = -np.inf, np.inf
        for lane in lanes:
            pts = self._sorted_points(lane["points"])
            if len(pts) < 2:
                continue
            bottom_x = float(pts[-1, 0])   # điểm đáy = tin cậy nhất (gần camera)
            if bottom_x < center_x:
                if bottom_x > best_left_x:
                    best_left_x, cur_left = bottom_x, pts
            else:
                if bottom_x < best_right_x:
                    best_right_x, cur_right = bottom_x, pts

        if cur_left is not None:
            self._left, self._missed_left = cur_left, 0
        else:
            self._missed_left += 1
            if self._missed_left > self.hold_frames:
                self._left = None

        if cur_right is not None:
            self._right, self._missed_right = cur_right, 0
        else:
            self._missed_right += 1
            if self._missed_right > self.hold_frames:
                self._right = None

        left, right = self._left, self._right
        if left is None and right is None:
            return None
        if left is None:
            left = self._edge_line(right, 0.0)   # thiếu biên trái -> kéo tới mép trái khung hình
        if right is None:
            right = self._edge_line(left, float(w))   # thiếu biên phải -> kéo tới mép phải khung hình

        return np.concatenate([left, right[::-1]], axis=0)


def _build_color_palette(n: int = 32) -> np.ndarray:
    """LUT màu cho track ID: chuyển HSV -> BGR đúng 1 LẦN lúc khởi tạo (n màu dàn đều theo hue),
    tra theo chỉ số mỗi frame thay vì tính lại HSV->RGB/normalize."""
    hsv = np.zeros((1, n, 3), dtype=np.uint8)
    hsv[0, :, 0] = np.linspace(0, 179, n, endpoint=False).astype(np.uint8)
    hsv[0, :, 1] = 200
    hsv[0, :, 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0]   # n x 3 uint8


# Màu vẽ lane, khớp FPT2026_KLTN/pipeline.py::draw_lanes (BGR)
LANE_COLOR = (0, 0, 255)     # đỏ -- đường cong lane
CTRL_COLOR = (255, 0, 0)     # xanh dương -- 4 control point Bézier

LANE_FILL_COLOR = (0, 255, 0)   # xanh lá (BGR) -- vùng làn đường xe đang chạy (EgoLaneFiller)
LANE_FILL_ALPHA = 0.35


def _fill_ego_lane(img: np.ndarray, poly: np.ndarray, color: tuple = LANE_FILL_COLOR,
                   alpha: float = LANE_FILL_ALPHA) -> np.ndarray:
    """Tô bán trong suốt vùng `poly` (polygon khép kín, pixel, từ `EgoLaneFiller.update`) lên
    `img` -- vẽ đặc lên bản sao (`overlay`) rồi `addWeighted` trên TOÀN ẢNH thay vì blend thủ công
    theo ROI như `_draw_label`: đơn giản hơn mà kết quả giống hệt, vì phần ngoài polygon của
    `overlay` giống hệt `img` nên addWeighted không đổi giá trị ở đó."""
    overlay = img.copy()
    pts = np.clip(poly, -1e5, 1e5).astype(np.int32)
    cv2.fillPoly(overlay, [pts], color, cv2.LINE_AA)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def _dashed_polyline(img: np.ndarray, pts: np.ndarray, color: tuple, thickness: int = 1,
                     dash: int = 9, gap: int = 6) -> None:
    """Nối các điểm bằng nét đứt (cv2 không có nét đứt sẵn) -- cùng thuật toán
    `dashed_polyline` của FPT2026_KLTN/pipeline.py: cắt từng đoạn về trong khung bằng
    `cv2.clipLine` trước khi chia nét, để control point nằm xa ngoài ảnh không làm số nét
    phải vẽ phình ra."""
    h, w = img.shape[:2]
    pts = np.clip(pts, -1e5, 1e5).astype(np.int32)
    for a, b in zip(pts[:-1], pts[1:]):
        ok, a, b = cv2.clipLine((0, 0, w, h), tuple(a.tolist()), tuple(b.tolist()))
        if not ok:
            continue
        a, b = np.float32(a), np.float32(b)
        d = float(np.hypot(*(b - a)))
        if d < 1e-3:
            continue
        for s in np.arange(0.0, d, dash + gap):
            p = a + (b - a) * (s / d)
            q = a + (b - a) * (min(s + dash, d) / d)
            cv2.line(img, tuple(p.astype(np.int32).tolist()), tuple(q.astype(np.int32).tolist()),
                     color, thickness, cv2.LINE_AA)


def _draw_control_points(img: np.ndarray, ctrl: np.ndarray, color: tuple = CTRL_COLOR,
                         lw: int = 2, ms: int = 5) -> None:
    """4 control point Bézier của 1 lane: nối P0->P1->P2->P3 bằng nét đứt + đánh dấu từng điểm.
    P0/P3 (đầu/cuối, luôn nằm trên đường cong) chấm tròn đặc; P1/P2 (điểm điều khiển, thường lệch
    khỏi đường cong) ô vuông rỗng -- cùng quy ước `draw_control_points` của
    FPT2026_KLTN/pipeline.py."""
    _dashed_polyline(img, ctrl, color, lw)
    for k, (x, y) in enumerate(np.clip(ctrl, -1e5, 1e5).astype(np.int32).tolist()):
        if k in (0, len(ctrl) - 1):
            cv2.circle(img, (x, y), ms, color, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x - ms, y - ms), (x + ms, y + ms), color, lw, cv2.LINE_AA)


def _draw_lanes(img: np.ndarray, lanes: list, line_width: int = 4, show_conf: bool = True,
                show_ctrl: bool = True, lane_color: tuple = LANE_COLOR,
                ctrl_color: tuple = CTRL_COLOR) -> np.ndarray:
    """Vẽ lane -- PHỎNG LẠI Y HỆT `draw_lanes` của FPT2026_KLTN/pipeline.py, không cache/LUT
    màu/downscale như phần vẽ object của lớp `Pipeline`: vẽ trực tiếp lên `img` mỗi frame bằng
    cv2 thuần (polylines/putText/circle/rectangle), chấp nhận đánh đổi để hình vẽ giống hệt bản
    gốc thay vì tối ưu tốc độ. `lanes`: list dict đã lọc sẵn `show=1` (khác bản gốc nhận nguyên
    `result["lanes"]` -- ở đây lọc trước khi gọi vì lớp `Pipeline` đã tự quản lý lifecycle riêng)."""
    img = img.copy()
    h, w = img.shape[:2]
    for lane in lanes:
        p = np.asarray(lane["points"], np.float32)
        p = p[(p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)]
        if len(p) >= 2:
            cv2.polylines(img, [p.astype(np.int32)], False, lane_color, line_width, cv2.LINE_AA)
            if show_conf:
                j = int(p[:, 1].argmax())
                cv2.putText(img, f"{lane['confidence']:.2f}",
                           (int(p[j, 0]) - 18, min(int(p[j, 1]) + 22, h - 6)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, lane_color, 2, cv2.LINE_AA)
        if show_ctrl and len(lane.get("control_points", [])):
            _draw_control_points(img, np.asarray(lane["control_points"], np.float32), ctrl_color)
    return img


class _VizWorker(threading.Thread):
    """Vẽ + ghi video + hiển thị preview trên 1 THREAD RIÊNG, đọc từ hàng đợi -- để vòng lặp
    inference (nặng nhất, chạy GPU) không phải đợi encode video/`cv2.imshow` (I/O, CPU).

    `queue` có `maxsize` giới hạn để tạo backpressure: nếu vẽ/ghi chậm hơn inference, luồng
    chính sẽ tự chặn ở `push()` thay vì hàng đợi phình to vô hạn trong bộ nhớ.
    """

    def __init__(self, draw_fn, writer: cv2.VideoWriter, show_window: bool, window_name: str,
                 preview_size: tuple = (640, 360), maxsize: int = 8, fps_window: int = 30):
        super().__init__(daemon=True)
        self.draw_fn = draw_fn
        self.writer = writer
        self.show_window = show_window
        self.window_name = window_name
        self.preview_size = preview_size   # chỉ resize riêng cho cửa sổ preview, không đụng tới `vis` ghi video
        self.queue = queue.Queue(maxsize=maxsize)
        self.stop_requested = threading.Event()
        self._frame_times: deque = deque(maxlen=fps_window)   # FPS trung bình trượt để hiển thị HUD

    def push(self, frame: np.ndarray, lanes: list, objects: list, fill_poly=None, risk=None) -> None:
        self.queue.put((frame, lanes, objects, fill_poly, risk))

    def _fps(self, now: float) -> float:
        if not self._frame_times:
            return 0.0
        span = now - self._frame_times[0]
        return len(self._frame_times) / span if span > 0 else 0.0

    def run(self) -> None:
        if self.show_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, *self.preview_size)
        while True:
            item = self.queue.get()
            if item is None:
                break
            frame, lanes, objects, fill_poly, risk = item
            now = time.perf_counter()
            fps = self._fps(now)
            self._frame_times.append(now)
            vis = self.draw_fn(frame, lanes, objects, fill_poly=fill_poly, fps=fps, risk=risk)
            self.writer.write(vis)
            if self.show_window:
                preview = cv2.resize(vis, self.preview_size, interpolation=cv2.INTER_LINEAR)
                cv2.imshow(self.window_name, preview)
                # tất cả lệnh GUI của cv2 (imshow/waitKey) chỉ gọi trong thread này -- HighGUI
                # không đảm bảo an toàn khi gọi xen kẽ từ nhiều thread khác nhau
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.stop_requested.set()

    def close(self) -> None:
        self.queue.put(None)
        self.join()
        if self.show_window:
            cv2.destroyWindow(self.window_name)


class Pipeline:
    """Kết hợp toàn bộ: undistort fisheye -> hai predictor độc lập (lane và xe) -> vẽ video.
    `batch_size` frame/lần forward) -> `ShowObjectFilter` (OC-SORT, chỉ vẽ bbox khớp vị trí đủ
    3 frame liên tiếp) -> vẽ lên frame -> ghi video output, đồng thời hiển thị cửa sổ preview
    trong lúc chạy. Đường cong lane vẽ ra KHÔNG qua bước lọc/theo dõi nào -- vẽ TOÀN BỘ lane model
    dự đoán mỗi frame, y hệt output thô của `FullModelPredictor`; RIÊNG vùng tô màu làn đang chạy
    thì có qua `ego_lane_filler` (theo dõi trạng thái xuyên frame, xem bên dưới) để đỡ nhấp nháy.

    `enable_undistort=False`: bỏ hẳn bước crop-vuông + undistort, dùng thẳng frame gốc (đúng
    kích thước input) cho phần còn lại của pipeline -- dùng khi video KHÔNG phải quay từ camera
    fisheye (vd `test_model.mp4` không khớp camera của model fisheye) hoặc đã tự undistort từ
    trước. `undistorter`/`fisheye_model`/`fisheye_samples` bị bỏ qua khi tắt.

    `enable_undistort=True` (mặc định): nếu không đưa sẵn `undistorter`, `run()` tự DÙNG MODEL để
    dò tham số fisheye (camera cố định trong 1 video) -- lấy mẫu `fisheye_samples` frame dàn đều
    dọc video, suy luận bằng `LensEstimator` (model `fisheye_model`, mặc định MobileViTv2) rồi lấy
    median đường cong ống kính cho ổn định -- tái dùng nguyên
    `LensEstimator.predict_median` (tự lo preprocess + batch + median) và `FisheyeUndistorter`/
    `params_to_KD`/`build_undistort_maps`/`undistort_frame` đã có, không viết lại logic dò/hiệu
    chỉnh. fx/fy/cx/cy do `predict_median(..., scale_to=side)` tự scale từ domain train (640px)
    sang đúng độ phân giải frame thật; k1..k4 không đổi vì là hệ số góc, không phụ thuộc độ phân giải.

    `cv2.fisheye` (và cả `distort.py` lúc tạo dữ liệu train) quy ước làm việc trên ảnh VUÔNG, nên
    khi bật undistort, frame không vuông sẽ bị CROP GIỮA về hình vuông cạnh `min(w, h)` trước khi
    đưa vào cả bước dò tham số lẫn undistort -- áp dụng luôn cho mọi bước sau đó (detect/lọc/vẽ/
    video output), nên kích thước video ra sẽ khác kích thước video vào. Muốn bỏ qua bước tự dò
    (vd đã biết tham số camera từ trước, hoặc muốn cố định camera qua nhiều lần `run()` khác
    nhau), tự dựng `FisheyeUndistorter(params, ...)` rồi truyền vào `undistorter=`.

    Việc gộp batch chỉ áp dụng cho forward model (phần nặng, hưởng lợi nhiều nhất từ chạy song
    song trên GPU); theo dõi vị trí OC-SORT (`ShowObjectFilter`, có trạng thái xuyên frame) và vẽ
    vẫn xử lý TUẦN TỰ từng frame theo đúng thứ tự thời gian sau khi có kết quả cả batch.

    `ego_lane_filler` (`EgoLaneFiller`, cũng có trạng thái xuyên frame giống `ShowObjectFilter`):
    mỗi frame tô bán trong suốt (`lane_fill_color`/`lane_fill_alpha`) vùng làn đường xe đang chạy
    -- 2 lane THÔ gần tâm khung hình nhất (1 trái 1 phải). Vì lane không qua OC-SORT nên hay nhấp
    nháy theo frame; `lane_fill_hold_frames` (mặc định của `EgoLaneFiller` khi không tự truyền
    `ego_lane_filler`) giữ nguyên lane cũ của bên vừa mất thêm N frame trước khi tắt hẳn, để vùng
    tô không nhấp nháy theo. Nếu tại 1 thời điểm chỉ xác định được 1 bên (trái hoặc phải), vùng tô
    KÉO RỘNG tới MÉP khung hình phía bên còn thiếu thay vì dừng lại giữa ảnh. Xem thêm docstring
    `EgoLaneFiller`.

    `crop_top_ratio`/`crop_bottom_ratio` (mỗi cái 0.0-1.0, tổng phải < 1): cắt bỏ N% phần
    trên/dưới ảnh (bầu trời/nóc xe/watermark...) NGAY SAU khi đọc frame (và sau undistort nếu có),
    TRƯỚC khi đưa vào `FullModelPredictor` -- model (và mọi bước sau: lọc, vẽ, video output) CHỈ
    thấy phần ảnh còn lại sau khi cắt, không bao giờ nhận frame gốc chưa cắt. Video/preview ra vì
    vậy cũng thấp hơn input đúng `h * (crop_top_ratio + crop_bottom_ratio)`.

    `preview_size`: kích thước cố định của cửa sổ preview (mặc định 640x360) -- chỉ resize ảnh
    hiển thị, KHÔNG ảnh hưởng độ phân giải video ghi ra.

    Vẽ lane bằng `_draw_lanes` -- PHỎNG LẠI Y HỆT `FPT2026_KLTN/pipeline.py::draw_lanes` (dự án
    tham khảo khác, không import trực tiếp vì nằm ngoài repo này), CHỦ ĐỘNG KHÔNG áp dụng tối ưu
    vẽ của lớp này (không downscale, không downsample điểm, không cache/LUT màu) để hình vẽ giống
    hệt bản gốc: đường cong màu đỏ cố định (`LANE_COLOR`) vẽ trực tiếp lên frame full-res mỗi
    frame + nhãn confidence "x.xx" cạnh điểm gần đáy ảnh nhất + 4 control point Bézier nối nét đứt
    màu xanh dương (`CTRL_COLOR`), P0/P3 chấm tròn đặc còn P1/P2 ô vuông rỗng. `lane_line_width`
    (mặc định 4, khác `line_thickness` dùng cho object) khớp mặc định của bản gốc.

    FPS hiện ở góc trên-trái (`_draw_fps`, trung bình trượt theo `_VizWorker._frame_times`, tính
    trên throughput thật của cả pipeline chứ không chỉ vẽ) -- phần này VẪN dùng cache như bên dưới.

    Tối ưu khi vẽ OBJECT/FPS/vùng tô ego-lane (áp dụng trong `_draw_frame`/`_draw_label`, xem thêm
    ở đó -- KHÔNG áp dụng cho lane, xem trên):
      - `draw_scale < 1.0`: downscale frame trước khi vẽ, upscale lại sau -- mọi phép vẽ
        (rectangle/text/fillPoly vùng ego-lane) đều rẻ hơn theo đúng tỉ lệ số pixel giảm.
      - `line_thickness` nhỏ (mặc định 2) thay vì 5-10.
      - Màu tra từ LUT tính 1 lần (`_build_color_palette`) + cache theo (loại, id) trong
        `_id_colors` -- không tính HSV->RGB mỗi frame, không tính lại màu cho ID đã thấy.
      - Nhãn text (class + confidence) được RENDER SẴN 1 LẦN cho mỗi (nội dung, màu, cỡ chữ) rồi
        dán lại bằng slicing (`_label_cache`/`_get_label_sprite`) thay vì gọi `cv2.putText` mỗi
        frame cho nhãn lặp lại; confidence làm tròn 1 chữ số thập phân để tăng tỉ lệ cache trúng.
      - Nền nhãn blend bằng slicing trực tiếp (`roi = roi*a + sprite*(1-a)`), không `cv2.addWeighted`.

    `run()` tự mở/đóng video input-output và cửa sổ preview; nhấn phím 'q' trong cửa sổ preview
    để dừng sớm.

    `detector_view` (only with enable_undistort=True) chooses the picture the frozen detectors get:
      - "square" (default): centre square -> undistortion that keeps the camera's own aim ->
        crop_top_ratio / crop_bottom_ratio cut. Both detectors and the output video use that picture.
      - "virtual": the camera is re-aimed along the driving direction (found once per video from optical flow,
        src/undistortion/virtual_view.py) and each detector gets a view at the shape it was trained on:
        lanes `lane_view_size` (800 x 288, CULane-like, horizon at 40%), objects `object_view_size` (16:9,
        BDD100K-like, horizon at 45%), both rendered from the full original frame. The crop ratios are not used
        (the views are framed already); the output video, warnings and ego-lane fill use the object view, and lane
        points are moved onto it. The object filter's min_bottom_ratio is lowered to the horizon minus
        VIRTUAL_HORIZON_MARGIN if it is higher, because a car on the road always has its bottom below the horizon;
        its top_edge_ratio and max_height_ratio rules are switched off, because a near truck touches the top edge
        and fills the height of this view.
    """

    def __init__(self, predictor: PipelinePredictor = None,
                 lane_model=None, object_model=None,
                 lane_checkpoint: Path = DEFAULT_LANE_CKPT,
                 object_checkpoint: Path = DEFAULT_OBJECT_CKPT,
                 enable_undistort: bool = True, undistorter: FisheyeUndistorter = None,
                 fisheye_model: str = DEFAULT_FISHEYE_MODEL,
                 fisheye_predictor: LensEstimator = None, fisheye_samples: int = 40,
                 show_object_filter: ShowObjectFilter = None,
                 ego_lane_filler: EgoLaneFiller = None, lane_fill_hold_frames: int = 5,
                 lane_fill_color: tuple = LANE_FILL_COLOR, lane_fill_alpha: float = LANE_FILL_ALPHA,
                 batch_size: int = 4, crop_top_ratio: float = 0.0, crop_bottom_ratio: float = 0.0,
                 output_fps: float = 30.0,
                 draw_scale: float = 0.6, line_thickness: int = 2, lane_line_width: int = 4,
                 show_window: bool = True, window_name: str = "Pipeline",
                 preview_size: tuple = (640, 360), enable_warnings: bool = True,
                 turn_signal=None, detector_view: str = "square",
                 lane_view_size: tuple = (800, 288), lane_view_hfov: float = 80.0, lane_view_horizon: float = 0.40,
                 object_view_size: tuple = (1280, 720), object_view_hfov: float = 100.0,
                 object_view_horizon: float = 0.45, heading_pairs: int = 60):
        if detector_view not in DETECTOR_VIEWS:
            raise ValueError(f"detector_view phải là 1 trong {DETECTOR_VIEWS}, nhận {detector_view!r}")
        if undistorter is not None and not isinstance(undistorter, FisheyeUndistorter):
            raise TypeError(
                "undistorter phải là 1 instance FisheyeUndistorter (hoặc None), không phải "
                f"{type(undistorter).__name__} -- cần tham số hiệu chỉnh fisheye thật "
                "([k1,k2,k3,k4,fx,fy,cx,cy]) để dựng, ví dụ FisheyeUndistorter(params)."
            )
        if not 0.0 <= crop_top_ratio < 1.0:
            raise ValueError(f"crop_top_ratio phải trong [0, 1), nhận {crop_top_ratio}")
        if not 0.0 <= crop_bottom_ratio < 1.0:
            raise ValueError(f"crop_bottom_ratio phải trong [0, 1), nhận {crop_bottom_ratio}")
        if crop_top_ratio + crop_bottom_ratio >= 1.0:
            raise ValueError(
                f"crop_top_ratio + crop_bottom_ratio phải < 1, nhận "
                f"{crop_top_ratio} + {crop_bottom_ratio} = {crop_top_ratio + crop_bottom_ratio}"
            )

        self.predictor = predictor or PipelinePredictor(
            lane_model=lane_model,
            object_model=object_model,
            lane_checkpoint=lane_checkpoint,
            object_checkpoint=object_checkpoint,
        )
        self.enable_undistort = enable_undistort   # False -> bỏ hẳn bước crop-vuông + undistort, dùng frame gốc
        self.undistorter = undistorter         # None (và enable_undistort=True) -> run() tự dò bằng model rồi dựng
        if fisheye_model is not None and fisheye_model not in FISHEYE_MODELS:
            raise ValueError(f"fisheye_model phải là 1 trong {list(FISHEYE_MODELS)}, nhận {fisheye_model!r}")
        self.fisheye_model = fisheye_model     # model ước lượng ống kính (None khi tắt undistort)
        self.fisheye_samples = fisheye_samples # số frame lấy mẫu dọc video để suy luận camera (cố định/video)
        self._fisheye_predictor = fisheye_predictor  # có thể truyền model đã nạp sẵn
        self.show_object_filter = show_object_filter or ShowObjectFilter()
        self.ego_lane_filler = ego_lane_filler or EgoLaneFiller(hold_frames=lane_fill_hold_frames)
        self.lane_fill_color = lane_fill_color
        self.lane_fill_alpha = lane_fill_alpha
        self.batch_size = batch_size
        self.crop_top_ratio = crop_top_ratio   # cắt bỏ N% phần trên ảnh TRƯỚC khi detect (vd bầu trời/nóc xe)
        self.crop_bottom_ratio = crop_bottom_ratio   # cắt bỏ N% phần dưới ảnh TRƯỚC khi detect (vd nóc xe/logo/watermark)
        self.output_fps = output_fps           # fps ghi video output -- CỐ ĐỊNH, không phụ thuộc fps nguồn
        self.draw_scale = draw_scale
        self.line_thickness = line_thickness
        self.lane_line_width = lane_line_width   # riêng cho _draw_lanes, khớp mặc định bản gốc
        self.show_window = show_window
        self.window_name = window_name
        self.preview_size = preview_size       # kích thước cửa sổ preview, không liên quan tới video ghi ra
        self.enable_warnings = enable_warnings
        self.turn_signal = turn_signal
        self.detector_view = detector_view
        self.view_settings = dict(lane_size=tuple(lane_view_size), lane_hfov=lane_view_hfov,
                                  lane_horizon=lane_view_horizon, object_size=tuple(object_view_size),
                                  object_hfov=object_view_hfov, object_horizon=object_view_horizon)
        self.heading_pairs = heading_pairs
        self.virtual_views = None              # VirtualViews built in run() when detector_view == "virtual"
        self._risk_assessor = None
        self._risk_frame_idx = 0

        self._palette = _build_color_palette()
        self._id_colors: dict = {}
        self._label_cache: dict = {}

    def _crop(self, frame: np.ndarray) -> np.ndarray:
        """Cắt bỏ `crop_top_ratio` phía trên + `crop_bottom_ratio` phía dưới, cả 2 tính theo
        chiều cao GỐC của `frame` (không phải chiều cao còn lại sau khi cắt top), để 2 tỉ lệ độc
        lập với nhau -- vd `crop_top_ratio=0.4, crop_bottom_ratio=0.1` luôn giữ đúng 50% phần giữa
        bất kể thứ tự áp dụng."""
        if not self.crop_top_ratio and not self.crop_bottom_ratio:
            return frame
        h = frame.shape[0]
        top = int(h * self.crop_top_ratio)
        bottom = h - int(h * self.crop_bottom_ratio)
        return frame[top:bottom]

    def _default_undistorter(self, cap: cv2.VideoCapture, frame_w: int, frame_h: int) -> FisheyeUndistorter:
        """Tự dò tham số fisheye bằng model (`LensEstimator`) thay vì calibration thủ công:
        camera cố định trong 1 video nên lấy mẫu `fisheye_samples` frame dàn đều dọc video, suy luận
        rồi lấy MEDIAN cho ổn định -- tái dùng nguyên `LensEstimator.predict_median` (đã tự lo
        preprocess + batch + median) thay vì viết lại vòng lặp đó."""
        side = min(frame_w, frame_h)
        x0, y0 = (frame_w - side) // 2, (frame_h - side) // 2

        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        idxs = np.linspace(0, max(n_total - 1, 0), min(self.fisheye_samples, n_total)).astype(int)
        pos0 = cap.get(cv2.CAP_PROP_POS_FRAMES)   # trả cap về đúng chỗ sau khi lấy mẫu xong

        frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                frames.append(frame[y0:y0 + side, x0:x0 + side])
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos0)
        if not frames:
            raise IOError("không đọc được frame nào để dò tham số fisheye")

        if self._fisheye_predictor is None:
            self._fisheye_predictor = LensEstimator(self.fisheye_model or DEFAULT_FISHEYE_MODEL)
        pdict = self._fisheye_predictor.predict_median(frames, scale_to=side)
        params = [pdict[c] for c in ("k1", "k2", "k3", "k4", "fx", "fy", "cx", "cy")]
        f_new = (params[4] + params[5]) / 2.0   # tiêu cự model dự đoán thật, tránh co ảnh về 1 chấm nhỏ
        return FisheyeUndistorter(params, size=side, f_new=f_new)

    def reset(self) -> None:
        self.show_object_filter.reset()
        self.ego_lane_filler.reset()
        self._id_colors = {}

    # ---------- vẽ ----------

    def _color_for(self, key) -> tuple:
        """`key` gồm cả loại (lane/obj) để ID trùng số giữa 2 loại không lỡ trùng màu. Gán màu
        theo THỨ TỰ THẤY LẦN ĐẦU, cache lại -- không bao giờ tính lại cho cùng 1 key."""
        color = self._id_colors.get(key)
        if color is None:
            color = tuple(int(c) for c in self._palette[len(self._id_colors) % len(self._palette)])
            self._id_colors[key] = color
        return color

    def _get_label_sprite(self, text: str, color: tuple, scale: float) -> tuple:
        key = (text, color, scale)
        cached = self._label_cache.get(key)
        if cached is not None:
            return cached
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        pad = 3
        sprite = np.full((th + baseline + 2 * pad, tw + 2 * pad, 3), color, dtype=np.uint8)
        cv2.putText(sprite, text, (pad, th + pad), cv2.FONT_HERSHEY_SIMPLEX, scale,
                   (255, 255, 255), 1, cv2.LINE_AA)
        result = (sprite, sprite.shape[1], sprite.shape[0])
        self._label_cache[key] = result
        return result

    def _draw_label(self, img: np.ndarray, x: int, y: int, text: str, color: tuple,
                    scale: float = 0.5) -> None:
        """Dán sprite nhãn đã cache lên `img` bằng slicing + blend trực tiếp thay vì addWeighted.

        `x`/`y` (góc trên-trái bbox) có thể âm hoặc vượt biên ảnh (bbox sát cạnh frame, đặc biệt
        sau khi Kalman làm mượt) -- phải kẹp toạ độ đích trong `img` VÀ cắt đúng phần tương ứng
        trên sprite, không được để index âm lọt vào slicing (numpy hiểu ngược thành đếm từ cuối
        mảng, gây lệch shape/vẽ sai vị trí thay vì báo lỗi rõ ràng)."""
        sprite, w, h = self._get_label_sprite(text, color, scale)
        img_h, img_w = img.shape[:2]
        y = max(y, h)          # no room above the box (it touches the top edge): put the label just inside it

        x0, y0 = max(0, x), max(0, y - h)
        x1, y1 = min(img_w, x + w), min(img_h, y)
        if x1 <= x0 or y1 <= y0:
            return

        sx0, sy0 = x0 - x, y0 - (y - h)
        s = sprite[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi.astype(np.float32) * 0.25 + s.astype(np.float32) * 0.75).astype(np.uint8)

    def _draw_status(self, canvas: np.ndarray, fps: float, risk=None) -> None:
        """Draw FPS and risk alerts together, listing each active danger on its own row."""
        level = getattr(risk, "level", "SAFE") if risk is not None else "DISABLED"
        colors = {"SAFE": (60, 160, 60), "CAUTION": (0, 170, 230), "DANGER": (0, 0, 220),
                  "DISABLED": (90, 90, 90)}
        color = colors.get(level, colors["SAFE"])
        h, w = canvas.shape[:2]
        x, y = 8, 8
        panel_w = max(1, min(w - x, max(210, min(420, int(w * 0.72)))))
        font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1

        if level == "DANGER" and risk is not None:
            messages = []
            if risk.fcw.get("state") == "DANGER":
                danger_objects = [obj for obj in risk.objects if obj.level == "DANGER"]
                for obj in danger_objects:
                    details = f"TTC {obj.ttc_s:.1f}s" if obj.ttc_s is not None else "closing"
                    messages.append(f"FORWARD COLLISION: {obj.cls} #{obj.id} ({details})")
                if not danger_objects:
                    messages.extend(
                        msg for msg in risk.messages if msg.startswith("FORWARD COLLISION DANGER:")
                    )

            ldw = risk.ldw
            side = ldw.get("signal_side")
            if side:
                conflicts = [obj for obj in risk.objects
                             if obj.adjacent == side and obj.near and not obj.in_path]
                if conflicts:
                    messages.extend(
                        f"LANE CHANGE CONFLICT {side}: {obj.cls} #{obj.id} in adjacent lane"
                        for obj in conflicts
                    )
            if not messages:
                messages = list(risk.messages) or ["Danger alert active"]
        else:
            message = " | ".join(getattr(risk, "messages", [])[:1]) if risk is not None else ""
            if not message:
                message = "No active warning" if risk is not None else "Warnings disabled"
            messages = [message]

        fitted_messages = []
        for message in messages:
            (tw, _), _ = cv2.getTextSize(message, font, scale, thickness)
            while tw > panel_w - 16 and len(message) > 8:
                message = message[:-4] + "..."
                (tw, _), _ = cv2.getTextSize(message, font, scale, thickness)
            fitted_messages.append(message)

        row_height = 20
        panel_h = 26 + row_height * len(fitted_messages)
        panel_roi = canvas[y:min(h, y + panel_h), x:min(w, x + panel_w)]
        if panel_roi.size:
            background = np.full_like(panel_roi, (30, 30, 30))
            panel_roi[:] = cv2.addWeighted(panel_roi, 0.5, background, 0.5, 0)
        cv2.putText(canvas, f"FPS: {fps:.0f}  |  RISK: {level}", (x + 7, y + 18), font, 0.55,
                    color, 2, cv2.LINE_AA)
        for index, message in enumerate(fitted_messages):
            row_y = y + 38 + row_height * index
            cv2.putText(canvas, message, (x + 7, row_y), font, scale, (245, 245, 245),
                        thickness, cv2.LINE_AA)

    def _draw_frame(self, frame: np.ndarray, lanes: list, objects: list,
                    fill_poly: np.ndarray = None, fps: float = 0.0, risk=None) -> np.ndarray:
        h0, w0 = frame.shape[:2]
        scale = self.draw_scale
        canvas = cv2.resize(frame, (max(1, int(w0 * scale)), max(1, int(h0 * scale))),
                            interpolation=cv2.INTER_LINEAR) if scale != 1.0 else frame.copy()

        if fill_poly is not None:
            poly = fill_poly * scale if scale != 1.0 else fill_poly
            canvas = _fill_ego_lane(canvas, poly, self.lane_fill_color, self.lane_fill_alpha)

        for obj in objects:
            if not obj["show"]:
                continue
            color = self._color_for(("obj", obj["id"]))
            x1, y1, x2, y2 = (np.asarray(obj["bbox"], dtype=np.float32) * scale).astype(np.int32)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, self.line_thickness)
            self._draw_label(canvas, x1, y1, f"{obj['class_name']} {obj['confidence']:.1f}", color)

        self._draw_status(canvas, fps, risk)

        out = cv2.resize(canvas, (w0, h0), interpolation=cv2.INTER_LINEAR) if scale != 1.0 else canvas

        # Lane vẽ SAU CÙNG, trực tiếp trên frame full-res -- không qua canvas thu nhỏ/cache như
        # object/FPS ở trên, để giống hệt FPT2026_KLTN/pipeline.py::draw_lanes (chấp nhận không
        # tối ưu phần này, xem `_draw_lanes`). `lanes` là output THÔ của `FullModelPredictor`
        # (không qua lọc/theo dõi nào), nên vẽ toàn bộ.
        # `control_points` vẫn ở toạ độ chuẩn hoá [0, 1] trong khi `points` đã là pixel -- phải tự
        # scale về pixel ở đây trước khi vẽ, nếu không control point sẽ lọt gần góc (0, 0), gần
        # như không thấy.
        shown = [{**l, "control_points": (np.asarray(l["control_points"], dtype=np.float32)
                                          * [w0, h0]).tolist()} for l in lanes]
        return _draw_lanes(out, shown, line_width=self.lane_line_width)

    # ---------- inference + hậu xử lý ----------

    def _lanes_to_object_view(self, lanes: list) -> list:
        """detector_view="virtual": lane-view pixels -> object-view pixels (the picture that is drawn).
        control_points stay normalised to [0, 1], now of the object view, as _draw_frame expects."""
        vv = self.virtual_views
        lw, lh = vv.lane_size
        ow, oh = vv.object_size
        out = []
        for lane in lanes:
            pts = vv.lane_points_to_object(lane["points"])
            ctrl = vv.lane_points_to_object(np.asarray(lane["control_points"], np.float64) * [lw, lh]) / [ow, oh]
            out.append({**lane, "points": pts.tolist(), "control_points": ctrl.tolist()})
        return out

    def _process_batch(self, frames: list, viz: _VizWorker, lane_frames: list = None) -> None:
        """1 lần forward model cho cả batch; theo dõi vị trí OC-SORT (có trạng thái xuyên frame)
        + đẩy đi vẽ vẫn TUẦN TỰ từng frame để giữ đúng thứ tự thời gian. Lane (đường cong vẽ ra)
        không qua bước lọc nào -- dùng thẳng output thô của `FullModelPredictor`; `ego_lane_filler`
        chỉ dùng lane thô đó để tính RIÊNG vùng tô màu làn đang chạy (có trạng thái/độ trễ xuyên
        frame của chính nó), không ảnh hưởng gì tới việc vẽ đường cong lane.

        `lane_frames` (detector_view="virtual"): the lane view of each frame; `frames` are then the object views,
        which are also what gets tracked, warned on and drawn."""
        if lane_frames is not None:
            predictions = self.predictor.predict_views(lane_frames, frames)
            for pred in predictions:
                pred["lane"] = self._lanes_to_object_view(pred["lane"])
        else:
            predictions = self.predictor.predict_batch(frames)
        for frame, pred in zip(frames, predictions):
            h, w = frame.shape[:2]
            objects = self.show_object_filter.update(pred["object"], (h, w))
            fill_poly = self.ego_lane_filler.update(pred["lane"], (h, w))
            risk = None
            if self.enable_warnings and self._risk_assessor is not None:
                from warning.risk_assessment import Detection, lanes_from_pipeline

                lanes = lanes_from_pipeline({"lanes": pred["lane"]})
                detections = [
                    Detection(tuple(obj["bbox"]), obj["class_name"], obj["confidence"], obj["id"])
                    for obj in objects if obj.get("show", 0)
                ]
                turn_signal = self.turn_signal
                if callable(turn_signal):
                    turn_signal = turn_signal(self._risk_frame_idx, frame)
                risk = self._risk_assessor.process(
                    lanes, detections, frame_idx=self._risk_frame_idx,
                    t=self._risk_frame_idx / self._risk_assessor.cfg.fps,
                    turn_signal=turn_signal,
                )
                self._risk_frame_idx += 1
            viz.push(frame, pred["lane"], objects, fill_poly, risk)

    def run(self, video_path: str, output_path: str) -> None:
        """video_path: đường dẫn/URL video input. output_path: nơi ghi video kèm detection.
        Mở cửa sổ preview trong lúc chạy nếu `show_window=True` -- nhấn 'q' để dừng sớm."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"không mở được video: {video_path}")

        fps = self.output_fps   # cố định fps ghi ra, không phụ thuộc fps thật của video nguồn
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not source_fps > 0:
            source_fps = self.output_fps
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        virtual = self.enable_undistort and self.detector_view == "virtual"
        if self.enable_undistort:
            if self.undistorter is None:
                self.undistorter = self._default_undistorter(cap, w, h)
            frame_w = frame_h = self.undistorter.size
            # cv2.fisheye cần input cùng hệ toạ độ vuông mà camera (K/D) được hiệu chỉnh -- crop
            # giữa về đúng cạnh đó trước khi remap, dù `undistorter` tự dựng hay truyền sẵn
            crop_x0, crop_y0 = (w - frame_w) // 2, (h - frame_h) // 2
        else:
            frame_w, frame_h = w, h
            crop_x0, crop_y0 = 0, 0

        if virtual:
            # the lens was fitted on the centre square: move its centre into full-frame pixels, so the views can
            # use the whole frame (also the sides of 16:9 videos)
            params = [float(v) for v in self.undistorter.params]
            params[6] += crop_x0
            params[7] += crop_y0
            heading, used = estimate_heading(cap, params, pairs=self.heading_pairs)
            self.virtual_views = VirtualViews(params, heading, **self.view_settings)
            print(self.virtual_views.describe()
                  + ("" if used else " -- no forward motion found, using the lens axis"), flush=True)
            frame_w, frame_h = self.virtual_views.object_size
            out_h = frame_h
            # cars on the road have their bottom below the horizon; the margin covers a horizon that lands about
            # 10 degrees off when the lens estimate is off (seen on the highway test clip)
            bottom_limit = max(0.0, self.view_settings["object_horizon"] - VIRTUAL_HORIZON_MARGIN)
            if self.show_object_filter.min_bottom_ratio > bottom_limit:
                self.show_object_filter.min_bottom_ratio = bottom_limit
            # a near truck or bus reaches the top edge and fills the height of this view (street video: 0.9
            # confidence, box 96% of the height): the top-edge and height rules would drop it
            self.show_object_filter.top_edge_ratio = 0.0
            self.show_object_filter.max_height_ratio = 1.0
        else:
            # kích thước thật sau (undistort +) crop top/bottom
            out_h = frame_h - int(frame_h * self.crop_top_ratio) - int(frame_h * self.crop_bottom_ratio)
        if self.enable_warnings:
            from warning.risk_assessment import RiskAssessor, RiskConfig

            self._risk_assessor = RiskAssessor(RiskConfig(frame_w=frame_w, frame_h=out_h, fps=source_fps))
            self._risk_frame_idx = 0
        else:
            self._risk_assessor = None
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame_w, out_h))
        if not writer.isOpened():
            cap.release()
            raise IOError(f"không ghi được video: {output_path}")

        viz = _VizWorker(self._draw_frame, writer, self.show_window, self.window_name,
                         preview_size=self.preview_size)
        viz.start()

        buffer, lane_buffer = [], []
        try:
            while cap.isOpened() and not viz.stop_requested.is_set():
                ret, frame = cap.read()
                if not ret:
                    break
                if virtual:
                    lane_buffer.append(self.virtual_views.lane_view(frame))
                    buffer.append(self.virtual_views.object_view(frame))
                else:
                    if self.enable_undistort:
                        frame = frame[crop_y0:crop_y0 + frame_h, crop_x0:crop_x0 + frame_w]
                        frame = self.undistorter(frame)
                    buffer.append(self._crop(frame))
                if len(buffer) == self.batch_size:
                    self._process_batch(buffer, viz, lane_buffer if virtual else None)
                    buffer, lane_buffer = [], []
            if buffer:
                self._process_batch(buffer, viz, lane_buffer if virtual else None)
        finally:
            cap.release()
            viz.close()
            writer.release()
