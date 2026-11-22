"""
Inference wrapper for the Phase-2 TinyViT-21M Kannala-Brandt regressor.

Loads checkpoints/best.pt once and turns any image (path / PIL / BGR array / tensor)
into a dict of the 8 params in REAL units: {k1,k2,k3,k4,fx,fy,cx,cy}.

The head is trained in the 640px domain (scripts/distort.py), so fx,fy,cx,cy come back in
that pixel space. Pass `scale_to=<native px>` to rescale them for a differently sized frame
(k1..k4 are angle-only / dimensionless and never scale).

    from predictor import Predictor
    p = Predictor()
    p.predict("frame.jpg")                  # -> {'k1': ..., ..., 'cy': ...}
    p.predict(frame_bgr, scale_to=1024)     # intrinsics in 1024px space
    p.predict_median(frames)                # robust estimate for a fixed camera
"""

import sys
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))

from model import MODEL_NAME, build_model
from dataset import LabelNormalizer, LABEL_COLS, build_transforms

ROOT = SCRIPTS.parent
CKPT = ROOT / "checkpoints" / "best.pt"
# Must be the same stats the checkpoint was trained against: denormalize() multiplies by them,
# so a mismatched file silently rescales every prediction (the result stays in a plausible
# range, so nothing raises). This copy tracks dataset/norm_stats.json, which every checkpoint
# in models/ was trained with. The June archive run used older, different stats -- they sit
# beside that checkpoint in models/_archive/tinyvit_21m_june/ and must be passed explicitly.
NORM_STATS = ROOT / "config" / "norm_stats.json"

DOMAIN = 640      # training image size (predicted intrinsics live in this pixel space)
IMG_SIZE = 224    # model input
SCALES_WITH_PX = ("fx", "fy", "cx", "cy")


class Predictor:
    """Loads the trained regressor once; call `.predict(img)` per image."""

    def __init__(self, ckpt=CKPT, norm_stats=NORM_STATS, device=None,
                 img_size: int = IMG_SIZE, domain: int = DOMAIN, amp: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.domain = domain
        self.amp = amp and self.device == "cuda"

        state = torch.load(Path(ckpt), map_location="cpu")
        # checkpoints record which variant they were trained with (5m/11m/21m/tinycnn);
        # older ones predate that field and are always 21M.
        arch = state.get("model_name", MODEL_NAME)
        # TinyCNN is not a timm model — it needs its shape args, which live in the saved config
        saved = state.get("config") or {}
        kw = {k: saved[k] for k in ("width", "img_size", "grid") if k in saved}
        self.model, self.data_cfg = build_model(arch, pretrained=False, **kw)
        self.model.load_state_dict(state["model"] if "model" in state else state)
        self.model.to(self.device).eval()

        self.normalizer = LabelNormalizer(Path(norm_stats))
        # the *same* transform the models were trained and evaluated with -- see preprocess()
        self.tf = build_transforms(img_size, train=False)

    # ---------- input handling ----------

    def _to_rgb(self, img, bgr: bool = True) -> np.ndarray:
        """path / PIL.Image / ndarray -> HxWx3 uint8 RGB."""
        import cv2

        if isinstance(img, (str, Path)):
            arr = cv2.imread(str(img), cv2.IMREAD_COLOR)
            if arr is None:
                raise FileNotFoundError(f"cannot read image: {img}")
            return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        if isinstance(img, np.ndarray):
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError(f"expected HxWx3 image, got shape {img.shape}")
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if bgr else img
        # PIL (duck-typed so Pillow stays an optional import here)
        return np.asarray(img.convert("RGB"))

    def preprocess(self, img, bgr: bool = True) -> torch.Tensor:
        """Any supported input -> normalized 1x3x224x224 tensor.

        Goes through dataset.build_transforms so serving and evaluation share one transform.
        The resampling kernel is not incidental here: the regressor reads edge rendering, so
        downscaling with cv2.INTER_AREA instead of PIL's bilinear moved fx by ~3 px and k1 by
        ~0.008 against the recorded predictions -- a silent ~3% accuracy loss in deployment.
        """
        from PIL import Image

        if torch.is_tensor(img):                      # already-normalized CHW / BCHW
            return img if img.ndim == 4 else img.unsqueeze(0)
        rgb = self._to_rgb(img, bgr=bgr)
        return self.tf(Image.fromarray(rgb)).unsqueeze(0)

    # ---------- inference ----------

    @torch.no_grad()
    def _forward(self, batch: torch.Tensor) -> np.ndarray:
        """Normalized batch -> denormalized (N, 8) array in real units."""
        with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.amp):
            out = self.model(batch.to(self.device))
        return self.normalizer.denormalize(out.float().cpu().numpy())

    def _as_dict(self, params, scale_to: int | None) -> dict[str, float]:
        s = 1.0 if scale_to is None else scale_to / self.domain
        return {c: float(v) * (s if c in SCALES_WITH_PX else 1.0)
                for c, v in zip(LABEL_COLS, params)}

    def predict(self, img, scale_to: int | None = None, bgr: bool = True) -> dict[str, float]:
        """One image -> {k1,k2,k3,k4,fx,fy,cx,cy} in real units."""
        return self._as_dict(self._forward(self.preprocess(img, bgr=bgr))[0], scale_to)

    def predict_batch(self, imgs, scale_to: int | None = None,
                      bgr: bool = True) -> list[dict[str, float]]:
        """List of images -> list of param dicts (single forward pass)."""
        batch = torch.cat([self.preprocess(i, bgr=bgr) for i in imgs], dim=0)
        return [self._as_dict(p, scale_to) for p in self._forward(batch)]

    def predict_median(self, imgs, scale_to: int | None = None,
                       bgr: bool = True) -> dict[str, float]:
        """
        Per-parameter median over several frames of the SAME camera.

        The camera is fixed per clip, so aggregating a handful of frames is far more
        stable than trusting any single prediction. Returns the same dict shape plus
        `std` (per-param spread) so callers can sanity-check the agreement.
        """
        batch = torch.cat([self.preprocess(i, bgr=bgr) for i in imgs], dim=0)
        preds = self._forward(batch)
        out = self._as_dict(np.median(preds, axis=0), scale_to)
        out["std"] = {c: float(preds[:, i].std()) for i, c in enumerate(LABEL_COLS)}
        return out

    __call__ = predict

    # ---------- downstream ----------

    @staticmethod
    def to_KD(params: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """Param dict -> OpenCV fisheye (K 3x3, D 4x1), ready for cv2.fisheye.*"""
        from undistort import params_to_KD
        return params_to_KD([params[c] for c in LABEL_COLS])


if __name__ == "__main__":
    import json

    src = sys.argv[1] if len(sys.argv) > 1 else None
    p = Predictor()
    print(f"[load] {CKPT.name} on {p.device}")
    if src:
        print(json.dumps(p.predict(src), indent=2))
    else:
        x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        print(json.dumps(p.predict(x), indent=2), "  (random input — smoke test)")
