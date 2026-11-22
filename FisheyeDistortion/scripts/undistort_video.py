"""
Undistort a real fisheye video with the trained TinyViT-21M regressor (Phase 2).

Pipeline (camera is fixed per video -> predict ONCE, then only remap per frame):
  1. Sample N frames spread across the clip, preprocess each with the training transform.
  2. Run the model on each sample -> denormalize -> 8 KB params [k1..k4,fx,fy,cx,cy].
  3. Aggregate with the median (robust to per-frame jitter) -> one camera estimate.
  4. Build cv2.fisheye remap tables once (scripts/undistort.py) and remap every frame.

Outputs (results/phase2/video/):
  - undistort_sidebyside.mp4   raw fisheye | straightened, per frame
  - proof_before_after.png     a few before/after stills
  - video_params.json          predicted params + timing / FPS
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import sys
SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(SCRIPTS))

from PIL import Image

from model import MODEL_NAME, build_model
from dataset import LabelNormalizer, LABEL_COLS, build_transforms
from undistort import params_to_KD, build_undistort_maps, undistort_frame

ROOT = SCRIPTS.parent
CKPT = ROOT / "checkpoints" / "best.pt"
NORM_STATS = ROOT / "config" / "norm_stats.json"
VIDEO = Path(os.environ.get("FISHEYE_VIDEO", ROOT / "media" / "source_clip.mp4"))
OUT_DIR = ROOT / "out" / "video_undistort_learned"

DOMAIN = 640      # training image size (model intrinsics live in this pixel space)
IMG_SIZE = 224    # model input
FOV_DEG = 150.0   # output pinhole field of view
N_SAMPLES = 40    # frames used to estimate the (fixed) camera


_TF = build_transforms(IMG_SIZE, train=False)


def preprocess(frame_bgr):
    """BGR uint8 frame -> normalized 1x3x224x224 tensor.

    Shares dataset.build_transforms with training and eval. Resampling is not incidental --
    downscaling with cv2.INTER_AREA instead of PIL's bilinear shifts fx by ~3 px and k1 by
    ~0.008 against the recorded predictions.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return _TF(Image.fromarray(rgb)).unsqueeze(0)


def estimate_camera(cap, model, device, normalizer, n_total, n_samples=N_SAMPLES):
    """Sample frames across the clip, predict params, return median 8-vector + all preds."""
    idxs = np.linspace(0, n_total - 1, min(n_samples, n_total)).astype(int)
    preds = []
    model.eval()
    with torch.no_grad():
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                continue
            x = preprocess(frame).to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                out = model(x).float().cpu().numpy()[0]
            preds.append(normalizer.denormalize(out))
    preds = np.array(preds)
    return np.median(preds, axis=0), preds


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=VIDEO)
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    # MUST match the norm_stats the checkpoint was TRAINED with. The dataset's stats have changed
    # over time, and denormalizing with the wrong ones silently biases every predicted parameter.
    ap.add_argument("--norm-stats", type=Path, default=NORM_STATS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--samples", type=int, default=N_SAMPLES,
                    help="frames sampled across the clip to estimate the fixed camera")
    ap.add_argument("--refine", action="store_true",
                    help="refine the model's params against the footage (image-circle constraint "
                         "+ plumb-line straightness). Strongly recommended on real cameras: the "
                         "regressor was trained on warped flat photos and its k1 does not "
                         "generalise to a true ~180 deg lens.")
    ap.add_argument("--calib", type=Path, default=None,
                    help="calibration JSON saved by line_marker.html (or calib_lines.py): use it "
                         "instead of the model. Its domain_640 block is read.")
    args = ap.parse_args()

    # resolve() so a relative --out-dir still works with the relative_to(ROOT) reporting below
    VIDEO_P, CKPT_P, OUT_P = args.video, args.ckpt, args.out_dir.resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_P.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_P))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    native = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # square fisheye -> H == W
    print(f"[video] {VIDEO_P.name}  {n_total} frames @ {fps:.1f} fps  ({native}px)")

    if args.calib:
        # ---- fixed calibration from the line marker: no model ----
        c = json.load(open(args.calib))
        c = c.get("calibration", c)
        d = c["domain_640"]
        params = np.array([c["k1"], c["k2"], c["k3"], c["k4"], d["fx"], d["fy"], d["cx"], d["cy"]], float)
        all_preds = params[None, :]
        arch, CKPT_P = "line calibration", args.calib
        model_params = {k: float(v) for k, v in zip(LABEL_COLS, params)}
        print(f"[calib] {args.calib}  (640 domain) " + "  ".join(f"{k} {v:+.4f}" for k, v in model_params.items()))
    else:
        print(f"[load] {CKPT_P} on {device}")
        state = torch.load(CKPT_P, map_location="cpu")
        arch = state.get("model_name", MODEL_NAME)
        saved = state.get("config") or {}
        kw = {k: saved[k] for k in ("width", "img_size", "grid") if k in saved}
        model, _ = build_model(arch, pretrained=False, **kw)
        model.load_state_dict(state["model"])
        model.to(device).eval()
        print(f"[model] {arch}  ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)")
        print(f"[norm ] {args.norm_stats}")
        normalizer = LabelNormalizer(args.norm_stats)

        # ---- estimate the fixed camera ----
        params, all_preds = estimate_camera(cap, model, device, normalizer, n_total, args.samples)
        model_params = {c: float(v) for c, v in zip(LABEL_COLS, params)}
        print("[camera] median params over %d samples:" % len(all_preds))
        for c in LABEL_COLS:
            print(f"   {c:>3}: {model_params[c]:+.5f}   (std {all_preds[:, LABEL_COLS.index(c)].std():.4f})")

    refine_info = None
    if args.refine:
        from refine_calib import refine
        cap.release()                       # refine re-opens the clip for its own frame sampling
        params, refine_info = refine(VIDEO_P, params)
        cap = cv2.VideoCapture(str(VIDEO_P))
    pdict = {c: float(v) for c, v in zip(LABEL_COLS, params)}

    # ---- build remap tables once, at the video's NATIVE resolution ----
    # The model predicts intrinsics in the 640px training domain; scale them to the native
    # frame size so we can undistort at full resolution (no downscale to 640 first).
    # k1..k4 are dimensionless (angle-only) and stay as-is; fx,fy,cx,cy and f_new scale linearly.
    s = native / DOMAIN
    scaled = list(params)
    for c in ("fx", "fy", "cx", "cy"):
        scaled[LABEL_COLS.index(c)] = params[LABEL_COLS.index(c)] * s
    # Output focal = predicted lens focal so the undistorted view keeps the same scale at the
    # image centre and fills the frame. A fixed wide FOV (default 150 deg) would pick a tiny
    # f_new and shrink everything into a central blob for this long-focal lens (fx/fy ~330-370).
    f_new = float((scaled[LABEL_COLS.index("fx")] + scaled[LABEL_COLS.index("fy")]) / 2.0)
    map1, map2, Knew = build_undistort_maps(scaled, size=native, f_new=f_new)

    # ---- process every frame at full resolution ----
    full_path = OUT_P / "undistorted_full.mp4"       # undistorted only, native size
    side_path = OUT_P / "undistort_sidebyside.mp4"   # raw | undistorted, native size
    full_writer = cv2.VideoWriter(str(full_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                  fps, (native, native))
    side_writer = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                  fps, (native * 2, native))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    proof_idxs = set(np.linspace(0, n_total - 1, 4).astype(int).tolist())
    proofs = []
    n_done, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw = frame if frame.shape[0] == native else cv2.resize(frame, (native, native))
        fixed = undistort_frame(raw, map1, map2)
        full_writer.write(fixed)

        def label(img, txt):
            img = img.copy()
            cv2.putText(img, txt, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0), 2, cv2.LINE_AA)
            return img

        side_writer.write(np.hstack([label(raw, "fisheye (raw)"),
                                     label(fixed, f"undistorted ({arch})")]))
        if n_done in proof_idxs:
            proofs.append((raw, fixed))
        n_done += 1
    full_writer.release()
    side_writer.release()
    cap.release()

    elapsed = time.time() - t0
    remap_fps = n_done / elapsed

    # ---- proof still grid (before/after rows) ----
    if proofs:
        rows = [np.hstack([r, f]) for r, f in proofs]
        grid = np.vstack(rows)
        cv2.imwrite(str(OUT_P / "proof_before_after.png"), grid)

    # ---- save params + timing ----
    def rel(p):
        """Report paths relative to ROOT when possible, else absolute — --out-dir may be outside."""
        try:
            return str(Path(p).relative_to(ROOT))
        except ValueError:
            return str(p)

    info = {
        "video": VIDEO_P.name,
        "checkpoint": str(CKPT_P),
        "norm_stats": str(args.norm_stats),
        "model_name": arch,
        "n_frames": n_done,
        "src_fps": round(fps, 2),
        "predicted_params": pdict,
        "model_params": model_params,
        "refined": bool(args.refine),
        "refine_info": refine_info,
        "param_std_over_samples": {c: float(all_preds[:, LABEL_COLS.index(c)].std()) for c in LABEL_COLS},
        "output_f_new": round(f_new, 2),
        "model_domain_px": DOMAIN,
        "output_px": native,
        "device": device,
        "remap_throughput_fps": round(remap_fps, 1),
        "outputs": {
            "undistorted_full": rel(full_path),
            "sidebyside": rel(side_path),
            "proof": rel(OUT_P / "proof_before_after.png"),
        },
    }
    json.dump(info, open(OUT_P / "video_params.json", "w"), indent=2)

    print(f"\n[done] {n_done} frames @ {native}px in {elapsed:.1f}s  ->  {remap_fps:.1f} fps (remap, post-prediction)")
    print(f"  full : {full_path}")
    print(f"  side : {side_path}")
    print(f"  proof: {OUT_P / 'proof_before_after.png'}")
    print(f"  json : {OUT_P / 'video_params.json'}")


if __name__ == "__main__":
    main()
