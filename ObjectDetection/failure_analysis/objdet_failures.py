"""Failure-case breakdown for the vehicle-detection models on the test split (Kaggle CPU kernel).

Every ground-truth box and every prediction (conf >= CONF) is matched per image, then labelled:

  ground truth not found (false negative)
    wrong class        a prediction of another class covers it (IoU >= 0.5)
    poorly placed      a prediction of its class overlaps it, but only 0.1 <= IoU < 0.5
    missed entirely    nothing overlaps it
  prediction that is wrong (false positive)
    wrong class        it covers a ground-truth box of another class (IoU >= 0.5)
    duplicate          it covers a box of its class that another prediction already matched
    poorly placed      it overlaps a box of its class, 0.1 <= IoU < 0.5
    background         nothing there

Each ground-truth box also gets attributes (size, class, dark image, crowded image, overlapping
another box, cut by the image border), so the report can say which kinds of objects are missed
more often than their share of the test set would suggest.

Inputs are found by their files under /kaggle/input: the dataset's data.yaml (images/ beside it)
and <model>.pt weights. Outputs in /kaggle/working/failure_analysis/.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
OUT = WORK / "failure_analysis"
CONF, IOU_MATCH, IOU_NEAR = 0.25, 0.5, 0.1
MODELS = {"YOLO26n": "yolo26n_best.pt", "YOLO11n": "yolo11n_best.pt"}
DARK_LUMA, CROWD_N = 60, 20          # mean luma below 60 = dark/night; 20+ boxes = crowded
N_EXAMPLES = 6                       # example crops saved per failure label


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def load_gt(label: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    if not label.exists() or label.stat().st_size == 0:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.loadtxt(label, ndmin=2)
    c, xc, yc, bw, bh = a[:, 0].astype(int), a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return c, np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1)


def match_image(gc, gb, pc, pb, ps):
    """Label every ground-truth box and prediction of one image (see module docstring)."""
    iou = iou_matrix(gb, pb)
    same = gc[:, None] == pc[None, :] if len(gc) and len(pc) else np.zeros((len(gc), len(pc)), bool)
    g_hit, p_hit = np.full(len(gc), -1), np.full(len(pc), -1)
    for j in np.argsort(-ps):                       # greedy, most confident prediction first
        cand = np.where(same[:, j] & (g_hit < 0) & (iou[:, j] >= IOU_MATCH))[0]
        if len(cand):
            i = cand[np.argmax(iou[cand, j])]
            g_hit[i], p_hit[j] = j, i
    g_lab = []
    for i in range(len(gc)):
        if g_hit[i] >= 0:
            g_lab.append("found")
        elif ((~same[i]) & (iou[i] >= IOU_MATCH)).any():
            g_lab.append("wrong class")
        elif (same[i] & (iou[i] >= IOU_NEAR)).any():
            g_lab.append("poorly placed")
        else:
            g_lab.append("missed entirely")
    p_lab = []
    for j in range(len(pc)):
        if p_hit[j] >= 0:
            p_lab.append("correct")
        elif ((~same[:, j]) & (iou[:, j] >= IOU_MATCH)).any():
            p_lab.append("wrong class")
        elif (same[:, j] & (iou[:, j] >= IOU_MATCH)).any():
            p_lab.append("duplicate")
        elif (same[:, j] & (iou[:, j] >= IOU_NEAR)).any():
            p_lab.append("poorly placed")
        else:
            p_lab.append("background")
    return g_lab, p_lab, g_hit


def share(s: pd.Series) -> dict:
    return (s.value_counts(normalize=True) * 100).round(1).to_dict()


def main() -> None:
    from ultralytics import YOLO

    OUT.mkdir(parents=True, exist_ok=True)
    yml = next(q for q in INPUT.rglob("data.yaml") if (q.parent / "images").is_dir())
    spec = yaml.safe_load(yml.read_text())
    names = {int(k): v for k, v in spec["names"].items()}
    img_dir = yml.parent / spec["test"]
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    lbl_dir = yml.parent / Path(spec["test"].replace("images", "labels", 1))   # YOLO layout
    print(f"{len(images)} test images in {img_dir}, labels in {lbl_dir}")
    report = {"rules": {"conf": CONF, "iou_match": IOU_MATCH, "iou_near": IOU_NEAR,
                        "dark_mean_luma_below": DARK_LUMA, "crowded_boxes_at_least": CROWD_N,
                        "size_bins_px": "small < 32, medium 32-96, large > 96 (sqrt of box area)"},
              "class_names": names, "models": {}}

    for model_name, wfile in MODELS.items():
        weights = next(INPUT.rglob(wfile))
        model = YOLO(str(weights))
        g_rows, p_rows = [], []
        for k, path in enumerate(images):
            img = cv2.imread(str(path))
            h, w = img.shape[:2]
            luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
            gc, gb = load_gt(lbl_dir / path.with_suffix(".txt").name, w, h)
            r = model.predict(img, conf=CONF, verbose=False, device="cpu")[0]
            pb = r.boxes.xyxy.numpy(); pc = r.boxes.cls.numpy().astype(int); ps = r.boxes.conf.numpy()
            g_lab, p_lab, _ = match_image(gc, gb, pc, pb, ps)
            gg = iou_matrix(gb, gb); np.fill_diagonal(gg, 0) if len(gb) else None
            for i in range(len(gc)):
                side = np.sqrt(max((gb[i, 2] - gb[i, 0]) * (gb[i, 3] - gb[i, 1]), 0))
                g_rows.append({
                    "image": path.name, "class": names[gc[i]], "result": g_lab[i],
                    "size": "small" if side < 32 else ("medium" if side <= 96 else "large"),
                    "dark": luma < DARK_LUMA, "crowded": len(gc) >= CROWD_N,
                    "overlapping": bool(len(gb) > 1 and gg[i].max() > 0.3),
                    "cut_by_border": bool(gb[i, 0] <= 2 or gb[i, 1] <= 2 or gb[i, 2] >= w - 2 or gb[i, 3] >= h - 2),
                    "x1": gb[i, 0], "y1": gb[i, 1], "x2": gb[i, 2], "y2": gb[i, 3]})
            for j in range(len(pc)):
                p_rows.append({"image": path.name, "class": names[pc[j]], "conf": float(ps[j]),
                               "result": p_lab[j], "dark": luma < DARK_LUMA,
                               "x1": pb[j, 0], "y1": pb[j, 1], "x2": pb[j, 2], "y2": pb[j, 3]})
            if (k + 1) % 250 == 0:
                print(f"{model_name}: {k + 1}/{len(images)}", flush=True)
        g = pd.DataFrame(g_rows, columns=["image", "class", "result", "size", "dark", "crowded",
                                          "overlapping", "cut_by_border", "x1", "y1", "x2", "y2"])
        p = pd.DataFrame(p_rows, columns=["image", "class", "conf", "result", "dark",
                                          "x1", "y1", "x2", "y2"])
        g.to_csv(OUT / f"{model_name}_ground_truth.csv", index=False)
        p.to_csv(OUT / f"{model_name}_predictions.csv", index=False)

        miss = g[g["result"] != "found"]; fp = p[p["result"] != "correct"]
        attrs = {"size = small": g["size"] == "small", "size = medium": g["size"] == "medium",
                 "size = large": g["size"] == "large", "dark image": g["dark"],
                 "crowded image": g["crowded"], "overlapping another box": g["overlapping"],
                 "cut by image border": g["cut_by_border"],
                 **{f"class = {c}": g["class"] == c for c in names.values()}}
        attr_rows = []
        for a, m in attrs.items():
            if m.any():
                attr_rows.append({"attribute": a,
                                  "share_of_missed": round(100 * m[miss.index].mean(), 1),
                                  "share_of_test_boxes": round(100 * m.mean(), 1),
                                  "lift": round(m[miss.index].mean() / m.mean(), 2),
                                  "miss_rate_with": round(100 * (g.loc[m, "result"] != "found").mean(), 1)})
        report["models"][model_name] = {
            "test_boxes": len(g), "missed_boxes": len(miss),
            "miss_rate_pct": round(100 * len(miss) / len(g), 1),
            "predictions": len(p), "false_positives": len(fp),
            "false_positive_rate_pct": round(100 * len(fp) / max(len(p), 1), 1),
            "missed_by_type_pct": share(miss["result"]),
            "false_positive_by_type_pct": share(fp["result"]),
            "missed_by_class_pct": share(miss["class"]),
            "miss_rate_by_class_pct": (g.groupby("class")["result"].apply(lambda s: (s != "found").mean()) * 100).round(1).to_dict(),
            "miss_rate_by_size_pct": (g.groupby("size")["result"].apply(lambda s: (s != "found").mean()) * 100).round(1).to_dict(),
            "wrong_class_pairs": (g[g["result"] == "wrong class"].groupby("class").size().to_dict()),
            "attributes": sorted(attr_rows, key=lambda r: -r["lift"]),
        }
        print(json.dumps(report["models"][model_name], indent=1))

        # a few examples per failure label, drawn on the image, for the slides
        rnd = random.Random(0)
        ex = OUT / f"examples_{model_name}"; ex.mkdir(exist_ok=True)
        for kind, df, colour in (("missed", miss, (0, 0, 255)), ("false_positive", fp, (0, 165, 255))):
            for lab, sub in df.groupby("result"):
                for n, (_, row) in enumerate(sub.sample(min(N_EXAMPLES, len(sub)), random_state=rnd.randint(0, 10**6)).iterrows()):
                    im = cv2.imread(str(img_dir / row["image"]))
                    x1, y1, x2, y2 = (int(row[c]) for c in ("x1", "y1", "x2", "y2"))
                    cv2.rectangle(im, (x1, y1), (x2, y2), colour, 3)
                    pad = 80
                    crop = im[max(y1 - pad, 0):y2 + pad, max(x1 - pad, 0):x2 + pad]
                    cv2.imwrite(str(ex / f"{kind}_{lab.replace(' ', '_')}_{n}_{row['class']}.jpg"), crop)

    (OUT / "objdet_failures.json").write_text(json.dumps(report, indent=2, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
