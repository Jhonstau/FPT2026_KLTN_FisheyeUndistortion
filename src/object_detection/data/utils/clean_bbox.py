import numpy as np
import pandas as pd

TWO_WHEELERS = ("bicycle", "motorcycle")


def _pairwise_iou(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def _duplicates(keys, xyxy, iou_threshold):
    """Mark every box that overlaps an earlier box of the same (image, category) above the threshold."""
    dup = np.zeros(len(xyxy), dtype=bool)
    for idx in keys.groupby(list(keys.columns)).indices.values():
        if len(idx) < 2:
            continue
        overlap = np.triu(_pairwise_iou(xyxy[idx], xyxy[idx]) > iou_threshold, k=1)
        dup[idx[overlap.any(axis=0)]] = True
    return dup


def validate_boxes(df, max_area_ratio=None, duplicate_iou=0.95):
    """Clip boxes to the image, then drop non-finite, too large (optional) and duplicate boxes.

    Returns (clean df, removed rows with a `reason` column, number of clipped boxes).
    Rows without a box (no_bbox images) pass through untouched.
    max_area_ratio=None disables the "too_large" check.
    """
    if max_area_ratio is None:
        max_area_ratio = np.inf
    has_box = df["bbox"].map(lambda b: isinstance(b, (list, tuple, np.ndarray)))
    boxes = df[has_box]
    xyxy = np.array(boxes["bbox"].tolist(), dtype=float)
    width = boxes["width"].to_numpy(dtype=float)
    height = boxes["height"].to_numpy(dtype=float)

    clipped = np.column_stack([
        np.clip(xyxy[:, 0], 0, width),
        np.clip(xyxy[:, 1], 0, height),
        np.clip(xyxy[:, 2], 0, width),
        np.clip(xyxy[:, 3], 0, height),
    ])
    finite = np.isfinite(xyxy).all(axis=1)
    n_clipped = int((finite & (np.abs(clipped - xyxy) > 0.5).any(axis=1)).sum())

    box_w = clipped[:, 2] - clipped[:, 0]
    box_h = clipped[:, 3] - clipped[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        area_ratio = box_w * box_h / (width * height)
    reason = np.select(
        [~finite, area_ratio > max_area_ratio],
        ["non_finite", "too_large"],
        default="",
    ).astype(object)

    valid = reason == ""
    keys = boxes.loc[valid, ["image", "category"]].reset_index(drop=True)
    dup = np.zeros(len(boxes), dtype=bool)
    # Zero-area boxes give 0/0 IoU (NaN -> never a duplicate); they are dropped later by the min-size filter.
    with np.errstate(divide="ignore", invalid="ignore"):
        dup[valid] = _duplicates(keys, clipped[valid], duplicate_iou)
    reason[dup] = "duplicate"

    removed = boxes[reason != ""].assign(reason=reason[reason != ""])
    boxes = boxes.assign(bbox=clipped.tolist())[reason == ""]
    clean = pd.concat([boxes, df[~has_box]]).sort_index()
    return clean, removed, n_clipped


def merge_riders(df, rider="rider"):
    """Grow each bicycle/motorcycle box to cover the riders on it, then drop every rider row.

    A rider joins the two-wheeler it overlaps most (IoU), among those whose x-range
    contains the rider's horizontal centre. Returns (df, per-dataset stats).
    """
    assert df.index.is_unique
    riders = df[df["category"] == rider]
    bikes = df[df["category"].isin(TWO_WHEELERS)]
    cols = ["x1", "y1", "x2", "y2"]
    r = pd.DataFrame(riders["bbox"].tolist(), columns=cols, index=riders.index)
    r = r.assign(image=riders["image"], rider=riders.index)
    b = pd.DataFrame(bikes["bbox"].tolist(), columns=cols, index=bikes.index)
    b = b.assign(image=bikes["image"], bike=bikes.index)

    p = r.merge(b, on="image", suffixes=("_r", "_b"))
    inter = (
        (np.minimum(p.x2_r, p.x2_b) - np.maximum(p.x1_r, p.x1_b)).clip(lower=0)
        * (np.minimum(p.y2_r, p.y2_b) - np.maximum(p.y1_r, p.y1_b)).clip(lower=0)
    )
    area_r = (p.x2_r - p.x1_r) * (p.y2_r - p.y1_r)
    area_b = (p.x2_b - p.x1_b) * (p.y2_b - p.y1_b)
    center_x = (p.x1_r + p.x2_r) / 2
    p = p.assign(iou=inter / (area_r + area_b - inter))
    p = p[(inter > 0) & (center_x >= p.x1_b) & (center_x <= p.x2_b)]
    best = p.loc[p.groupby("rider")["iou"].idxmax()]

    grown = best.groupby("bike").agg(x1=("x1_r", "min"), y1=("y1_r", "min"), x2=("x2_r", "max"), y2=("y2_r", "max"))
    current = np.array(df.loc[grown.index, "bbox"].tolist(), dtype=float)
    merged = np.column_stack([
        np.minimum(current[:, 0], grown["x1"]),
        np.minimum(current[:, 1], grown["y1"]),
        np.maximum(current[:, 2], grown["x2"]),
        np.maximum(current[:, 3], grown["y2"]),
    ])

    out = df.drop(index=riders.index)
    out.loc[grown.index, "bbox"] = pd.Series(merged.tolist(), index=grown.index)

    stats = pd.DataFrame({
        "riders": riders.groupby("dataset").size(),
        "riders_merged": riders.loc[best["rider"]].groupby("dataset").size(),
        "bikes_grown": df.loc[grown.index].groupby("dataset").size(),
    }).fillna(0).astype(int)
    stats["riders_unmatched"] = stats["riders"] - stats["riders_merged"]
    return out, stats
