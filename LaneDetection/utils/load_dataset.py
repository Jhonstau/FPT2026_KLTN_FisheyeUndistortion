import json
import os
import zipfile
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import image as mpimg

TUSIMPLE_ZIP = Path("Lane Detection/Datasets/TuSimple.zip")
tusimple_zip = zipfile.ZipFile(TUSIMPLE_ZIP)
tusimple_names = set(tusimple_zip.namelist())

CULANE_ZIP = Path("Lane Detection/Datasets/CULane.zip")
culane_zip = zipfile.ZipFile(CULANE_ZIP)
culane_names = set(culane_zip.namelist())
LIST_DIR = "CULane/list/list"

# Tiền tố các split bên trong zip
TS_ROOT = "TUSimple"
TS_TRAIN = f"{TS_ROOT}/train_set"
TS_TEST = f"{TS_ROOT}/test_set"


def read_jsonlines_zip(zip_member):
    """Đọc file nhãn TuSimple bên trong zip (mỗi dòng là 1 object JSON)."""
    records = []
    with tusimple_zip.open(zip_member) as f:
        for line in f.read().decode("utf-8", "replace").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def raw_file_to_seg(raw_file):
    """clips/0313-1/6040/20.jpg  ->  seg_label/0313-1/6040/20.png"""
    p = raw_file.replace("clips/", "seg_label/", 1)
    return os.path.splitext(p)[0] + ".png"


def lanes_to_polylines(lanes, h_samples):
    """Ghép lanes (toạ độ x) với h_samples (toạ độ y) -> [[(x, y), ...], ...] (bỏ x < 0)."""
    out = []
    for lane in lanes:
        pts = [[x, y] for x, y in zip(lane, h_samples) if x >= 0]
        if pts:
            out.append(pts)
    return out


def build_tusimple_dataframe(label_members, base_prefix, split):
    """Tạo DataFrame TuSimple từ 1 hoặc nhiều file nhãn (đọc trực tiếp từ zip).

    Cột trả về:
      split, source_json, clip_id, raw_file,
      image (đường dẫn entry trong zip), seg_label (mask, None nếu không có),
      label (nhãn làn dạng [[(x, y), ...], ...]) — nhãn tương ứng của ảnh,
      lanes (toạ độ x thô), h_samples (toạ độ y thô), num_lanes,
      image_exists, seg_exists
    """
    rows = []
    for lm in label_members:
        source_json = lm.split("/")[-1]
        for rec in read_jsonlines_zip(lm):
            raw = rec["raw_file"]
            img_member = f"{base_prefix}/{raw}"
            seg_member = f"{base_prefix}/{raw_file_to_seg(raw)}"
            has_seg = seg_member in tusimple_names
            # clip_id = 0313-1/6040  (bỏ 'clips/' và tên file ảnh)
            clip_id = "/".join(raw.split("/")[1:-1])
            rows.append(
                {
                    "split": split,
                    "source_json": source_json,
                    "clip_id": clip_id,
                    "raw_file": raw,
                    "image": img_member,
                    "seg_label": seg_member if has_seg else None,
                    "label": lanes_to_polylines(rec["lanes"], rec["h_samples"]),
                    "lanes": rec["lanes"],
                    "h_samples": rec["h_samples"],
                    "num_lanes": len(rec["lanes"]),
                    "image_exists": img_member in tusimple_names,
                    "seg_exists": has_seg,
                }
            )
    return pd.DataFrame(rows)


def to_zip_path(logical):
    """/driver_23_30frame/a.MP4/0.jpg -> CULane/driver_23_30frame/driver_23_30frame/a.MP4/0.jpg"""
    if logical is None:
        return None
    rel = logical.lstrip("/")
    top = rel.split("/")[0]  # thư mục gốc bị lồng 2 lần trong zip
    return f"CULane/{top}/{rel}"


def read_zip_lines(zip_member):
    """Đọc 1 file text bên trong zip thành list các dòng."""
    with culane_zip.open(zip_member) as f:
        return f.read().decode("utf-8", "replace").splitlines()


def parse_lines_txt(text):
    """Nội dung 1 file .lines.txt -> [[(x, y), ...], ...] (bỏ điểm x < 0)."""
    lanes = []
    for line in text.splitlines():
        vals = line.split()
        if len(vals) < 4:
            continue
        nums = list(map(float, vals))
        pts = [
            (nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2) if nums[i] >= 0
        ]
        if pts:
            lanes.append(pts)
    return lanes


def load_lanes(row):
    """Đọc & phân tích nhãn làn của 1 dòng DataFrame trực tiếp từ zip."""
    if not row["lines_exists"]:
        return []
    return parse_lines_txt(
        culane_zip.open(row["label"]).read().decode("utf-8", "replace")
    )


def build_test_category_map():
    """Ánh xạ đường dẫn ảnh -> tình huống (normal/crowd/night/...) cho tập test."""
    cat_map = {}
    for member in sorted(culane_names):
        base = os.path.basename(member)
        if member.startswith(f"{LIST_DIR}/test_split/") and base.startswith("test"):
            # test3_shadow.txt -> "shadow"
            category = base[:-4].split("_", 1)[1]
            for line in read_zip_lines(member):
                line = line.strip()
                if line:
                    cat_map["/" + line.lstrip("/")] = category
    return cat_map


test_category = build_test_category_map()


def build_culane_dataframe(list_member, split, has_gt):
    """Tạo DataFrame từ 1 file list của CULane.

    Cột trả về:
      split, category (chỉ tập test), clip_id, frame, raw_file,
      image (đường dẫn ảnh trong zip), seg_label (mask, None nếu không có),
      label (đường dẫn file .lines.txt chứa nhãn làn) — nhãn tương ứng của ảnh,
      lane_exists (cờ tồn tại 4 làn, None với test), num_lanes,
      image_exists, seg_exists, lines_exists
    """
    rows = []
    for line in read_zip_lines(list_member):
        line = line.strip()
        if not line:
            continue
        parts = line.split()

        img_log = parts[0]
        if not img_log.startswith("/"):
            img_log = "/" + img_log

        seg_log, flags = None, None
        if has_gt and len(parts) >= 6:  # "<ảnh> <mask> f1 f2 f3 f4"
            seg_log = parts[1]
            flags = [int(x) for x in parts[2:6]]

        rel = img_log.lstrip("/")
        clip_id = "/".join(rel.split("/")[:-1])  # driver_xx/xxxx.MP4
        frame = os.path.splitext(rel.split("/")[-1])[0]  # 00000
        lines_log = "/" + rel[:-4] + ".lines.txt"  # nhãn nằm cạnh ảnh

        img_zip = to_zip_path(img_log)
        seg_zip = to_zip_path(seg_log)
        lines_zip = to_zip_path(lines_log)

        rows.append(
            {
                "split": split,
                "category": test_category.get(img_log),
                "clip_id": clip_id,
                "frame": frame,
                "raw_file": img_log,
                "image": img_zip,
                "seg_label": seg_zip,
                "label": lines_zip,  # đường dẫn nhãn làn (.lines.txt)
                "lane_exists": flags,
                "num_lanes": (sum(flags) if flags is not None else None),
                "image_exists": img_zip in culane_names,
                "seg_exists": (seg_zip in culane_names) if seg_zip else False,
                "lines_exists": lines_zip in culane_names,
            }
        )
    return pd.DataFrame(rows)


def show_tusimple_sample(row):
    with tusimple_zip.open(row["image"]) as f:
        img = mpimg.imread(BytesIO(f.read()), format="jpeg")
    plt.figure(figsize=(12, 7))
    plt.imshow(img)
    for lane in row["label"]:
        xs, ys = zip(*lane)
        plt.plot(xs, ys, linewidth=2, marker=".", markersize=4)
    plt.title(f"{row['split']} | {row['clip_id']} | num_lanes={row['num_lanes']}")
    plt.axis("off")
    plt.show()


def show_culane_sample(row):
    with culane_zip.open(row["image"]) as f:
        img = mpimg.imread(BytesIO(f.read()), format="jpeg")
    lanes = load_lanes(row)
    plt.figure(figsize=(13, 5))
    plt.imshow(img)
    for lane in lanes:
        xs, ys = zip(*lane)
        plt.plot(xs, ys, linewidth=2, marker=".", markersize=3)
    title = f"{row['split']} | {row['clip_id']}/{row['frame']} | num_lanes={len(lanes)}"
    if row["category"]:
        title += f" | {row['category']}"
    plt.title(title)
    plt.axis("off")
    plt.show()


def get_TuSimple():
    train_label_members = sorted(
        m
        for m in tusimple_names
        if m.startswith(f"{TS_TRAIN}/label_data_") and m.endswith(".json")
    )

    df_tusimple_train = build_tusimple_dataframe(
        train_label_members, TS_TRAIN, split="train"
    )
    df_tusimple_test = build_tusimple_dataframe(
        [f"{TS_ROOT}/test_label.json"], TS_TEST, split="test"
    )

    return pd.concat([df_tusimple_train, df_tusimple_test], ignore_index=True)


def get_CULane():
    df_culane_train = build_culane_dataframe(
        f"{LIST_DIR}/train_gt.txt", "train", has_gt=True
    )
    df_culane_val = build_culane_dataframe(f"{LIST_DIR}/val_gt.txt", "val", has_gt=True)
    df_culane_test = build_culane_dataframe(
        f"{LIST_DIR}/test.txt", "test", has_gt=False
    )
    return pd.concat(
        [df_culane_train, df_culane_val, df_culane_test], ignore_index=True
    )


if "__main__" == __name__:
    df_tusimple = get_TuSimple()
    df_culane = get_CULane()

    print("==TuSimple==")
    print("Tổng số ảnh:", len(df_tusimple))
    print("\nPhân bố theo split:")
    print(df_tusimple["split"].value_counts())
    print("\nPhân bố số làn:")
    print(df_tusimple["num_lanes"].value_counts().sort_index())
    show_tusimple_sample(df_tusimple.iloc[68])

    print("==CULane==")
    print("Tổng số mẫu:", len(df_culane))
    print("\nPhân bố theo split:")
    print(df_culane["split"].value_counts())
    print("\nPhân bố tình huống (chỉ tập test):")
    print(df_culane["category"].value_counts(dropna=False))
    print("\nPhân bố số làn (dựa trên cờ tồn tại của train/val):")
    print(df_culane["num_lanes"].value_counts(dropna=False).sort_index())
    show_culane_sample(df_culane.iloc[153])
