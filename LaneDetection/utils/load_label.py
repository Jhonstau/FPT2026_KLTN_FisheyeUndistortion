import json
import math
import zipfile
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import image as mpimg

HERE = Path(__file__).resolve().parent
LABELING_DIR = HERE / "Labeling"
DATASETS_DIR = HERE / "Datasets"

TUSIMPLE_LABEL = LABELING_DIR / "bezier_labels_tusimple.json"
CULANE_LABEL = LABELING_DIR / "bezier_labels_culane.json"
TUSIMPLE_ZIP = DATASETS_DIR / "TuSimple.zip"
CULANE_ZIP = DATASETS_DIR / "CULane.zip"

TS_ROOT = "TUSimple"

# Mở zip 1 lần ở cấp module
tusimple_zip = zipfile.ZipFile(TUSIMPLE_ZIP)
culane_zip = zipfile.ZipFile(CULANE_ZIP)


def bernstein_basis(t: np.ndarray, n: int = 3) -> np.ndarray:
    """Ma trận Bernstein basis bậc n tại các giá trị t -> shape (len(t), n+1)."""
    t = np.asarray(t, dtype=np.float64)
    B = np.zeros((t.shape[0], n + 1), dtype=np.float64)
    for i in range(n + 1):
        B[:, i] = math.comb(n, i) * (t**i) * ((1 - t) ** (n - i))
    return B


def sample_bezier(control_points, num_samples: int = 100) -> np.ndarray:
    """4 control points (4, 2) -> đường cong đã sample (num_samples, 2)."""
    cp = np.asarray(control_points, dtype=np.float64)
    t = np.linspace(0.0, 1.0, num_samples)
    return bernstein_basis(t, n=3) @ cp


def draw_bezier_lanes(img, lanes_bezier, title="", figsize=(13, 6)):
    """Vẽ ảnh + đường cong Bézier dựng lại từ control points của từng lane."""
    plt.figure(figsize=figsize)
    plt.imshow(img)
    cmap = plt.get_cmap("tab10")
    for k, cp in enumerate(lanes_bezier):
        cp = np.asarray(cp, dtype=np.float64)  # (4, 2)
        curve = sample_bezier(cp, num_samples=100)  # (100, 2)
        color = cmap(k % 10)
        plt.plot(
            curve[:, 0], curve[:, 1], "-", color=color, linewidth=3, label=f"lane {k}"
        )
        # đa giác điều khiển + 4 control points
        plt.plot(cp[:, 0], cp[:, 1], "--", color=color, linewidth=1, alpha=0.6)
        plt.scatter(
            cp[:, 0],
            cp[:, 1],
            facecolors="none",
            edgecolors=color,
            s=70,
            linewidths=1.8,
            zorder=5,
        )
    plt.title(title)
    plt.axis("off")
    if lanes_bezier:
        plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.show()


def tusimple_zip_member(raw_file: str, split: str) -> str:
    """clips/.../20.jpg + split -> TUSimple/train_set/clips/.../20.jpg (đường dẫn trong zip)."""
    sub = "train_set" if split == "train" else "test_set"
    return f"{TS_ROOT}/{sub}/{raw_file}"


def culane_zip_member(raw_file: str) -> str:
    """/driver_23_30frame/a.MP4/0.jpg -> CULane/driver_23_30frame/driver_23_30frame/a.MP4/0.jpg"""
    rel = raw_file.lstrip("/")
    top = rel.split("/")[0]  # thư mục gốc bị lồng 2 lần trong zip
    return f"CULane/{top}/{rel}"


def load_image(zip_file: zipfile.ZipFile, member: str) -> np.ndarray:
    """Đọc ảnh JPEG từ 1 entry bên trong zip -> mảng numpy (gộp chung cho mọi dataset)."""
    with zip_file.open(member) as f:
        return mpimg.imread(BytesIO(f.read()), format="jpeg")


def _read_bezier_samples(label_path: Path) -> list:
    """Đọc file nhãn Bézier (JSON) -> danh sách các sample."""
    with open(label_path, "r", encoding="utf-8") as f:
        return json.load(f)["samples"]


def get_bezier_label_TuSimple() -> pd.DataFrame:
    """DataFrame nhãn Bézier của TuSimple (ảnh nằm trong TuSimple.zip)."""
    names = set(tusimple_zip.namelist())
    rows = []
    for s in _read_bezier_samples(TUSIMPLE_LABEL):
        member = tusimple_zip_member(s["raw_file"], s["split"])
        rows.append(
            {
                "raw_file": s["raw_file"],
                "split": s["split"],
                "image": member,  # đường dẫn BÊN TRONG zip
                "lanes_bezier": s["lanes"],  # [[[x,y]x4], ...] control points
                "num_lanes": len(s["lanes"]),
                "image_exists": member in names,
            }
        )
    return pd.DataFrame(rows)


def get_bezier_label_CULane() -> pd.DataFrame:
    """DataFrame nhãn Bézier của CULane (ảnh nằm trong CULane.zip)."""
    names = set(culane_zip.namelist())
    rows = []
    for s in _read_bezier_samples(CULANE_LABEL):
        member = culane_zip_member(s["raw_file"])
        rows.append(
            {
                "raw_file": s["raw_file"],
                "split": s["split"],
                "category": s.get("category"),
                "image": member,  # đường dẫn BÊN TRONG zip
                "lanes_bezier": s["lanes"],  # [[[x,y]x4], ...] control points
                "num_lanes": len(s["lanes"]),
                "image_exists": member in names,
            }
        )
    return pd.DataFrame(rows)


def show_label(df, zip_file, dataset, index=0, min_lanes=4):
    """Chọn 1 mẫu (ưu tiên >= min_lanes làn) rồi vẽ ảnh + đường Bézier từ nhãn.
    Gộp chung cho cả TuSimple và CULane: chỉ khác zip nguồn và tên dataset.
    """
    cand = df[df["image_exists"]]
    if cand.empty:
        raise ValueError(f"{dataset}: không có ảnh khả dụng trong zip.")
    multi = cand[cand["num_lanes"] >= min_lanes]
    pool = multi if not multi.empty else cand
    row = pool.iloc[index % len(pool)]  # modulo để chỉ số không vượt biên
    img = load_image(zip_file, row["image"])
    draw_bezier_lanes(
        img,
        row["lanes_bezier"],
        title=f"{dataset} | {row['raw_file']} | {row['num_lanes']} lanes (Bézier từ nhãn)",
    )


if __name__ == "__main__":
    df_tusimple = get_bezier_label_TuSimple()
    print("== TuSimple ==")
    print("Tổng số mẫu:", len(df_tusimple))
    print("Số ảnh tồn tại trong zip:", int(df_tusimple["image_exists"].sum()))
    print("Phân bố số làn:")
    print(df_tusimple["num_lanes"].value_counts().sort_index())
    show_label(df_tusimple, tusimple_zip, "TuSimple", index=66)

    df_culane = get_bezier_label_CULane()
    print("\n== CULane ==")
    print("Tổng số mẫu:", len(df_culane))
    print("Số ảnh tồn tại trong zip:", int(df_culane["image_exists"].sum()))
    print("Phân bố số làn:")
    print(df_culane["num_lanes"].value_counts().sort_index())
    show_label(df_culane, culane_zip, "CULane", index=26)
