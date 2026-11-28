import ast
import io
import json
import posixpath
import warnings
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

COLUMNS = ["dataset", "split", "image", "width", "height", "label"]


class _DirSource:
    """zipfile.ZipFile's read interface, backed by an already-extracted directory."""

    def __init__(self, root):
        self.root = Path(root)

    def namelist(self):
        return [p.relative_to(self.root).as_posix()
                for p in self.root.rglob("*") if p.is_file()]

    def open(self, member):
        return open(self.root / member, "rb")

    def read(self, member):
        return (self.root / member).read_bytes()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def open_source(path):
    """Accept either a .zip archive or an extracted directory tree.

    Kaggle unpacks archives when a dataset is created, so on a kernel these datasets arrive as
    directories while locally they are zips. The member names are identical either way
    (`bdd100k/bdd100k/images/...`, `Mapillary Vistas/training/images/...`), so every loader below
    works unchanged against both.
    """
    p = Path(path)
    return _DirSource(p) if p.is_dir() else zipfile.ZipFile(p)


# Mapillary Vistas labels are kept with their full namespace: the last "--" segment
# alone is ambiguous ("back" belongs to both object--sign--back and
# object--traffic-sign--back, "other" to both object--sign--other and
# object--traffic-light--other, "pedestrians"/"cyclists" are traffic light types
# that read like people).
category_map = {
    # BDD100K - flat names
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "train": "train",
    "trailer": "trailer",
    "other vehicle": "other_vehicle",
    "pedestrian": "pedestrian",
    "other person": "pedestrian",
    "rider": "rider",
    "traffic light": "traffic_light",
    "traffic sign": "traffic_sign",
    # Mapillary Vistas - vehicles
    "object--vehicle--car": "car",
    "object--vehicle--truck": "truck",
    "object--vehicle--bus": "bus",
    "object--vehicle--motorcycle": "motorcycle",
    "object--vehicle--bicycle": "bicycle",
    "object--vehicle--on-rails": "train",
    "object--vehicle--trailer": "trailer",
    "object--vehicle--caravan": "trailer",
    "object--vehicle--boat": "other_vehicle",
    "object--vehicle--other-vehicle": "other_vehicle",
    "object--vehicle--vehicle-group": "other_vehicle",
    "object--vehicle--wheeled-slow": "other_vehicle",
    # Mapillary Vistas - people (riders are people, not vehicles)
    "human--person--individual": "pedestrian",
    "human--person--person-group": "pedestrian",
    "human--rider--bicyclist": "rider",
    "human--rider--motorcyclist": "rider",
    "human--rider--other-rider": "rider",
    # Mapillary Vistas - traffic lights
    "object--traffic-light--general-single": "traffic_light",
    "object--traffic-light--general-upright": "traffic_light",
    "object--traffic-light--general-horizontal": "traffic_light",
    "object--traffic-light--pedestrians": "traffic_light",
    "object--traffic-light--cyclists": "traffic_light",
    "object--traffic-light--other": "traffic_light",
    # Mapillary Vistas - traffic signs
    "object--traffic-sign--front": "traffic_sign",
    "object--traffic-sign--back": "traffic_sign",
    "object--traffic-sign--direction-front": "traffic_sign",
    "object--traffic-sign--direction-back": "traffic_sign",
    "object--traffic-sign--ambiguous": "traffic_sign",
    "object--traffic-sign--information-parking": "traffic_sign",
    "object--traffic-sign--temporary-front": "traffic_sign",
    "object--traffic-sign--temporary-back": "traffic_sign",
    # Mapillary Vistas - commercial signage, not road signs: kept as negatives
    "object--sign--advertisement": "other",
    "object--sign--store": "other",
    "object--sign--information": "other",
    "object--sign--ambiguous": "other",
    "object--sign--back": "other",
    "object--sign--other": "other",
    # Mapillary Vistas - animals
    "animal--bird": "animal",
    "animal--ground-animal": "animal",
}

def _polygon_bbox(polygon):
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return [min(xs), min(ys), max(xs), max(ys)]


def get_bdd100k_dataframe(zip_path, image_set="100k"):
    dataset = "BDD100K"
    image_root = f"bdd100k/bdd100k/images/{image_set}"
    # Located by FILE NAME rather than a fixed path: the project's zip keeps these at the top
    # level ("labels/det_v2_train_release.json") while other distributions nest them under
    # bdd100k/bdd100k/labels/. A fixed path that misses does not raise -- it silently yields an
    # empty label dict, so every image comes out with zero boxes and the dataset looks merely
    # "unlabelled" instead of broken. Hence the explicit warning below.
    label_names = {
        "train": "det_v2_train_release.json",
        "val": "det_v2_val_release.json",
    }

    rows = []
    with open_source(zip_path) as zf:
        names = zf.namelist()
        by_basename = {}
        for n in names:
            by_basename.setdefault(posixpath.basename(n), n)
        for split in ("train", "val", "test"):
            labels = {}
            member = by_basename.get(label_names.get(split, ""))
            if member is None and split in label_names:
                warnings.warn(f"BDD100K: {label_names[split]} not found in {zip_path}; "
                              f"the '{split}' split will have NO bounding boxes")
            if member is not None:
                with zf.open(member) as f:
                    for item in json.load(f):
                        boxes = []
                        for label in item.get("labels") or []:
                            box = label.get("box2d")
                            if box:
                                boxes.append(
                                    {
                                        "category": label["category"],
                                        "bbox": [box["x1"], box["y1"], box["x2"], box["y2"]],
                                    }
                                )
                        labels[item["name"]] = boxes

            prefix = f"{image_root}/{split}/"
            for name in names:
                if name.startswith(prefix) and name.lower().endswith((".jpg", ".png")):
                    rows.append(
                        (dataset, split, name, 1280, 720, labels.get(posixpath.basename(name), []))
                    )

    return pd.DataFrame(rows, columns=COLUMNS)


def get_mapillary_dataframe(zip_path, version="v2.0"):
    dataset = "Mapillary Vistas"
    root = "Mapillary Vistas"
    folders = {"train": "training", "val": "validation", "test": "testing"}

    rows = []
    with open_source(zip_path) as zf:
        names = zf.namelist()
        available = set(names)
        for split, folder in folders.items():
            prefix = f"{root}/{folder}/images/"
            for name in names:
                if not (name.startswith(prefix) and name.lower().endswith(".jpg")):
                    continue
                key = posixpath.splitext(posixpath.basename(name))[0]
                member = f"{root}/{folder}/{version}/polygons/{key}.json"
                boxes = []
                width = height = None
                if member in available:
                    with zf.open(member) as f:
                        content = json.load(f)
                    width, height = content["width"], content["height"]
                    for obj in content.get("objects", []):
                        boxes.append(
                            {
                                "category": obj["label"],
                                "bbox": _polygon_bbox(obj["polygon"]),
                            }
                        )
                rows.append((dataset, split, name, width, height, boxes))

    return pd.DataFrame(rows, columns=COLUMNS)


def get_all_dataframe(bdd100k_zip=None, mapillary_zip=None):
    frames = []
    if bdd100k_zip:
        frames.append(get_bdd100k_dataframe(bdd100k_zip))
    if mapillary_zip:
        frames.append(get_mapillary_dataframe(mapillary_zip))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _zip_for_image(img_path, roots=None):
    """Which archive/directory holds this image. `roots` overrides the local zip names."""
    roots = roots or {}
    if img_path.startswith("bdd100k/"):
        return roots.get("BDD100K", "BDD100K.zip")
    if img_path.startswith("Mapillary Vistas/"):
        return roots.get("Mapillary Vistas", "Mapillary_Vistas.zip")
    raise ValueError(f"Unknown dataset for image path: {img_path}")


def show_img(img_path: str, labels_csv: str = "labels.csv"):
    zip_path = _zip_for_image(img_path)
    with open_source(zip_path) as zf:
        image = Image.open(io.BytesIO(zf.read(img_path))).convert("RGB")
    img_width, img_height = image.size

    labels = pd.read_csv(labels_csv)
    labels = labels[labels["image"] == img_path]

    draw = ImageDraw.Draw(image)
    for _, row in labels.iterrows():
        categories = row["category"]
        bboxes = row["bbox"]
        if isinstance(categories, str):
            categories = ast.literal_eval(categories)
        if isinstance(bboxes, str):
            bboxes = ast.literal_eval(bboxes)
        if not isinstance(categories, list):
            categories = [categories]
        if not isinstance(bboxes, list):
            bboxes = [bboxes]

        for category, bbox in zip(categories, bboxes):
            if isinstance(bbox, str):
                bbox = ast.literal_eval(bbox)
            # YOLO format: normalized [x_center, y_center, width, height]
            x_center, y_center, box_width, box_height = bbox
            x1 = (x_center - box_width / 2) * img_width
            y1 = (y_center - box_height / 2) * img_height
            x2 = (x_center + box_width / 2) * img_width
            y2 = (y_center + box_height / 2) * img_height
            draw.rectangle([x1, y1, x2, y2], outline="blue", width=3)

            scale = 3
            text = str(category)
            font = ImageFont.load_default()
            text_w, text_h = draw.textbbox((0, 0), text, font=font)[2:]

            label = Image.new("RGB", (text_w, text_h), "blue")
            ImageDraw.Draw(label).text((0, 0), text, font=font, fill="white")
            label = label.resize((text_w * scale, text_h * scale), Image.NEAREST)
            image.paste(label, (int(x1), int(y1)))

    return image