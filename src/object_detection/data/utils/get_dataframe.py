import io
import json
import os
import posixpath
import zipfile

import pandas as pd
from PIL import Image

COLUMNS = ["dataset", "split", "image", "width", "height", "label"]
category_map = {
    # --- people ---
    "pedestrian": "pedestrian",                    # BDD100K
    "person": "pedestrian",                        # IDD
    "other person": "pedestrian",                  # BDD100K (e.g. wheelchair, road worker)
    "human--person--individual": "pedestrian",     # Mapillary Vistas v2.0

    "rider": "rider",                              # BDD100K, IDD
    "human--rider--bicyclist": "rider",            # Mapillary Vistas v2.0
    "human--rider--motorcyclist": "rider",         # Mapillary Vistas v2.0
    "human--rider--other-rider": "rider",          # Mapillary Vistas v2.0

    # --- two-wheelers ---
    "bicycle": "bicycle",                          # BDD100K, IDD
    "object--vehicle--bicycle": "bicycle",         # Mapillary Vistas v2.0

    "motorcycle": "motorcycle",                    # BDD100K, IDD
    "object--vehicle--motorcycle": "motorcycle",   # Mapillary Vistas v2.0

    # --- 4+ wheel / motorized road vehicles -> single "vehicle" class ---
    "car": "vehicle",                              # BDD100K, IDD
    "truck": "vehicle",                            # BDD100K, IDD
    "bus": "vehicle",                              # BDD100K, IDD
    "other vehicle": "vehicle",                    # BDD100K
    "autorickshaw": "vehicle",                     # IDD
    "caravan": "vehicle",                          # IDD
    "vehicle fallback": "vehicle",                 # IDD
    "object--vehicle--car": "vehicle",             # Mapillary Vistas v2.0
    "object--vehicle--bus": "vehicle",             # Mapillary Vistas v2.0
    "object--vehicle--truck": "vehicle",           # Mapillary Vistas v2.0
    "object--vehicle--caravan": "vehicle",         # Mapillary Vistas v2.0
    "object--vehicle--other-vehicle": "vehicle",   # Mapillary Vistas v2.0

    # --- kept as distinct labels so they're auditable, then filtered out
    # by DROPPED_CATEGORIES below (not folded into "vehicle") ---
    "train": "train",                              # BDD100K, IDD
    "object--vehicle--on-rails": "train",          # Mapillary Vistas v2.0

    "trailer": "trailer",                          # BDD100K, IDD
    "object--vehicle--trailer": "trailer",         # Mapillary Vistas v2.0

    "animal": "animal",                            # IDD

    "traffic light": "traffic_light",              # BDD100K, IDD
    "traffic sign": "traffic_sign",                # BDD100K, IDD

    "object--vehicle--boat": "other",              # Mapillary Vistas v2.0 - not a road vehicle
    "object--vehicle--wheeled-slow": "other",      # Mapillary Vistas v2.0 - carts/wheelchairs, no clean bucket

    # NOTE: Mapillary's "void--ego-vehicle" / "void--car-mount" and every
    # non-road-user class (sky, road, buildings, lane markings, poles, ...)
    # are intentionally left out of this map. They come back from .map() as
    # NaN and get dropped, instead of accidentally landing in "vehicle".
}

# "rider" is not dropped here: it is merged into the bicycle/motorcycle box it rides on.
DROPPED_CATEGORIES = {
    "other", "train", "trailer", "animal",
    "traffic_light", "traffic_sign",
}
# Mapillary regions covering many unlabeled people/vehicles; images containing them are removed.
CROWD_CATEGORIES = {"human--person--person-group", "object--vehicle--vehicle-group"}
IDD_CLASS_NAMES = {
    0: "animal",
    1: "autorickshaw",
    2: "bicycle",
    3: "bus",
    4: "car",
    5: "caravan",
    6: "motorcycle",
    7: "person",
    8: "rider",
    9: "traffic light",
    10: "traffic sign",
    11: "trailer",
    12: "train",
    13: "truck",
    14: "vehicle fallback",
}
# List order is the YOLO class id: must match data.yaml.
CLASS_NAMES = ["pedestrian", "bicycle", "motorcycle", "vehicle"]
_CATEGORY_COLOR_ORDER = sorted(set(category_map.values()))


class _DirArchive:
    """Read-only directory with the subset of the ZipFile API used here.

    Kaggle mounts datasets already extracted, with the same layout as the zip download,
    so member names stay identical whether the source is a .zip or a folder.
    """

    def __init__(self, root):
        self.root = root

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def namelist(self):
        names = []
        for dirpath, _, filenames in os.walk(self.root):
            rel = os.path.relpath(dirpath, self.root).replace(os.sep, "/")
            prefix = "" if rel == "." else rel + "/"
            names.extend(prefix + f for f in filenames)
        return names

    def open(self, name):
        return open(os.path.join(self.root, *name.split("/")), "rb")

    def read(self, name):
        with self.open(name) as f:
            return f.read()


def open_archive(path):
    """Open a dataset given either as a .zip file or as its extracted folder."""
    return _DirArchive(path) if os.path.isdir(path) else zipfile.ZipFile(path)


def _polygon_bbox(polygon):
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return [min(xs), min(ys), max(xs), max(ys)]


def get_bdd100k_dataframe(zip_path, image_set="100k"):
    dataset = "BDD100K"
    image_root = f"bdd100k/bdd100k/images/{image_set}"
    label_members = {
        "train": "labels/det_v2_train_release.json",
        "val": "labels/det_v2_val_release.json",
    }

    rows = []
    with open_archive(zip_path) as zf:
        names = zf.namelist()
        available = set(names)
        for split in ("train", "val", "test"):
            labels = {}
            member = label_members.get(split)
            if member in available:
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
    with open_archive(zip_path) as zf:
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


def get_IDD_dataframe(zip_path):
    dataset = "IDD"
    root = "IDDDetectionsYOLODataset"
    folders = {"train": "train", "val": "val", "test": "test"}

    rows = []
    with open_archive(zip_path) as zf:
        names = zf.namelist()
        available = set(names)
        for split, folder in folders.items():
            image_prefix = f"{root}/{folder}/images/"
            label_prefix = f"{root}/{folder}/labels/"
            for name in names:
                if not (name.startswith(image_prefix) and name.lower().endswith((".jpg", ".png"))):
                    continue
                key = posixpath.splitext(posixpath.basename(name))[0]
                label_member = f"{label_prefix}{key}.txt"

                # YOLO labels don't carry image size, so read it from the image itself;
                # IDD mixes 1280x720 and 1920x1080 sources, unlike BDD100K's fixed 1280x720.
                with zf.open(name) as f, Image.open(f) as image:
                    width, height = image.size

                boxes = []
                if label_member in available:
                    for line in zf.read(label_member).decode("utf-8").splitlines():
                        if not line.strip():
                            continue
                        cls_id, xc, yc, w, h = line.split()
                        xc, yc, w, h = float(xc), float(yc), float(w), float(h)
                        boxes.append(
                            {
                                "category": IDD_CLASS_NAMES[int(cls_id)],
                                "bbox": [
                                    (xc - w / 2) * width,
                                    (yc - h / 2) * height,
                                    (xc + w / 2) * width,
                                    (yc + h / 2) * height,
                                ],
                            }
                        )
                rows.append((dataset, split, name, width, height, boxes))

    return pd.DataFrame(rows, columns=COLUMNS)


# Source (.zip or folder) per image-path prefix, used by show_img. Filled by get_all_dataframe.
_SOURCES = {
    "bdd100k/": "BDD100K.zip",
    "coco": "COCO.zip",
    "Mapillary Vistas/": "Mapillary_Vistas.zip",
    "IDDDetectionsYOLODataset/": "IDD.zip",
}


def get_all_dataframe(bdd100k_zip=None, mapillary_zip=None, idd_zip=None):
    """Each argument is a dataset .zip or its extracted folder (e.g. a Kaggle input dir)."""
    frames = []
    if bdd100k_zip:
        _SOURCES["bdd100k/"] = bdd100k_zip
        frames.append(get_bdd100k_dataframe(bdd100k_zip))

    if mapillary_zip:
        _SOURCES["Mapillary Vistas/"] = mapillary_zip
        frames.append(get_mapillary_dataframe(mapillary_zip))

    if idd_zip:
        _SOURCES["IDDDetectionsYOLODataset/"] = idd_zip
        frames.append(get_IDD_dataframe(idd_zip))

    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _zip_for_image(img_path):
    for prefix, source in _SOURCES.items():
        if img_path.startswith(prefix):
            return source
    raise ValueError(f"Unknown dataset for image path: {img_path}")


def show_img(img_path: str, categories=None, bboxes=None, normalized=False):
    """Render an image with its bboxes overlaid, using Ultralytics' own Annotator/colors
    (same look as YOLO's results.plot()) instead of a hand-rolled PIL draw. Categories/
    bboxes must be passed in explicitly (e.g. df.loc[idx, ["category", "bbox"]]) instead
    of being looked up from an exported CSV, so this reflects whatever `df` looks like at
    the call site -- not a possibly stale/differently-filtered file on disk. Pass
    normalized=True once bbox has gone through the "Normalize bbox" step (YOLO cx/cy/w/h);
    otherwise bbox is assumed to be absolute pixel [x1, y1, x2, y2], as it is for most of
    the pipeline."""
    # Imported here so modules that only need the constants (e.g. export_yolo.py) don't require ultralytics.
    from ultralytics.utils.plotting import Annotator, colors

    zip_path = _zip_for_image(img_path)
    with open_archive(zip_path) as zf:
        image = Image.open(io.BytesIO(zf.read(img_path))).convert("RGB")
    img_width, img_height = image.size

    if not categories or not bboxes:
        return image

    annotator = Annotator(image, pil=True)
    for category, bbox in zip(categories, bboxes):
        if normalized:
            x_center, y_center, box_width, box_height = bbox
            x1 = (x_center - box_width / 2) * img_width
            y1 = (y_center - box_height / 2) * img_height
            x2 = (x_center + box_width / 2) * img_width
            y2 = (y_center + box_height / 2) * img_height
        else:
            x1, y1, x2, y2 = bbox
        color_idx = _CATEGORY_COLOR_ORDER.index(category) if category in _CATEGORY_COLOR_ORDER else 0
        annotator.box_label([x1, y1, x2, y2], str(category), color=colors(color_idx))

    return annotator.result()