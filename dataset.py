"""Validate split manifests and load images for the classifiers."""
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

PROJECT = "GameVision"
BASE_FIELDS = ("path", "label", "group", "split", "source", "rights")
FIELDS = BASE_FIELDS + (("season",) if PROJECT == "JapanLens" else ())
SPLITS = ("train", "val", "test")
SEASONS = ("spring", "summer", "autumn", "winter")


def read_manifest(manifest, root):
    root = Path(root).resolve()
    with Path(manifest).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"CSV must contain: {', '.join(FIELDS)}")
        rows = [{key: (row[key] or "").strip() for key in FIELDS} for row in reader]
    groups = {}
    paths = set()
    for row in rows:
        if not all(row.values()) or row["split"] not in SPLITS:
            raise ValueError(f"Missing field or invalid split for {row['path']!r}")
        if PROJECT == "JapanLens" and row["season"] not in SEASONS:
            raise ValueError(f"Invalid capture season for {row['path']}")
        relative = Path(row["path"])
        path = (root / relative).resolve()
        if relative.anchor or not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Expected an existing image path relative to --root: {relative}")
        if path in paths:
            raise ValueError(f"Repeated image path: {relative}")
        paths.add(path)
        split = row["split"]
        if groups.setdefault(row["group"], split) != split:
            raise ValueError(f"Group appears in more than one split: {row['group']}")
        row["file"] = path
    labels = sorted({row["label"] for row in rows})
    if len(labels) < 2:
        raise ValueError("Provide at least two classes")
    for split in SPLITS:
        present = {row["label"] for row in rows if row["split"] == split}
        if present != set(labels):
            raise ValueError(f"Missing classes in {split}: {sorted(set(labels) - present)}")
    return rows, labels


def verify_images(rows):
    snapshot = hashlib.sha256()
    hashes = {}
    for row in rows:
        path = row["file"]
        with Image.open(path) as image:
            ImageOps.exif_transpose(image).convert("RGB").load()
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in hashes:
            raise ValueError(f"Byte-identical images: {hashes[digest]} and {row['path']}")
        hashes[digest] = row["path"]
        snapshot.update(bytes.fromhex(digest))
    return snapshot.hexdigest()


def read_boxes(path):
    boxes = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(boxes, list) or not boxes:
        raise ValueError("Provide a nonempty JSON list of HUD rectangles")
    for box in boxes:
        if (not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) for v in box)):
            raise ValueError("Each HUD rectangle must be [left, top, right, bottom]")
        left, top, right, bottom = box
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("HUD rectangle coordinates must be ordered within [0, 1]")
    return boxes


def load_image(path, boxes=()):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    if boxes:
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for left, top, right, bottom in boxes:
            draw.rectangle(
                (int(left * width), int(top * height),
                 int(right * width + 0.999999) - 1, int(bottom * height + 0.999999) - 1),
                fill=(114, 114, 114),
            )
    return image


class ImageDataset:
    def __init__(self, rows, labels, transform, boxes=()):
        self.rows = rows
        self.indices = {label: index for index, label in enumerate(labels)}
        self.transform = transform
        self.boxes = boxes

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.transform(load_image(row["file"], self.boxes)), self.indices[row["label"]]

