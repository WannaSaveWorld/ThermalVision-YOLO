"""Data conversion and explicit RGB-first paired image contracts."""

import json
import math
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image


def coco_to_yolo(source: Path, output: Path, class_ids: list[int]) -> dict:
    source, output = Path(source), Path(output)
    data = json.loads(source.read_text(encoding="utf-8"))
    if len(set(class_ids)) != len(class_ids):
        raise ValueError("Duplicate category IDs")
    categories = {c["id"]: c["name"] for c in data["categories"]}
    if any(c not in categories for c in class_ids):
        raise ValueError("Unknown category ID")
    mapping = {c: i for i, c in enumerate(class_ids)}
    images = {im["id"]: im for im in data["images"]}
    lines = {i: [] for i in images}
    invalid = ignored = 0
    paths = {}
    for ident, im in images.items():
        path = Path(im["file_name"])
        if path.is_absolute() or ".." in path.parts or ":" in str(path):
            raise ValueError("Unsafe image path")
        target = output / path.with_suffix(".txt")
        if target in paths.values():
            raise ValueError("Image names collide after label conversion")
        if im["width"] <= 0 or im["height"] <= 0:
            raise ValueError("Invalid image size")
        paths[ident] = target
    for ann in data["annotations"]:
        if ann["image_id"] not in images:
            raise ValueError("Annotation references missing image")
        if ann["category_id"] not in mapping:
            ignored += 1
            continue
        im = images[ann["image_id"]]
        w, h = im["width"], im["height"]
        x, y, bw, bh = ann["bbox"]
        if not all(math.isfinite(v) for v in [x, y, bw, bh]) or bw <= 0 or bh <= 0:
            invalid += 1
            continue
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + bw), min(h, y + bh)
        if x2 <= x1 or y2 <= y1:
            invalid += 1
            continue
        values = [(x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h]
        lines[ann["image_id"]].append(
            str(mapping[ann["category_id"]]) + " " + " ".join(f"{v:.8f}" for v in values)
        )
    if any(p.exists() for p in paths.values()):
        raise FileExistsError("Output labels already exist")
    for ident, target in paths.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines[ident]), encoding="utf-8")
    report = {
        "images": len(images),
        "invalid_boxes": invalid,
        "ignored_categories": ignored,
        "names": [categories[c] for c in class_ids],
        "category_mapping": mapping,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def read_rgb(path: Path) -> np.ndarray:
    """Read display-ready 8-bit input; never silently clip radiometric image values."""
    with Image.open(path) as image:
        if image.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            raise ValueError("Explicitly normalize high-bit-depth image before reading as RGB")
        return np.asarray(image.convert("RGB"))


def paired_image(rgb_path: Path, ir_path: Path) -> np.ndarray:
    """Return uint8 HWC [R,G,B,IR,IR,IR], rejecting unpaired inputs."""
    rgb = read_rgb(rgb_path)
    with Image.open(ir_path) as image:
        if image.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
            raise ValueError("Map high-bit-depth IR explicitly before pairing")
        ir = np.asarray(image.convert("L"))
    if rgb.shape[:2] != ir.shape:
        raise ValueError("RGB and IR image sizes differ")
    return np.concatenate([rgb, np.repeat(ir[..., None], 3, axis=2)], axis=2)


def flip_pair(image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shared horizontal flip; boxes are normalized xywh without class ID."""
    if image.ndim != 3 or image.shape[2] != 6:
        raise ValueError("Expected six channels")
    result = boxes.copy()
    result[:, 0] = 1 - result[:, 0]
    return np.ascontiguousarray(image[:, ::-1]), result


def prepare_llvip(source: Path, output: Path, seed: int = 42) -> dict:
    """Convert official folders; hold out filename-prefix groups from train.

    Prefix groups are a reproducible filename heuristic, not proof of sequence independence.
    Pascal VOC one-based inclusive coordinates are converted to zero-based half-open boxes.
    """
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    train = sorted((source / "visible/train").glob("*.jpg"))
    test = sorted((source / "visible/test").glob("*.jpg"))
    if not train or not test:
        raise ValueError("Expected visible/train and visible/test JPEGs")
    groups = sorted({p.stem[:2] for p in train})
    if len(groups) < 2:
        raise ValueError("At least two filename-prefix groups needed for validation split")
    random.Random(seed).shuffle(groups)
    val_groups = set(groups[: max(1, round(len(groups) * 0.2))])
    splitfiles = {
        "train": [p for p in train if p.stem[:2] not in val_groups],
        "val": [p for p in train if p.stem[:2] in val_groups],
        "test": test,
    }
    parsed = []
    for split, files in splitfiles.items():
        for rgb in files:
            original_split = "test" if split == "test" else "train"
            ir = source / "infrared" / original_split / rgb.name
            ann = source / "Annotations" / (rgb.stem + ".xml")
            if not ir.is_file() or not ann.is_file():
                raise FileNotFoundError(f"Missing pair or annotation: {rgb.name}")
            with Image.open(rgb) as im:
                w, h = im.size
            with Image.open(ir) as im:
                if im.size != (w, h):
                    raise ValueError("Paired image dimensions differ")
            lines = []
            for obj in ET.parse(ann).getroot().findall("object"):
                if obj.findtext("name") not in ("person", "pedestrian"):
                    raise ValueError("Unexpected LLVIP class")
                b = obj.find("bndbox")
                x1, y1 = float(b.findtext("xmin")) - 1, float(b.findtext("ymin")) - 1
                x2, y2 = float(b.findtext("xmax")), float(b.findtext("ymax"))
                if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                    raise ValueError("Invalid VOC bounding box")
                lines.append(
                    "0 "
                    + " ".join(
                        f"{v:.8f}"
                        for v in [(x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h]
                    )
                )
            parsed.append((split, rgb, ir, lines))
    # Validate every sample before writing outputs.
    for split, rgb, ir, lines in parsed:
        for modality, path in [("visible", rgb), ("infrared", ir)]:
            dest = output / modality / "images" / split / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            label = output / modality / "labels" / split / (path.stem + ".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(lines), encoding="utf-8")
    manifest = {split: [p.stem for p in files] for split, files in splitfiles.items()}
    report = {
        "counts": {split: len(files) for split, files in splitfiles.items()},
        "seed": seed,
        "grouping": "first two filename characters; heuristic, not independently verified scene IDs",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "conversion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
