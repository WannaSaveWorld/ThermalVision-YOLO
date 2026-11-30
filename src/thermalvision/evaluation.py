"""One-to-one detection matching and official Ultralytics AP computation."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from thermalvision.data import paired_image, read_rgb
from thermalvision.inference import box_iou


def match_detections(gt, pred, thresholds):
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    correct = np.zeros((len(pred), len(thresholds)), dtype=bool)
    if not len(gt) or not len(pred):
        return correct
    overlaps = box_iou(pred[:, :4], gt[:, 1:5])
    for column, threshold in enumerate(thresholds):
        used = set()
        for i in np.argsort(-pred[:, 4], kind="stable"):
            candidates = [
                j
                for j in range(len(gt))
                if j not in used and gt[j, 0] == pred[i, 5] and overlaps[i, j] >= threshold
            ]
            if candidates:
                j = max(candidates, key=lambda j: overlaps[i, j])
                used.add(j)
                correct[i, column] = True
    return correct


def evaluate(detector, images, output):
    from ultralytics.utils.metrics import ap_per_class

    from thermalvision.training import DetectionDataset

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = sorted(p for p in Path(images).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not files:
        raise ValueError("No evaluation images")
    stats = []
    bad = []
    for path in files:
        if detector.channels == 6:
            im = paired_image(path, DetectionDataset.ir_path(path))
        else:
            im = read_rgb(path)
        h, w = im.shape[:2]
        raw = DetectionDataset.label_path(path).read_text().strip()
        labels = np.array([list(map(float, l.split())) for l in raw.splitlines()], np.float32).reshape(-1, 5)
        gt = labels.copy()
        gt[:, 1] = (labels[:, 1] - labels[:, 3] / 2) * w
        gt[:, 3] = (labels[:, 1] + labels[:, 3] / 2) * w
        gt[:, 2] = (labels[:, 2] - labels[:, 4] / 2) * h
        gt[:, 4] = (labels[:, 2] + labels[:, 4] / 2) * h
        pred = detector.predict(im, confidence=0.001, iou=0.7)
        correct = match_detections(gt, pred, np.linspace(0.5, 0.95, 10))
        stats.append((correct, pred[:, 4], pred[:, 5], gt[:, 0]))
        selected = pred[pred[:, 4] >= 0.25]
        matched = match_detections(gt, selected, [0.5])
        tp = int(matched.sum())
        fp = len(selected) - tp
        fn = len(gt) - tp
        if fp or fn:
            bad.append({"image": str(path), "tp": tp, "fp": fp, "fn": fn, "confidence": 0.25, "iou": 0.5})
            canvas = Image.fromarray(im[:, :, :3])
            draw = ImageDraw.Draw(canvas)
            for row in gt:
                draw.rectangle(row[1:5].tolist(), outline="lime", width=2)
            for row in selected:
                draw.rectangle(row[:4].tolist(), outline="red", width=2)
            folder = output / "bad_cases"
            folder.mkdir(exist_ok=True)
            canvas.save(folder / (str(len(bad)) + "_" + path.name))
    tp, conf, pred_cls, target_cls = [np.concatenate([s[i] for s in stats], axis=0) for i in range(4)]
    if not len(target_cls):
        raise ValueError("Cannot calculate detection AP without GT targets")
    if tp.any():
        values = ap_per_class(
            tp,
            conf,
            pred_cls,
            target_cls,
            plot=True,
            save_dir=output,
            names=detector.metadata.get("names", {}),
        )
        report = {
            "precision": float(values[2].mean()),
            "recall": float(values[3].mean()),
            "mAP50": float(values[5][:, 0].mean()),
            "mAP50_95": float(values[5].mean()),
            "class_ids": values[6].tolist(),
            "class_ap": values[5].tolist(),
        }
    else:
        report = {
            "precision": 0.0,
            "recall": 0.0,
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "class_ids": np.unique(target_cls).tolist(),
        }
    report.update(
        {
            "images": len(files),
            "targets": len(target_cls),
            "ap_confidence": 0.001,
            "nms_iou": 0.7,
            "precision_recall_operating_point": "Ultralytics mean-F1 optimum when matches exist",
            "scope": "No COCO crowd/ignore annotations; YOLO-format box evaluation",
        }
    )
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "bad_cases.json").write_text(json.dumps(bad, indent=2), encoding="utf-8")
    return report
