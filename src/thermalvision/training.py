"""Transparent single-GPU training using official YOLO loss and project paired loader."""

import json
import random
import time
import uuid
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace

from thermalvision.data import flip_pair, paired_image, read_rgb
from thermalvision.inference import preprocess
from thermalvision.models import RGBTDetectionModel


class DetectionDataset(Dataset):
    def __init__(self, images, size=640, paired=False, augment=False, limit=None, nc=None):
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("limit must be a positive integer or None")
        self.files = sorted(
            p for p in Path(images).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        if limit:
            self.files = self.files[:limit]
        if not self.files:
            raise ValueError("No training images")
        self.size, self.paired, self.augment = size, paired, augment
        self.nc = nc
        for path in self.files:
            if not self.label_path(path).is_file():
                raise FileNotFoundError(self.label_path(path))
            if paired and not self.ir_path(path).is_file():
                raise FileNotFoundError(self.ir_path(path))

    @staticmethod
    def label_path(path):
        parts = list(path.parts)
        if parts.count("images") != 1:
            raise ValueError("Image path needs one images segment")
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")

    @staticmethod
    def ir_path(path):
        parts = list(path.parts)
        if parts.count("visible") != 1:
            raise ValueError("Paired RGB path needs one visible segment")
        parts[parts.index("visible")] = "infrared"
        return Path(*parts)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        if self.paired:
            im = paired_image(path, self.ir_path(path))
        else:
            im = read_rgb(path)
        raw = self.label_path(path).read_text().strip()
        labels = np.asarray(
            [list(map(float, line.split())) for line in raw.splitlines()], dtype=np.float32
        ).reshape(-1, 5)
        if len(labels) and (
            not np.isfinite(labels).all()
            or (labels[:, 1:] < 0).any()
            or (labels[:, 1:] > 1).any()
            or (labels[:, 3:] <= 0).any()
            or (labels[:, 0] < 0).any()
            or (labels[:, 0] != np.floor(labels[:, 0])).any()
            or (self.nc is not None and (labels[:, 0] >= self.nc).any())
        ):
            raise ValueError(f"Invalid labels: {path}")
        if self.augment and random.random() < 0.5:
            if self.paired:
                im, labels[:, 1:] = flip_pair(im, labels[:, 1:])
            else:
                im = np.ascontiguousarray(im[:, ::-1])
                labels[:, 1] = 1 - labels[:, 1]
        h, w = im.shape[:2]
        array, meta = preprocess(im, self.size)
        boxes = labels[:, 1:].copy()
        px, py = meta["pad"]
        scale = meta["scale"]
        boxes[:, 0] = (boxes[:, 0] * w * scale + px) / self.size
        boxes[:, 1] = (boxes[:, 1] * h * scale + py) / self.size
        boxes[:, 2] *= w * scale / self.size
        boxes[:, 3] *= h * scale / self.size
        return {
            "img": torch.from_numpy(array[0]),
            "cls": torch.from_numpy(labels[:, :1].copy()),
            "bboxes": torch.from_numpy(boxes),
            "path": str(path),
        }


def collate(samples):
    return {
        "img": torch.stack([s["img"] for s in samples]),
        "cls": torch.cat([s["cls"] for s in samples]),
        "bboxes": torch.cat([s["bboxes"] for s in samples]),
        "batch_idx": torch.cat([torch.full((len(s["cls"]),), float(i)) for i, s in enumerate(samples)]),
    }


def train(config):
    epochs = int(config.get("epochs", 1))
    limit = config.get("limit", 64)
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer or None")
    if (epochs > 3 or limit is None or limit > 64) and not config.get("allow_long_training", False):
        raise ValueError("Long training requires explicit allow_long_training")
    torch.manual_seed(config.get("seed", 42))
    random.seed(config.get("seed", 42))
    np.random.seed(config.get("seed", 42))
    device = config.get("device", "cuda:0")
    size = int(config.get("imgsz", 320))
    out = Path(config.get("output", "outputs/runs")) / (
        time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    )
    out.mkdir(parents=True, exist_ok=False)
    names = config.get("names", ["person"])
    fusion = config.get("fusion", "single")
    resumed = None
    if config.get("resume"):
        resumed = torch.load(config["resume"], map_location="cpu", weights_only=False)
        if not resumed.get("thermalvision") or "optimizer_state" not in resumed:
            raise ValueError("Resume requires a complete ThermalVision checkpoint")
        original = resumed["config"]
        if original.get("fusion", "single") != fusion or original.get("names", ["person"]) != names:
            raise ValueError("Resume model modality/classes do not match configuration")
        model = resumed["model"].float()
        if hasattr(model, "criterion"):
            delattr(model, "criterion")
    elif fusion == "single":
        model = YOLO(config.get("weights", "yolo11n.yaml")).model.float()
        if model.model[-1].nc != len(names):
            from ultralytics.nn.tasks import DetectionModel

            replacement = DetectionModel("yolo11n.yaml", nc=len(names), verbose=False)
            replacement.load(model, verbose=False)
            model = replacement
        model.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)
    else:
        model = RGBTDetectionModel(nc=len(names), fusion=fusion)
        if config.get("weights"):
            model.load_single_modal(YOLO(config["weights"]).model)
    model.names = dict(enumerate(names))
    model.to(device).train()
    dataset = DetectionDataset(
        config["images"], size, paired=fusion != "single", augment=True, limit=limit, nc=len(names)
    )
    if len(dataset) > 64 and not config.get("allow_long_training", False):
        raise ValueError("Dataset exceeds the smoke-test size limit")
    loader = DataLoader(
        dataset, batch_size=config.get("batch", 2), shuffle=True, num_workers=0, collate_fn=collate
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 0.001), weight_decay=0.0005)
    amp = device.startswith("cuda") and config.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    start_epoch = 0
    if resumed is not None:
        optimizer.load_state_dict(resumed["optimizer_state"])
        scaler.load_state_dict(resumed["scaler_state"])
        history = resumed["history"]
        start_epoch = resumed["epoch"]
        if start_epoch >= epochs:
            raise ValueError("Target epochs must exceed resumed epoch")
        torch.set_rng_state(resumed["torch_rng_state"])
        random.setstate(resumed["python_rng_state"])
        np.random.set_state(resumed["numpy_rng_state"])
        if device.startswith("cuda") and resumed.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all(resumed["cuda_rng_state"])
    best = resumed.get("best_metric", -1) if resumed else -1
    best_model = resumed.get("best_model") if resumed else None
    best_epoch = resumed.get("best_epoch") if resumed else None
    best_history = resumed.get("best_history", []) if resumed else []
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for epoch in range(start_epoch, epochs):
        losses = []
        components = []
        epoch_start = time.perf_counter()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda" if amp else "cpu", enabled=amp):
                loss, loss_items = model(batch)
                loss = loss.sum()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            if isinstance(loss_items, dict):
                # Ultralytics 8.4 returns named components rather than the older tensor vector.
                components.append(
                    [float(loss_items[k].detach()) for k in ["box_loss", "cls_loss", "dfl_loss"]]
                )
            else:
                components.append(loss_items.detach().float().cpu().numpy())
        parts = np.mean(components, axis=0).reshape(-1)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "box_loss": float(parts[0]),
                "cls_loss": float(parts[1]),
                "dfl_loss": float(parts[2]),
                "seconds": time.perf_counter() - epoch_start,
            }
        )
        snapshot = deepcopy(model).cpu()
        if hasattr(snapshot, "criterion"):
            delattr(snapshot, "criterion")
        checkpoint = {
            "thermalvision": True,
            "model": snapshot,
            "epoch": epoch + 1,
            "config": config,
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.startswith("cuda") else None,
        }
        # Keep the last fully validated resume checkpoint intact during validation.
        if config.get("val_images"):
            from thermalvision.evaluation import evaluate
            from thermalvision.inference import Detector

            validation_weights = out / "validation.pt"
            torch.save({"thermalvision": True, "model": snapshot, "inference_only": True}, validation_weights)
            metrics = evaluate(
                Detector(validation_weights, device=device, size=size),
                config["val_images"],
                out / f"val-{epoch + 1}",
            )
            history[-1]["val_map50_95"] = metrics["mAP50_95"]
            if metrics["mAP50_95"] > best:
                best = metrics["mAP50_95"]
                best_model = snapshot
                best_epoch = epoch + 1
                best_history = deepcopy(history)
            validation_weights.unlink()
        checkpoint.update(
            best_metric=best, best_model=best_model, best_epoch=best_epoch, best_history=best_history
        )
        torch.save(checkpoint, out / "last.tmp")
        (out / "last.tmp").replace(out / "last.pt")
        if best_model is not None:
            torch.save(
                {
                    "thermalvision": True,
                    "model": best_model,
                    "epoch": best_epoch,
                    "best_metric": best,
                    "history": best_history,
                    "config": config,
                    "inference_only": True,
                },
                out / "best.tmp",
            )
            (out / "best.tmp").replace(out / "best.pt")
        progress = {
            "epoch": epoch + 1,
            "target_epochs": epochs,
            "images": len(dataset),
            "latest": history[-1],
            "best_epoch": best_epoch,
            "best_metric": best,
        }
        temporary = out / "progress.tmp"
        temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        temporary.replace(out / "progress.json")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "output": str(out),
        "history": history,
        "images": len(dataset),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
