"""Shared preprocessing and NMS across PyTorch, ORT and TensorRT backends."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def preprocess(image: np.ndarray, size: int):
    if image.ndim != 3 or image.shape[2] not in (3, 6):
        raise ValueError("Expected HWC RGB or RGB|IR")
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    px = (size - nw) // 2
    py = (size - nh) // 2
    canvas = np.full((size, size, image.shape[2]), 114, np.uint8)
    for group in range(image.shape[2] // 3):
        resized = np.asarray(
            Image.fromarray(image[:, :, group * 3 : group * 3 + 3]).resize(
                (nw, nh), Image.Resampling.BILINEAR
            )
        )
        canvas[py : py + nh, px : px + nw, group * 3 : group * 3 + 3] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255), {
        "scale": scale,
        "pad": (px, py),
        "shape": (h, w),
    }


def box_iou(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    inter = np.maximum(
        0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    ).prod(2)
    aa = np.maximum(0, a[:, 2:] - a[:, :2]).prod(1)
    bb = np.maximum(0, b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def decode(raw, meta, confidence=0.25, iou=0.45, max_det=300):
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] < 5:
        raise ValueError("Expected [1,4+classes,anchors] YOLO11 output")
    rows = raw[0].T
    cls = rows[:, 4:].argmax(1)
    scores = rows[:, 4:].max(1)
    good = np.isfinite(rows).all(1) & (scores >= confidence) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    rows, cls, scores = rows[good], cls[good], scores[good]
    if not len(rows):
        return np.empty((0, 6), np.float32)
    boxes = np.column_stack([rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2])
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order) and len(keep) < max_det:
        first = order[0]
        keep.append(first)
        rest = order[1:]
        overlap = box_iou(boxes[first : first + 1], boxes[rest])[0]
        order = rest[(overlap <= iou) | (cls[rest] != cls[first])]
    boxes = boxes[keep]
    px, py = meta["pad"]
    h, w = meta["shape"]
    boxes = (boxes - np.array([px, py, px, py])) / meta["scale"]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return np.column_stack([boxes, scores[keep], cls[keep]]).astype(np.float32)


class Detector:
    def __init__(self, weights, backend="pytorch", device="cuda:0", size=640):
        self.backend = backend
        self.size = size
        self.device = device
        self.weights = Path(weights)
        sidecar = self.weights.with_suffix(self.weights.suffix + ".json")
        self.metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        self.channels = self.metadata.get("channels", 3)
        self.size = self.metadata.get("imgsz", size)
        if backend == "pytorch":
            import torch
            from ultralytics import YOLO

            if self.weights.suffix == ".pt":
                # Load only locally trusted weights, which may contain project custom classes.
                checkpoint = torch.load(self.weights, map_location="cpu", weights_only=False)
                if isinstance(checkpoint, dict) and checkpoint.get("thermalvision"):
                    self.model = checkpoint["model"].float()
                else:
                    self.model = YOLO(str(self.weights)).model.float()
            else:
                raise ValueError("PyTorch backend expects a trusted .pt checkpoint")
            self.model.to(device).eval()
            self.metadata["names"] = self.model.names
            if hasattr(self.model, "fusion_kind"):
                self.channels = 6
        elif backend == "onnx":
            import onnxruntime as ort

            provider = "CUDAExecutionProvider" if device.startswith("cuda") else "CPUExecutionProvider"
            if provider not in ort.get_available_providers():
                raise RuntimeError(f"{provider} unavailable")
            if device.startswith("cuda") and hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            options = (
                {"device_id": int(device.split(":")[1]) if ":" in device else 0}
                if device.startswith("cuda")
                else {}
            )
            self.session = ort.InferenceSession(str(self.weights), providers=[(provider, options)])
            if self.session.get_providers()[0] != provider:
                raise RuntimeError("Requested provider did not initialize")
            self.channels = int(self.session.get_inputs()[0].shape[1])
        elif backend == "tensorrt":
            from thermalvision.tensorrt_backend import TensorRTBackend

            self.engine = TensorRTBackend(self.weights, device)
            self.channels = self.engine.input_shape[1]
        else:
            raise ValueError("Unknown backend")
        self.metadata["names"] = {int(k): v for k, v in self.metadata.get("names", {}).items()}

    def forward(self, batch):
        if self.backend == "pytorch":
            import torch

            with torch.inference_mode():
                out = self.model(torch.from_numpy(batch).to(self.device))
                return (out[0] if isinstance(out, tuple) else out).float().cpu().numpy()
        if self.backend == "onnx":
            return self.session.run(None, {self.session.get_inputs()[0].name: batch})[0]
        return self.engine(batch)

    def predict(self, image, confidence=0.25, iou=0.45):
        if image.shape[-1] != self.channels:
            raise ValueError(f"Model expects {self.channels} channels")
        batch, meta = preprocess(image, self.size)
        return decode(self.forward(batch), meta, confidence, iou)
