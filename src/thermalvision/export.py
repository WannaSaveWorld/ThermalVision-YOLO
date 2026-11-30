"""Fixed-shape, raw-output exports. Preprocessing/NMS remain shared outside the graph."""

import json
from pathlib import Path

import torch

from thermalvision.inference import Detector


class RawOutput(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)
        return output[0] if isinstance(output, tuple) else output


def export_onnx(weights, output, size=640, device="cpu"):
    import onnx

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    detector = Detector(weights, device=device, size=size)
    model = RawOutput(detector.model).eval()
    example = torch.zeros(1, detector.channels, size, size, device=device)
    # Legacy tracing is deliberate: the official detector caches grids in Python.
    # Pre-run once, then trace fixed-shape graph and check it in a fresh ORT session.
    with torch.no_grad():
        model(example)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        str(output),
        input_names=["images"],
        output_names=["predictions"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(output))
    metadata = {
        "channels": detector.channels,
        "imgsz": size,
        "channel_order": "RGB|IR" if detector.channels == 6 else "RGB",
        "normalization": "uint8 / 255",
        "output": "[1,4+nc,anchors] xywh pixels plus class probabilities",
        "names": detector.model.names,
        "nms": "external class-aware shared numpy NMS",
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def build_engine(onnx_path, output, fp16=True, workspace_gb=1):
    import tensorrt as trt

    if not trt.__version__.startswith("10."):
        raise RuntimeError("This builder adapter requires tested TensorRT 10.x")
    output = Path(output)
    onnx_path = Path(onnx_path)
    if output.exists():
        raise FileExistsError(output)
    logger = trt.Logger(trt.Logger.WARNING)
    with (
        trt.Builder(logger) as builder,
        builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network,
        builder.create_builder_config() as config,
    ):
        with trt.OnnxParser(network, logger) as parser:
            if not parser.parse(onnx_path.read_bytes()):
                raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * 1024**3))
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise RuntimeError("TensorRT engine build failed")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(bytes(engine))
    meta = json.loads(onnx_path.with_suffix(onnx_path.suffix + ".json").read_text())
    meta.update({"tensorrt": trt.__version__, "fp16_enabled": fp16, "gpu": torch.cuda.get_device_name(0)})
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
