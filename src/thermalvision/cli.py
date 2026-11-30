"""One explicit command-line interface; heavyweight backends are lazy imports."""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="ThermalVision YOLO training and deployment")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("environment")
    llvip = sub.add_parser("prepare-llvip")
    llvip.add_argument("--source", required=True)
    llvip.add_argument("--output", required=True)
    coco = sub.add_parser("prepare-flir")
    coco.add_argument("--annotations", required=True)
    coco.add_argument("--images", required=True)
    coco.add_argument("--output", required=True)
    coco.add_argument("--split", choices=["train", "val", "test"], required=True)
    coco.add_argument("--class-ids", nargs="+", type=int, required=True)
    training = sub.add_parser("train")
    training.add_argument("--config", required=True)
    training.add_argument("--allow-long-training", action="store_true")
    for name in ["predict", "evaluate", "benchmark", "track"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--weights", required=True)
        cmd.add_argument("--source", required=True)
        cmd.add_argument("--backend", choices=["pytorch", "onnx", "tensorrt"], default="pytorch")
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--imgsz", type=int, default=640)
        cmd.add_argument("--output", required=True)
        cmd.add_argument("--ir")
        if name == "benchmark":
            cmd.add_argument("--iterations", type=int, default=200)
            cmd.add_argument("--warmup", type=int, default=50)
    export = sub.add_parser("export-onnx")
    export.add_argument("--weights", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--imgsz", type=int, default=640)
    export.add_argument("--device", default="cpu")
    trt = sub.add_parser("export-trt")
    trt.add_argument("--onnx", required=True)
    trt.add_argument("--output", required=True)
    trt.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    # Keep library caches in the project unless the caller explicitly configured them.
    project = Path(__file__).resolve().parents[2]
    for key, folder in [
        ("YOLO_CONFIG_DIR", "ultralytics"),
        ("MPLCONFIGDIR", "matplotlib"),
        ("HF_HOME", "huggingface"),
    ]:
        os.environ.setdefault(key, str(project / ".cache" / folder))
    if args.command == "environment":
        import torch
        import torchvision

        result = {
            "python": sys.version,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    elif args.command == "prepare-llvip":
        from thermalvision.data import prepare_llvip

        result = prepare_llvip(Path(args.source), Path(args.output))
    elif args.command == "prepare-flir":
        import shutil

        from thermalvision.data import coco_to_yolo

        source = Path(args.images)
        out = Path(args.output)
        data = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
        # coco_to_yolo validates relative paths; check files before creating outputs.
        for im in data["images"]:
            path = (source / im["file_name"]).resolve()
            if not path.is_relative_to(source.resolve()):
                raise ValueError("Image path escapes source root")
            if not path.is_file():
                raise FileNotFoundError(path)
        result = coco_to_yolo(Path(args.annotations), out / "labels" / args.split, args.class_ids)
        for im in data["images"]:
            dest = out / "images" / args.split / im["file_name"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / im["file_name"], dest)
    elif args.command == "train":
        import yaml

        from thermalvision.training import train

        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        if args.allow_long_training:
            config["allow_long_training"] = True
        result = train(config)
    elif args.command == "export-onnx":
        from thermalvision.export import export_onnx

        result = export_onnx(args.weights, args.output, args.imgsz, args.device)
    elif args.command == "export-trt":
        from thermalvision.export import build_engine

        result = build_engine(args.onnx, args.output, fp16=not args.fp32)
    else:
        from thermalvision.inference import Detector

        detector = Detector(args.weights, args.backend, args.device, args.imgsz)
        if args.command == "track":
            from thermalvision.tracking import track_video

            result = track_video(detector, args.source, args.output)
        elif args.command == "evaluate":
            from thermalvision.evaluation import evaluate

            result = evaluate(detector, args.source, args.output)
        else:
            if args.ir:
                from thermalvision.data import paired_image

                image = paired_image(Path(args.source), Path(args.ir))
            else:
                from thermalvision.data import read_rgb

                image = read_rgb(Path(args.source))
            if args.command == "benchmark":
                from thermalvision.benchmark import benchmark

                result = benchmark(detector, image, args.output, args.warmup, args.iterations)
            else:
                result = {
                    "detections": detector.predict(image).tolist(),
                    "columns": ["x1", "y1", "x2", "y2", "confidence", "class_id"],
                }
                out = Path(args.output)
                if out.exists():
                    raise FileExistsError(out)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
