# ThermalVision-YOLO

**English** | [简体中文](README.zh-CN.md)

A personal computer-vision engineering project for thermal object detection and paired RGB–thermal fusion, built on one official Ultralytics YOLO11 installation.

**Documentation:** [Reproduction guide](docs/reproduction.md) · [Evaluation results](docs/results.md) · [Environment setup](docs/environment_setup.md).

The optimized personal-project run has completed full official-test evaluation, ONNX/TensorRT deployment and a tracking demo. [Results, reproduction and evaluation scope](docs/results.md).

![Fixed LLVIP test examples](docs/assets/optimized_detections.jpg)

| All 3,463 LLVIP test pairs | mAP50 | mAP50-95 |
|---|---:|---:|
| RGB-T, PyTorch FP32 | 89.65% | 50.38% |
| RGB-T, ONNX Runtime CUDA | 89.65% | 50.38% |
| RGB-T, TensorRT FP16 | 89.61% | 50.38% |

RGB-T: 9,123 train / 2,902 validation pairs, 15 epochs, size416, seed42; validation selects the checkpoint. FLIR thermal person/car: 10,742 train / 1,144 validation images, 20 epochs; all3,749 official thermal video-test frames achieve mAP50 **56.19%** and mAP50-95 **30.46%** under the project's YOLO-format evaluation.

RTX5060, size416, batch1: TensorRT end-to-end **23.54 ms / 42.48 FPS**, including preprocessing, transfers and NMS (20 warmups /100 iterations on one repeated image). Full-test mAP50-95 degradation is **0.003 percentage points**. [FP16 numerical diagnostics](docs/results.md#deployment) disclose raw coordinate differences rather than asserting exact equivalence.

[FLIR ByteTrack demo](docs/assets/optimized_tracking.gif):60 ordered dataset frames, illustrative5FPS playback, not a tracking-accuracy or native-frame-rate claim. [Initial subset results](docs/results_v1.md) remain separate. No all-weather or production-deployment claim.

## Scope

- FLIR COCO conversion with explicit category mapping and invalid-box reporting.
- LLVIP paired conversion, reproducible holdout manifest and synchronized geometry.
- YOLO11n single-modal and two-backbone Concat/LAFM detection.
- A project-owned training loop using the official YOLO loss.
- Shared image preprocessing and class-aware NMS for PyTorch, ONNX Runtime and TensorRT.
- Bad-case inspection, official Ultralytics AP computation, explicit timing scopes and ByteTrack video integration.

## Installation

Python 3.12 is used locally. Install matching PyTorch and torchvision CUDA wheels **before** installing this package; do not let a package manager silently replace the intended GPU build. The local GPU is an RTX 5060 with approximately 8GB VRAM. See the [verified environment setup](docs/environment_setup.md), `docs/environment_verified.json` and the Windows lock snapshot.

```powershell
# Local installation prepared by the project bootstrap
. .\activate.ps1
python -m pip install -e ".[dev,deploy]"
python -m thermalvision environment
python -m pytest
```

TensorRT 10.x is a separately installed optional backend. Models use a fixed spatial input shape and batch=1 for first deployment validation. Engine files are hardware/runtime-specific and are not committed.

## Data

Obtain FLIR from its [official website](https://oem.flir.com/solutions/automotive/adas-dataset-form/) and LLVIP from the [official project](https://github.com/bupt-ai-cz/LLVIP). Dataset account/application requirements are not bypassed. Do not upload datasets or redistribute them through this repository.

```powershell
python -m thermalvision prepare-llvip --source data/raw/LLVIP --output data/prepared/LLVIP
python -m thermalvision prepare-flir --annotations data/raw/FLIR/train.json --images data/raw/FLIR/images --output data/prepared/FLIR --split train --class-ids 1 3
```

The FLIR command's class IDs are examples: inspect the actual JSON categories first. Run preparation separately for the official splits. LLVIP preparation expects `visible/{train,test}`, `infrared/{train,test}` and `Annotations/*.xml`. It holds out first-two-character filename groups from official training data; this heuristic is recorded and is not claimed to establish independent scenes. Official test data remain test-only.

Six-channel inputs are **[RGB R,G,B | IR,IR,IR]**, float32 in [0,1]. High-bit-depth thermal images require explicit dynamic-range mapping. LLVIP paired image detection and single-modal video tracking are separate workflows.

## Commands

```powershell
python -m thermalvision train --config configs/llvip_smoke.yaml
python -m thermalvision predict --weights outputs/run/last.pt --source rgb.jpg --ir ir.jpg --output outputs/prediction.json
python -m thermalvision evaluate --weights outputs/run/last.pt --source data/prepared/LLVIP/visible/images/val --output outputs/evaluation
python -m thermalvision export-onnx --weights outputs/run/last.pt --output outputs/model.onnx --imgsz 320
python -m thermalvision export-trt --onnx outputs/model.onnx --output outputs/model.engine
python -m thermalvision benchmark --weights outputs/model.onnx --backend onnx --source rgb.jpg --ir ir.jpg --output outputs/benchmark
python -m thermalvision track --weights single_modal.pt --source video.mp4 --output outputs/tracked.mp4
```

Default training is capped at at most 3 epochs and 64 images. Full training requires an explicit `--allow-long-training` flag and a reviewed configuration. Smoke runs demonstrate plumbing, not final accuracy. `last.pt` saves optimizer/scaler/RNG state and component loss history; set `resume` to a trusted project `last.pt` to continue. If `val_images` is configured, each epoch is evaluated and inference-only `best.pt` is selected by validation mAP50-95; the historical best is retained across resume. This remains a compact training loop, not a production training platform.

Benchmarks report backend **host-to-host roundtrip** (including transfers) and end-to-end latency, not GPU-kernel-only FPS. Model AP and fixed-threshold bad cases are separate outputs. The project selects the highest-scoring class per anchor, unlike the official validator's optional multi-label decoding; AP measures this project's decoding policy. YOLO-format evaluation does not implement COCO crowd/ignore handling. ByteTrack outputs are functional tracking results; no HOTA/IDF1 claim is made without trajectory labels.

## Architecture and provenance

Project-owned adapters live in `src/thermalvision`. No global `site-packages` files are edited and multiple Ultralytics forks are not combined. The adaptive fusion produces two spatial modality weights with softmax along the modality dimension at P3/P4/P5, followed by a shared neck and detection head.

Dependency attribution and reference revisions are recorded in the [third-party notices](THIRD_PARTY_NOTICES.md).

## License

AGPL-3.0-only. Ultralytics and its included tracking implementation retain their upstream authorship and license. Dataset terms are separate from the source-code license.
