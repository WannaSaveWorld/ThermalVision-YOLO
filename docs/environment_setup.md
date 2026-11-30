# Verified Windows environment

This project uses a dedicated Python environment. Do not replace an existing research environment or upgrade the system GPU driver as a routine install step.

Local paths: repository `D:/ThermalVision-YOLO`, Miniforge `.tools/miniforge3`, environment `.envs/thermal_yolo`. The locally downloaded Miniforge 26.9.4-2 installer SHA-256 was `9d83983669bc5d3b5dd4c631454bf953c3caf4ac78b9c9ada9971e5b021d83c3`, verified against its official release checksum before installation.

From a shell with Conda available, inside a fresh checkout:

```powershell
conda create --prefix ./.envs/thermal_yolo python=3.12 pip
conda activate ./.envs/thermal_yolo
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev,deploy]" lap
python -m pip install tensorrt-cu12==10.16.1.11
python -m thermalvision environment
python -m pytest -q
```

The local `.\activate.ps1` additionally sets project cache directories; its Miniforge hook path applies to the prepared local installation. Adapt the Conda hook location for another machine. No permanent PATH or shell profile changes are required.

Verified versions: Python 3.12.16, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Ultralytics 8.4.220, ONNX Runtime GPU 1.23.2, TensorRT CUDA12 10.16.1.11. See `environment_verified.json` for GPU architecture and CUDA operation checks; `requirements-lock-windows.txt` snapshots the complete installed environment, including development/download utilities.

Do not blindly upgrade ONNX Runtime: version 1.32.0 on this machine requested CUDA13 DLLs while PyTorch supplied CUDA12.8. The tested 1.23.2 CUDA12 wheel is pinned. The GPU driver reporting CUDA13.4 does not mean those CUDA13 user-mode libraries exist in the environment.

ONNX export currently uses fixed-shape TorchScript tracing at opset17. The expected deprecation/tracing warnings are documented; they do not imply dynamic-shape support. Re-export for each input size. TensorRT FP16 may use FP32 for selected operations, and engine portability is not assumed.

Only load trusted PyTorch checkpoints: custom model loading requires Python object deserialization. Do not use arbitrary untrusted `.pt` files downloaded from unknown sources.
