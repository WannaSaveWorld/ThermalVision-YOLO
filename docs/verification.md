# Verification record

Hardware: RTX 5060, 8GB class, compute capability 12.0. Date: 2026-11-29.

## Verified locally

- Python 3.12.16; PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128.
- AMP CUDA convolution forward/backward and torchvision CUDA NMS.
- 30 pytest tests plus 7 regression subtests: data conversion, paired ordering, invalid data, donor backbone weight transfer, loss gradients, checkpoint resume/historical best, fixed-shape ONNX parity, tracking association, CLI, preprocessing and split-preserving portfolio subsets.
- Single-modal, Concat RGB-T and adaptive RGB-T: one GPU epoch on four explicitly synthetic images, with finite losses.
- Standard/single-modal and adaptive models: ONNX Runtime CUDA and TensorRT 10.16.1.11 FP16 raw-output consistency checks at fixed size64.
- Adaptive model: batch2 six-channel 320x320 AMP loss backward; batch1 320x320 PyTorch/ORT CUDA/TRT FP16 output consistency and 50-warmup/200-iteration timing.
- Synthetic five-frame video pipeline, actual ByteTrack association unit test, synthetic detector evaluation/report output.

Machine-readable reports: `environment_verified.json`, `synthetic_smoke_verified.json`, `deployment_smoke_verified.json`, `hardware_320_verified.json`. These are execution evidence, **not trained FLIR/LLVIP performance**. Random-weight timings include host/device transfers and postprocessing; they are not trained-model performance measurements.

The four pytest warnings are expected fixed-shape TorchScript ONNX deprecation/tracing warnings. Dynamic spatial shape and dynamic batch are not supported by this version.

## Not established

- Robustness across weather, independent capture scenes or additional datasets. Complete official-test measurements for the recorded training runs are in `results.md` and `optimized_results.json`.
- A matched-budget fusion ablation or isolated pretrained-initialization benefit. Initial subset experiments are recorded separately from optimized full-data runs.
- Meaningful tracking quality without trajectory labels, GUI, embedded hardware or production deployment.

## GitHub CI

The [CPU test workflow](https://github.com/WannaSaveWorld/ThermalVision-YOLO/actions/workflows/tests.yml) runs lint and tests for pushes and pull requests. Its current status is available on GitHub Actions.

FLIR official MD5/ZIP CRC and LLVIP ZIP CRC were verified before extraction. Raw datasets and archive parts remain local and ignored by Git. Real-data fine-tuning, backend evaluation, timing and sampled-sequence tracking have completed; see `results.md`.

## Optimized full-data verification (2026-11-30)

Full LLVIP/FLIR official test partitions, trained416 ONNX/TRT, accuracy/timing and updated demos completed. See results.md and optimized_results.json. Legacy FP16 raw allclose is false and disclosed; detection-domain numerical bounds and full-test AP retention pass. 30 tests plus7 subtests and Ruff pass.
