# Reproduction guide

## Environment

Install the versions in [environment setup](environment_setup.md). Local results use
Python3.12, PyTorch2.11 CUDA12.8, Ultralytics8.4.220, ONNX Runtime1.23.2 and TensorRT10.16.
Use `python -m thermalvision environment` to check the active GPU environment.

## Dataset preparation

Acquire [LLVIP](https://bupt-ai-cz.github.io/LLVIP/) and
[FLIR ADAS v2](https://adas-dataset-v2.flirconservator.com/) under their dataset terms.
Extract both under `data/raw`. Full datasets are not included in this repository.

```powershell
python -m thermalvision prepare-llvip --source data/raw/LLVIP --output data/prepared/LLVIP
python -m thermalvision prepare-flir --annotations data/raw/FLIR_ADAS_v2/images_thermal_train/coco.json --images data/raw/FLIR_ADAS_v2/images_thermal_train --output data/prepared/FLIR_thermal_person_car --split train --class-ids 1 3
python -m thermalvision prepare-flir --annotations data/raw/FLIR_ADAS_v2/images_thermal_val/coco.json --images data/raw/FLIR_ADAS_v2/images_thermal_val --output data/prepared/FLIR_thermal_person_car --split val --class-ids 1 3
```

FLIR category1 is person and category3 is car; outputs map them to classes0/1.
LLVIP preserves the official test set and holds out filename-prefix groups from training
for validation. This reproducible heuristic does not establish independent capture scenes.
The resulting LLVIP split has9,123 train /2,902 val /3,463 test pairs.

Six-channel input order is `[RGB | IR,IR,IR]`. Both modalities use the same geometric
transform. High-bit-depth thermal data require explicit dynamic-range normalization.
FLIR RGB and thermal frames are not assumed spatially registered.

## Pretrained weights

Download official [YOLO11n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)
to `.cache/weights/yolo11n.pt`. The recorded SHA256 is
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.

## Training and deployment workflow

```powershell
python scripts/train_optimized.py
# Resume an interrupted workflow:
python scripts/train_optimized.py --resume
# Resume postprocessing after completed training:
python scripts/finalize_optimized.py --resume
# Monitor progress:
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/watch_training.ps1
```

The workflow runs FLIR then RGB-T training, followed by complete test-set evaluation,
ONNX export, TensorRT FP16 build, backend accuracy checks, timing and demo generation.

| Configuration | Training | Validation | Epochs | Input | Batch |
|---|---:|---:|---:|---:|---:|
| `configs/optimized_flir.yaml` |10,742 images|1,144 images|20|416|8|
| `configs/optimized_rgbt.yaml` |9,123 pairs|2,902 pairs|15|416|4|

Both use seed42, AdamW and learning rate0.0003. Validation mAP50-95 selects the best
checkpoint. `last.pt` includes optimizer/scaler/RNG states; `best.pt` is inference-only.
Validation snapshots are separate from the last complete checkpoint. Completed
checkpoint writes are atomic, and recovery reconstructs the historical best model.

Evaluation resume requires matching checkpoint SHA256, input size and dataset paths.
Completed metrics are cached; incomplete outputs are preserved before restarting a stage.

## Outputs

Results are written to `outputs/optimized/evaluation`:

- `report.json`, `flir_report.json`: complete test-set accuracy and benchmark results.
- `rgbt.onnx`, `rgbt.engine`: deployment models and accompanying metadata.
- `detections.jpg`: fixed official-test examples.
- `flir_tracked.mp4`, `flir_tracked.csv`, `tracking.gif`: ordered sampled-sequence demo.
- `benchmark-*`: individual timing samples and summaries.

TensorRT engines are specific to the target hardware/runtime. Rebuild them on another
machine. Dataset files, trained weights, environments and generated videos are excluded
from Git; the commands above regenerate the trained artifacts.

## Evaluation and numerical checks

See [results](results.md) for all3,463 LLVIP test pairs and all3,749 thermal FLIR video-test
frames. AP uses project decoding and does not implement COCO crowd/ignore handling.
End-to-end timing includes preprocessing, transfers and NMS.

FP32 compares raw outputs with strict allclose after aligning TF32 settings. FP16 reports
raw differences, confidence errors and retained-candidate geometry errors, then checks
complete test-set AP retention. Numerical spot checks use one fixed image; task accuracy
is measured separately over the complete test set. Exact policies are stored in the reports.

## Initial subset experiment

The smaller development experiment is preserved in [historical results](results_v1.md):

```powershell
python -m thermalvision.portfolio
python -c "from thermalvision.portfolio import prepare_single_subset; prepare_single_subset('data/prepared/FLIR_thermal_person_car','data/prepared/FLIR_portfolio')"
python scripts/train_portfolio.py
python scripts/evaluate_portfolio.py
python scripts/demo_flir.py
```

Its sample counts and training budgets differ from the optimized run. They are separate
experiments and should not be treated as a controlled comparison.
