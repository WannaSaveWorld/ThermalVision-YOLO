# Optimized personal-project results

Recorded: 2026-11-30. Full prepared training/validation data; official test partitions evaluated in full.

## Training and evaluation

- LLVIP: 9,123 training / 2,902 validation pairs, 15 epochs, batch4, size416, lr0.0003; official YOLO11n initialization, seed42. Best checkpoint selected at epoch11. All3,463 official test pairs (8,302 annotated people). The filename-prefix validation split remains a documented heuristic, not a claim of independently verified capture scenes.
- FLIR: thermal person/car, 10,742 training / 1,144 validation images, 20 epochs, batch8, size416, lr0.0003, seed42. All3,749 official thermal video-test frames. Adjacent frames may be correlated.
- Training uses the project loop and official YOLO loss, not the complete upstream Trainer recipe. No matched-budget IR baseline was retrained; do not derive a fusion gain by comparing these results with the old 96-image subset.

| LLVIP backend | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| rgbt | 91.88% | 80.82% | 89.65% | 50.38% |
| onnx | 91.88% | 80.82% | 89.65% | 50.38% |
| tensorrt | 91.95% | 80.70% | 89.61% | 50.38% |

FLIR full thermal video-test: mAP50 **56.19%**, mAP50-95 **30.46%**; precision 77.30%, recall 49.43%.

Precision/Recall use the mean-F1 operating point. AP confidence0.001, NMS IoU0.7, best-class-per-anchor decode. YOLO-format evaluation does not implement COCO crowd/ignore rules; these are project evaluation results, not asserted official leaderboard scores.

## Deployment

| Backend | End-to-end mean ms | p95 ms | End-to-end FPS | Backend roundtrip ms |
|---|---:|---:|---:|---:|
| rgbt | 29.17 | 31.50 | 34.28 | 10.18 |
| onnx | 26.91 | 32.52 | 37.16 | 7.78 |
| tensorrt | 23.54 | 26.91 | 42.48 | 4.17 |

RTX5060 8GB-class, size416, batch1; 20 warmups and 100 repeated-image iterations. End-to-end includes preprocessing, transfers, decoding and NMS. This is not GPU-kernel-only or production stream throughput. Process GPU-memory measurement is not available; no memory-efficiency gain is claimed.

FP32: PyTorch cuDNN/matmul TF32 disabled, ORT CUDA use_tf32=0; original strict raw-output tolerance passes.

FP16: the legacy raw relative comparison fails for two discarded anchors (scores about2.6e-11 and3.4e-6). This is preserved in the report as `legacy_raw_allclose=false`. The fixed numerical spot check instead requires matching finite outputs, confidence absolute drift<=0.01 and retained-candidate geometry drift<=0.5 input pixels at AP cutoff0.001. Observed geometry drift0.24265px and confidence drift0.00710. All-output max absolute error0.98230 is also disclosed. This spot check is one fixed image, not proof of all-input equivalence.

The complete test set separately confirms TensorRT mAP50-95 decreases by **0.0030 percentage points**, below the one-percentage-point acceptance gate.

## Demo and reproduction

- [Fixed LLVIP test previews](assets/optimized_detections.jpg), first four official-test filenames, not selected by accuracy.
- [FLIR ByteTrack preview](assets/optimized_tracking.gif): 60 ordered frames, 926 track rows; illustrative5FPS playback, no IDF1/HOTA or tracking-accuracy claim.
- [Exact trained-model report](optimized_results.json), [FLIR report](optimized_flir_results.json), [checkpoint/data/size provenance](optimized_provenance.json).
- [Reproduction and automatic workflow](reproduction.md). Interrupted stages retain generated evidence before rerunning; complete cached results require matching provenance.
- [Initial small-subset experiment](results_v1.md) and its old measurements are preserved, not mixed with the new full-test figures.

Preview images derive from LLVIP (CVSM Group, BUPT) and FLIR ADAS v2 under their separate dataset terms, for personal/non-commercial demonstration. Full datasets and model weights are not redistributed in Git. No all-weather robustness, production/embedded deployment or research novelty is claimed.
