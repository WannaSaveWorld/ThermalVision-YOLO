# Real-data personal-project results

Recorded: 2026-11-29. These are bounded engineering experiments, not a paper or full-dataset benchmark.

## LLVIP

Official training data were split using the documented filename-prefix heuristic: 9,123 train / 2,902 val; official test remains 3,463 pairs. Seed42 samples 512 train / 96 val / 96 test. Both models use official YOLO11n initialization, five epochs, batch4, size320. Validation selects the checkpoint; test does not select epochs.

| Model/backend | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| ir | 73.44% | 57.67% | 65.15% | 31.35% |
| rgbt | 79.94% | 66.72% | 77.33% | 36.58% |
| onnx | 79.94% | 66.72% | 77.33% | 36.58% |
| tensorrt | 79.89% | 66.05% | 77.15% | 36.31% |

Precision/Recall are reported at the Ultralytics mean-F1 operating point, not confidence0.25. AP uses confidence0.001, NMS IoU0.7 and project best-class-per-anchor decoding. No COCO crowd/ignore handling.

## Timing

RTX5060 8GB-class, batch1, size320, real trained RGB-T model, one repeated image, 20 warmups / 100 iterations; full FP32 PyTorch/ORT with TF32 disabled, TensorRT FP16.

| Backend | End-to-end mean ms | p95 ms | End-to-end FPS | Backend roundtrip ms |
|---|---:|---:|---:|---:|
| rgbt | 30.04 | 41.83 | 33.29 | 10.64 |
| onnx | 26.63 | 28.59 | 37.55 | 8.19 |
| tensorrt | 22.08 | 23.60 | 45.29 | 3.66 |

End-to-end includes preprocessing, host/device transfer and CPU decoding/NMS. This is neither pure GPU throughput nor a production stream benchmark. GPU process-memory measurement was not implemented; no resource-occupancy improvement is claimed.

## FLIR and tracking

Thermal-only person/car: 512 train / 96 val, three epochs, size320. Official video-test sampled 96 frames: mAP50 21.24%, mAP50-95 8.31%. The model is weak and is retained as an honest functional baseline, not an industrial-ready detector. Adjacent sampled video-test frames may be correlated.

ByteTrack demo processes 60 ordered frames from one fixed FLIR sequence, with 468 track rows. The 5 FPS playback is illustrative; no native-frame-rate, IDF1/HOTA, or tracking-accuracy claim.

## Artifacts and provenance

- [Exact training/test/backend report](portfolio_results.json)
- [FLIR report](flir_results.json)
- [Data preparation audit](real_data_preparation.json)
- [Reproduction](reproduction.md)
- Preview images derive from LLVIP (CVSM Group, BUPT) and FLIR ADAS v2 under their separate dataset terms; personal/non-commercial demonstration only. Full datasets are not redistributed.
- Local checkpoints and engines are in the run directories listed by the report. They are not committed; reproduce with the documented training commands.

## Limits

Small subsets, few epochs, one seed and filename-group holdout do not establish generalization, robustness or statistical significance. The fusion gain is specific to this observed subset. No all-weather, production deployment, embedded-device, or novel research claim.
