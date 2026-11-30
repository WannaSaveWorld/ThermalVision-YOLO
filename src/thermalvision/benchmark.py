"""Explicit timing scopes: host-to-host backend roundtrip and full image pipeline."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from thermalvision.inference import decode, preprocess


def benchmark(detector, image, output, warmup=50, iterations=200):
    if iterations < 1 or warmup < 0:
        raise ValueError("Invalid benchmark iteration count")
    batch, meta = preprocess(image, detector.size)

    def synchronize():
        if detector.device.startswith("cuda"):
            import torch

            torch.cuda.synchronize(detector.device)

    for _ in range(warmup):
        detector.forward(batch)
    synchronize()
    rows = []
    for i in range(iterations):
        start = time.perf_counter()
        batch, meta = preprocess(image, detector.size)
        synchronize()
        before = time.perf_counter()
        raw = detector.forward(batch)
        synchronize()
        after = time.perf_counter()
        decode(raw, meta)
        end = time.perf_counter()
        rows.append(
            {
                "iteration": i,
                "preprocess_ms": (before - start) * 1000,
                "backend_roundtrip_ms": (after - before) * 1000,
                "postprocess_ms": (end - after) * 1000,
                "end_to_end_ms": (end - start) * 1000,
            }
        )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    times = np.array([r["end_to_end_ms"] for r in rows])
    report = {
        "backend": detector.backend,
        "device": detector.device,
        "batch": 1,
        "imgsz": detector.size,
        "channels": detector.channels,
        "warmup": warmup,
        "iterations": iterations,
        "mean_ms": float(times.mean()),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "sequential_end_to_end_fps": float(1000 / times.mean()),
        "backend_roundtrip_mean_ms": float(np.mean([r["backend_roundtrip_ms"] for r in rows])),
        "scope": "backend roundtrip includes host/device transfers; not GPU-kernel-only FPS",
        "gpu_process_memory_bytes": None,
        "memory_note": "Not inferred from PyTorch allocator counters",
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
