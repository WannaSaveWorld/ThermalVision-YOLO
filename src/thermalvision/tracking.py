"""Sequential single-modal video detection and official Ultralytics ByteTrack."""

import csv
from pathlib import Path

import numpy as np


def create_tracker(frame_rate=25):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    args = IterableSimpleNamespace(
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        track_buffer=max(1, round(frame_rate * 1.2)),
        match_thresh=0.8,
        fuse_score=True,
    )
    return BYTETracker(args=args)


def update_tracker(tracker, detections, shape):
    from ultralytics.engine.results import Boxes

    return tracker.update(Boxes(np.asarray(detections, dtype=np.float32), shape).numpy())


def track_video(detector, source, output, max_frames=None):
    import cv2

    if detector.channels != 3:
        raise ValueError("Video tracking currently requires a single-modal detector")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    capture = cv2.VideoCapture(str(source))
    writer = None
    if not capture.isOpened():
        raise ValueError("Cannot open video")
    rate = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(rate) or rate <= 0:
        rate = 25
    tracker = create_tracker(round(rate))
    rows = []
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if max_frames is not None and frames >= max_frames:
                break
            frames += 1
            h, w = frame.shape[:2]
            if writer is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
                if not writer.isOpened():
                    raise RuntimeError("Video writer did not initialize")
            pred = detector.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), confidence=0.1)
            tracks = update_tracker(tracker, pred, (h, w))
            for track in tracks:
                x1, y1, x2, y2, ident, score, cls = track[:7]
                rows.append(
                    [frames, int(ident), float(x1), float(y1), float(x2), float(y2), float(score), int(cls)]
                )
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"ID {int(ident)}",
                    (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )
            writer.write(frame)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not frames:
        raise ValueError("No video frames decoded")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "confidence", "class_id"])
        writer_csv.writerows(rows)
    return {
        "frames": frames,
        "tracks_rows": len(rows),
        "output": str(output),
        "scope": "functional tracking; no trajectory-ground-truth metrics",
    }
