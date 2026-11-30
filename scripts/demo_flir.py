"""Evaluate FLIR person/car test samples and track an ordered, sampled thermal sequence."""

import json
import os
import random
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.setdefault('YOLO_CONFIG_DIR', str(root / '.cache/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(root / '.cache/matplotlib'))

import cv2
import torch
from PIL import Image

from thermalvision.artifacts import archive_incomplete
from thermalvision.data import coco_to_yolo
from thermalvision.evaluation import evaluate
from thermalvision.inference import Detector
from thermalvision.tracking import track_video


def main(folder=None, run=None, data=None, size=320, test_count=96, scope=None, resume=False):
    torch.set_num_threads(4)
    folder = Path(folder) if folder is not None else root / 'outputs/portfolio'
    run = run if run is not None else json.loads((folder / 'training_flir.json').read_text())
    source = root / 'data/raw/FLIR_ADAS_v2/video_thermal_test'
    original = json.loads((source / 'coco.json').read_text())
    selected = sorted(original['images'] if test_count is None else random.Random(42).sample(
        original['images'], test_count), key=lambda i: i['id'])
    ids = {i['id'] for i in selected}
    subset = dict(original, images=selected,
                  annotations=[a for a in original['annotations'] if a['image_id'] in ids])
    data = Path(data) if data is not None else root / 'data/prepared/FLIR_portfolio_test'
    if resume:
        for artifact in [data, folder / 'test-flir', folder / 'flir_sampled_sequence.mp4',
                         folder / 'flir_tracked.mp4', folder / 'flir_tracked.csv', folder / 'tracking.gif']:
            archive_incomplete(artifact, root)
    data.mkdir(parents=True, exist_ok=False)
    annotation = data / 'selected_coco.json'
    annotation.write_text(json.dumps(subset), encoding='utf-8')
    coco_to_yolo(annotation, data / 'labels/test', [1, 3])
    for item in selected:
        dest = data / 'images/test' / item['file_name']
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(source / item['file_name'], dest)
    detector = Detector(Path(run['output']) / 'best.pt', device='cuda:0', size=size)
    report = {'scope': scope or 'FLIR person/car: 512 train, 96 val, 3 epochs, 96 sampled official video-test frames. '
                       'Adjacent test frames may be correlated; this is not a full FLIR benchmark.',
              'test': evaluate(detector, data / 'images/test', folder / 'test-flir')}
    groups = defaultdict(list)
    for item in original['images']:
        groups[item['extra_info']['video_id']].append(item)
    # Deterministically select the longest available sequence, preserve capture order.
    _, sequence = min(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    frames = sorted(sequence, key=lambda im: im['file_name'])[:60]
    movie = folder / 'flir_sampled_sequence.mp4'
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*'mp4v'), 5, (640, 512))
    if not writer.isOpened():
        raise RuntimeError('Cannot create video')
    try:
        for item in frames:
            frame = cv2.imread(str(source / item['file_name']))
            if frame is None or frame.shape[:2] != (512, 640):
                raise ValueError('Invalid thermal frame')
            writer.write(frame)
    finally:
        writer.release()
    report['tracking'] = track_video(detector, movie, folder / 'flir_tracked.mp4')
    report['tracking']['note'] = 'Ordered sampled dataset frames played at illustrative 5 FPS; '
    report['tracking']['note'] += 'not native-rate continuous video, tracking accuracy, or model throughput.'
    cap = cv2.VideoCapture(str(folder / 'flir_tracked.mp4'))
    previews = []
    while len(previews) < 30:
        ok, frame = cap.read()
        if not ok:
            break
        previews.append(Image.fromarray(cv2.cvtColor(cv2.resize(frame, (320, 256)), cv2.COLOR_BGR2RGB)))
    cap.release()
    if previews:
        previews[0].save(folder / 'tracking.gif', save_all=True, append_images=previews[1:], duration=200, loop=0)
    (folder / 'flir_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
