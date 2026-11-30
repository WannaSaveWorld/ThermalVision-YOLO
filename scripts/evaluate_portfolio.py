"""Evaluate reserved real images and export the trained RGB-T personal-project model."""

import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.setdefault('YOLO_CONFIG_DIR', str(root / '.cache/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(root / '.cache/matplotlib'))

import torch
from PIL import Image, ImageDraw

from thermalvision.artifacts import archive_incomplete
from thermalvision.benchmark import benchmark
from thermalvision.data import paired_image
from thermalvision.evaluation import evaluate
from thermalvision.export import build_engine, export_onnx
from thermalvision.inference import Detector, preprocess
from thermalvision.validation import validate_backend


def main(folder=None, runs=None, data=None, size=320, scope=None, resume=False):
    torch.set_num_threads(4)
    # Compare full FP32 backends first. TF32 defaults differ between PyTorch and ORT.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(folder) if folder is not None else root / 'outputs/portfolio'
    folder.mkdir(parents=True, exist_ok=True)
    runs = runs if runs is not None else json.loads((folder / 'training.json').read_text())
    data = Path(data) if data is not None else root / 'data/prepared/LLVIP_portfolio'
    report = {
        'scope': scope or 'Personal-project development experiment: 512 training pairs, 96 validation '
                 'pairs, 96 held-out official-test pairs; 5 epochs, size320, seed42. '
                 'Not a full LLVIP benchmark; no claim of novel research or all-weather robustness.',
        'gpu': torch.cuda.get_device_name(0),
        'numeric_policy': 'PyTorch TF32 disabled; ORT CUDA use_tf32=0; TensorRT FP16',
        'training': runs,
        'test': {},
    }
    detectors = {}
    def evaluate_model(detector, images, output):
        metrics_path = output / 'metrics.json'
        if resume and metrics_path.exists():
            return json.loads(metrics_path.read_text())
        if resume and output.exists():
            archive_incomplete(output, root)
        return evaluate(detector, images, output)

    for name, modality in [('ir', 'infrared'), ('rgbt', 'visible')]:
        if name not in runs:
            continue
        checkpoint = Path(runs[name]['output']) / 'best.pt'
        detector = Detector(checkpoint, device='cuda:0', size=size)
        detectors[name] = detector
        report['test'][name] = evaluate_model(detector, data / modality / 'images/test', folder / f'test-{name}')
        print('TEST', name, report['test'][name], flush=True)

    checkpoint = Path(runs['rgbt']['output']) / 'best.pt'
    onnx = folder / 'rgbt.onnx'
    engine = folder / 'rgbt.engine'
    if not (resume and onnx.exists()):
        export_onnx(checkpoint, onnx, size=size)
    if not (resume and engine.exists()):
        build_engine(onnx, engine, fp16=True)
    detectors['onnx'] = Detector(onnx, backend='onnx', device='cuda:0', size=size)
    detectors['onnx'].session.set_providers([
        ('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': 0}), 'CPUExecutionProvider',
    ])
    if detectors['onnx'].session.get_providers()[0] != 'CUDAExecutionProvider':
        raise RuntimeError('Strict FP32 ORT CUDA provider failed')
    detectors['tensorrt'] = Detector(engine, backend='tensorrt', device='cuda:0', size=size)
    samples = sorted((data / 'visible/images/test').glob('*.jpg'))
    image = paired_image(samples[0], data / 'infrared/images/test' / samples[0].name)
    batch, _ = preprocess(image, size)
    expected = detectors['rgbt'].forward(batch)
    parity = {}
    for name in ['onnx', 'tensorrt']:
        actual = detectors[name].forward(batch)
        parity[name] = validate_backend(expected, actual, name)
        report['test'][name] = evaluate_model(detectors[name], data / 'visible/images/test', folder / f'test-{name}')
    ap_drop = report['test']['rgbt']['mAP50_95'] - report['test']['tensorrt']['mAP50_95']
    assert ap_drop <= .01, f'FP16 mAP50-95 drop {ap_drop} exceeds one percentage point'
    parity['tensorrt']['mAP50_95_drop'] = ap_drop
    parity['tensorrt']['max_allowed_mAP50_95_drop'] = .01
    report['backend_parity'] = parity
    report['benchmarks'] = {}
    for name in ['rgbt', 'onnx', 'tensorrt']:
        output = folder / f'benchmark-{name}'
        cached = output / 'benchmark.json'
        if resume and output.exists() and not cached.exists():
            archive_incomplete(output, root)
        report['benchmarks'][name] = json.loads(cached.read_text()) if resume and cached.exists() else benchmark(
            detectors[name], image, output, warmup=20, iterations=100)

    # Show predetermined test samples, not hand-picked best detections.
    canvas = Image.new('RGB', (960, 4 * 280), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, path in enumerate(samples[:4]):
        pair = paired_image(path, data / 'infrared/images/test' / path.name)
        prediction = detectors['rgbt'].predict(pair, confidence=.25)
        rgb = Image.fromarray(pair[:, :, :3])
        ir = Image.fromarray(pair[:, :, 3:])
        fused = rgb.copy()
        boxes = ImageDraw.Draw(fused)
        for x1, y1, x2, y2, score, _ in prediction:
            boxes.rectangle([x1, y1, x2, y2], outline='lime', width=4)
            boxes.text((x1, max(0, y1 - 14)), f'person {score:.2f}', fill='lime')
        for col, (im, label) in enumerate([(rgb, 'RGB input'), (ir, 'Thermal input'), (fused, 'RGB-T detections @0.25')]):
            im.thumbnail((320, 256))
            canvas.paste(im, (col * 320, row * 280 + 24))
            draw.text((col * 320 + 4, row * 280 + 5), f'{label}: {path.stem}', fill='black')
    canvas.save(folder / 'detections.jpg')
    report['visualization'] = str(folder / 'detections.jpg') + '; first four test filenames; not selected by accuracy'
    (folder / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('PORTFOLIO_EVALUATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
