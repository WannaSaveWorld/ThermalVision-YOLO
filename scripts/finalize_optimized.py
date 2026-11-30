"""Continue completed training through full-test evaluation, export, timing and demos."""

import argparse
import hashlib
import json
import os
import traceback
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)

from demo_flir import main as evaluate_flir
from evaluate_portfolio import main as evaluate_rgbt


def build_provenance(status):
    weights = {}
    for name, run in status['runs'].items():
        path = root / run['output'] / 'best.pt'
        with path.open('rb') as stream:
            weights[name] = {'path': str(path), 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    return {'input_size': 416, 'checkpoints': weights,
            'llvip_test': str(root / 'data/prepared/LLVIP/visible/images/test'),
            'flir_test': str(root / 'data/raw/FLIR_ADAS_v2/video_thermal_test')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    status_path = root / 'outputs/optimized/status.json'
    status = json.loads(status_path.read_text())
    if not all(name in status['runs'] for name in ['flir', 'rgbt']):
        raise ValueError('Both training runs must finish before finalization')
    folder = root / 'outputs/optimized/evaluation'
    provenance = build_provenance(status)
    if folder.exists() and not args.resume:
        raise FileExistsError('Evaluation output already exists; inspect it before rerunning.')
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'provenance.json'
    if args.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != provenance:
            raise ValueError('Evaluation provenance does not match; cannot reuse cached results')
    else:
        manifest.write_text(json.dumps(provenance, indent=2), encoding='utf-8')

    def update(phase):
        status.update(state='evaluation_running', phase=phase, worker_pid=os.getpid())
        status.pop('error', None)
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        print('PHASE', phase, flush=True)

    try:
        update('LLVIP full-test, ONNX/TensorRT export, backend checks and timing')
        evaluate_rgbt(folder=folder, runs=status['runs'], data=root / 'data/prepared/LLVIP', size=416, resume=args.resume,
                      scope='Optimized RGB-T: 9,123 training / 2,902 validation pairs; 15 epochs, '
                            '416 input. All 3,463 official LLVIP test pairs. No matched-budget IR '
                            'baseline was retrained; do not compare gains with the old 96-image subset.')
        update('FLIR full video-test evaluation and sampled-sequence tracking demo')
        if not (args.resume and (folder / 'flir_report.json').exists()):
            evaluate_flir(folder=folder, run=status['runs']['flir'], size=416, test_count=None, resume=args.resume,
                          data=root / 'data/prepared/FLIR_optimized_test',
                          scope='Optimized thermal person/car model: 10,742 train / 1,144 validation '
                                'images, 20 epochs, 416 input. All 3,749 official thermal video-test '
                                'frames; adjacent video frames are correlated. No COCO crowd/ignore handling.')
        status.update(state='evaluation_complete', phase='Reports, exports and demos complete',
                      evaluation_output=str(folder))
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        print('OPTIMIZED_EVALUATION_COMPLETE', flush=True)
    except Exception:
        status.update(state='evaluation_failed', error=traceback.format_exc())
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
