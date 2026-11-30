"""Authorized full-data, bounded sequential training; old experiment outputs are retained."""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.setdefault('YOLO_CONFIG_DIR', str(root / '.cache/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(root / '.cache/matplotlib'))

import torch
import yaml

from thermalvision.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted optimization run.')
    args = parser.parse_args()
    torch.set_num_threads(4)
    folder = root / 'outputs/optimized'
    folder.mkdir(parents=True, exist_ok=True)
    status_path = folder / 'status.json'
    if status_path.exists() and not args.resume:
        raise FileExistsError('Optimization already started; inspect status and resume explicitly.')
    status = json.loads(status_path.read_text()) if args.resume and status_path.exists() else {
        'state': 'running', 'runs': {},
    }
    if status.get('state') == 'evaluation_complete':
        print('ALREADY_COMPLETE: training and evaluation', flush=True)
        return
    for name in ['flir', 'rgbt']:
        if name in status['runs']:
            print('ALREADY_COMPLETE', name, flush=True)
            continue
        config = yaml.safe_load((root / f'configs/optimized_{name}.yaml').read_text())
        if args.resume:
            checkpoints = list((root / config['output']).glob('*/last.pt'))
            if checkpoints:
                checkpoint = max(checkpoints, key=lambda path: path.stat().st_mtime)
                config['resume'] = str(checkpoint)
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                original = saved['config']
                same_model = (original.get('names', ['person']) == config.get('names', ['person'])
                              and original.get('fusion', 'single') == config.get('fusion', 'single'))
                validated = (not config.get('val_images')
                             or 'val_map50_95' in saved['history'][-1])
                if (saved.get('thermalvision') and 'optimizer_state' in saved and same_model
                        and saved['epoch'] == config['epochs'] and validated):
                    if saved.get('best_model') is not None:
                        torch.save({'thermalvision': True, 'model': saved['best_model'],
                                    'epoch': saved['best_epoch'], 'best_metric': saved['best_metric'],
                                    'history': saved['best_history'], 'config': saved['config'],
                                    'inference_only': True}, checkpoint.parent / 'best.tmp')
                        (checkpoint.parent / 'best.tmp').replace(checkpoint.parent / 'best.pt')
                    progress_path = checkpoint.parent / 'progress.json'
                    images = json.loads(progress_path.read_text())['images'] if progress_path.exists() else len([
                        p for p in Path(config['images']).rglob('*') if p.suffix.lower() in ('.jpg', '.png', '.jpeg')
                    ])
                    status['runs'][name] = {'output': str(checkpoint.parent), 'history': saved['history'],
                                                'images': images, 'parameters': sum(p.numel() for p in saved['model'].parameters()),
                                                'wall_seconds': None, 'recovered_from_complete_checkpoint': True}
                    status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
                    print('RECOVERED_COMPLETE', name, flush=True)
                    continue
        status.update(state='running', current=name, worker_pid=os.getpid())
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        print('START', name, config, flush=True)
        start = time.perf_counter()
        try:
            result = train(config)
        except Exception:
            status.update(state='failed', error=traceback.format_exc())
            status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
            raise
        result['wall_seconds'] = time.perf_counter() - start
        status['runs'][name] = result
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        print('COMPLETE', name, result, flush=True)
        torch.cuda.empty_cache()
    status['state'] = 'training_complete_evaluation_pending'
    status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
    print('FULL_DATA_TRAINING_COMPLETE', flush=True)
    command = [sys.executable, str(root / 'scripts/finalize_optimized.py')]
    if (folder / 'evaluation/provenance.json').exists():
        command.append('--resume')
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
