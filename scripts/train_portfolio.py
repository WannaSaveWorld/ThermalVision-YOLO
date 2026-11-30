"""Run bounded LLVIP (5 epochs/model) and FLIR (3 epochs) personal-project fine-tuning."""

import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ.setdefault('YOLO_CONFIG_DIR', str(root / '.cache/ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(root / '.cache/matplotlib'))

import torch
import yaml

from thermalvision.training import train


def main():
    torch.set_num_threads(4)
    output = root / 'outputs/portfolio'
    output.mkdir(parents=True, exist_ok=True)
    record = output / 'training.json'
    if record.exists():
        raise FileExistsError('Training record already exists; use explicit checkpoint resume instead.')
    runs = {}
    for name in ['ir', 'rgbt', 'flir']:
        config = yaml.safe_load((root / f'configs/portfolio_{name}.yaml').read_text())
        print(f'START {name}: {config}', flush=True)
        runs[name] = train(config)
        (output / f'training_{name}.json').write_text(json.dumps(runs[name], indent=2), encoding='utf-8')
        print(f'COMPLETE {name}: {runs[name]}', flush=True)
        torch.cuda.empty_cache()
    record.write_text(json.dumps(runs, indent=2), encoding='utf-8')
    print('PORTFOLIO_TRAINING_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
