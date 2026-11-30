import json
from unittest.mock import patch

import pytest
import torch
import yaml
from PIL import Image

from thermalvision.training import train


def test_interrupted_validation_keeps_last_completed_checkpoint(tmp_path):
    images = tmp_path / 'images/train'
    labels = tmp_path / 'labels/train'
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for i in range(2):
        Image.new('RGB', (64, 64)).save(images / f'{i}.png')
        (labels / f'{i}.txt').write_text('0 0.5 0.5 0.2 0.2')
    cfg = {'images': str(images), 'val_images': str(images), 'device': 'cpu', 'imgsz': 64,
               'batch': 2, 'epochs': 2, 'limit': 2, 'output': str(tmp_path / 'runs')}
    with (
        patch('thermalvision.evaluation.evaluate', side_effect=[{'mAP50_95': .7}, RuntimeError('interrupted')]),
        pytest.raises(RuntimeError, match='interrupted'),
    ):
        train(cfg)
    checkpoint = next((tmp_path / 'runs').glob('*/last.pt'))
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert saved['epoch'] == 1
    assert saved['best_metric'] == .7
    assert saved['best_epoch'] == 1


def test_finished_checkpoint_recovers_status_and_continues_finalization(tmp_path, monkeypatch):
    import scripts.train_optimized as worker

    monkeypatch.setattr(worker, 'root', tmp_path)
    monkeypatch.setattr('sys.argv', ['train_optimized.py', '--resume'])
    folder = tmp_path / 'outputs/optimized'
    folder.mkdir(parents=True)
    (folder / 'status.json').write_text(json.dumps({'state': 'running', 'runs': {'flir': {'complete': True}}}))
    config = {'output': 'outputs/rgbt', 'epochs': 15, 'names': ['person'], 'fusion': 'adaptive'}
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/optimized_rgbt.yaml').write_text(yaml.safe_dump(config))
    run = tmp_path / 'outputs/rgbt/run'
    run.mkdir(parents=True)
    best_model = torch.nn.Linear(1, 1)
    torch.save({'epoch': 15, 'thermalvision': True, 'optimizer_state': {}, 'model': torch.nn.Linear(1, 1),
                'config': config, 'history': [{'epoch': 15}], 'best_model': best_model,
                'best_epoch': 11, 'best_metric': .5, 'best_history': [{'epoch': 11}]}, run / 'last.pt')
    (run / 'progress.json').write_text(json.dumps({'images': 9123}))
    with (
        patch.object(worker, 'train', side_effect=AssertionError('Must not retrain finished run')),
        patch.object(worker.subprocess, 'run') as finalize,
    ):
        worker.main()
    recovered = json.loads((folder / 'status.json').read_text())
    assert recovered['runs']['rgbt']['history'][-1]['epoch'] == 15
    best = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
    assert best['epoch'] == 11
    assert torch.equal(best['model'].weight, best_model.weight)
    finalize.assert_called_once()
