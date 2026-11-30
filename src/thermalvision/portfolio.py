"""Bounded, reproducible paired-data subsets for a personal engineering project."""

import argparse
import json
import random
import shutil
from pathlib import Path


def prepare_single_subset(source, output, counts=None, seed=42):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    rng = random.Random(seed)
    manifest, copies = {}, []
    for split, count in (counts or {'train': 512, 'val': 96}).items():
        if split not in ('train', 'val', 'test'):
            raise ValueError('Unknown split')
        files = sorted((source / 'images' / split).rglob('*.jpg'))
        if type(count) is not int or not 0 < count <= len(files):
            raise ValueError(f'Invalid {split} count')
        chosen = sorted(rng.sample(files, count))
        manifest[split] = []
        for image in chosen:
            relative = image.relative_to(source / 'images' / split)
            manifest[split].append(relative.as_posix())
            for kind, name in [('images', relative), ('labels', relative.with_suffix('.txt'))]:
                original = source / kind / split / name
                if not original.is_file():
                    raise FileNotFoundError(original)
                copies.append((original, output / kind / split / name))
    for original, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    report = {'counts': {k: len(v) for k, v in manifest.items()}, 'seed': seed}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return report


def prepare_subset(source, output, train_count=512, val_count=96, test_count=96, seed=42):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    rng = random.Random(seed)
    selected = {}
    copies = []
    for split, count in [('train', train_count), ('val', val_count), ('test', test_count)]:
        files = sorted((source / 'visible/images' / split).glob('*.jpg'))
        if type(count) is not int or not 0 < count <= len(files):
            raise ValueError(f'Invalid {split} count: {count}; available: {len(files)}')
        chosen = sorted(rng.sample(files, count))
        selected[split] = [p.stem for p in chosen]
        for image in chosen:
            for modality in ['visible', 'infrared']:
                for kind, name in [('images', image.name), ('labels', image.stem + '.txt')]:
                    relative = Path(modality) / kind / split / name
                    path = source / relative
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    copies.append((path, output / relative))
    # Validate all inputs before writing; never select from a different source split.
    for original, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
    report = {
        'counts': {split: len(names) for split, names in selected.items()},
        'seed': seed,
        'scope': 'Bounded development subset, not a full-dataset benchmark. Original splits preserved.',
    }
    (output / 'manifest.json').write_text(json.dumps(selected, indent=2), encoding='utf-8')
    (output / 'subset_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='data/prepared/LLVIP')
    parser.add_argument('--output', default='data/prepared/LLVIP_portfolio')
    args = parser.parse_args()
    print(json.dumps(prepare_subset(args.source, args.output), indent=2))
