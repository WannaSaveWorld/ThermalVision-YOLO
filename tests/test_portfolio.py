import json

import pytest

from thermalvision.portfolio import prepare_single_subset, prepare_subset


def test_subset_preserves_pairs_and_official_test_boundary(tmp_path):
    source = tmp_path / 'source'
    for split in ['train', 'val', 'test']:
        for i in range(4):
            name = f'{split}_{i}'
            for modality in ['visible', 'infrared']:
                for kind, suffix in [('images', '.jpg'), ('labels', '.txt')]:
                    p = source / modality / kind / split / (name + suffix)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b'data')
    out = tmp_path / 'subset'
    report = prepare_subset(source, out, train_count=3, val_count=2, test_count=2, seed=42)
    assert report['counts'] == {'train': 3, 'val': 2, 'test': 2}
    manifest = json.loads((out / 'manifest.json').read_text())
    for split, names in manifest.items():
        assert all(name.startswith(split + '_') for name in names)
        assert sorted(p.stem for p in (out / 'infrared/images' / split).glob('*.jpg')) == names
    with pytest.raises(FileExistsError):
        prepare_subset(source, out, 3, 2, 2)


def test_missing_pair_fails_before_writing_subset(tmp_path):
    source = tmp_path / 'source'
    for split in ['train', 'val', 'test']:
        p = source / 'visible/images' / split / f'{split}.jpg'
        p.parent.mkdir(parents=True)
        p.write_bytes(b'image')
    out = tmp_path / 'out'
    with pytest.raises(FileNotFoundError):
        prepare_subset(source, out, 1, 1, 1)
    assert not out.exists()


def test_single_subset_preserves_nested_label_mapping(tmp_path):
    source = tmp_path / 'source'
    for split in ['train', 'val']:
        for i in range(3):
            for kind, suffix in [('images', '.jpg'), ('labels', '.txt')]:
                p = source / kind / split / 'data' / (str(i) + suffix)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b'data')
    out = tmp_path / 'out'
    result = prepare_single_subset(source, out, {'train': 2, 'val': 1})
    assert result['counts'] == {'train': 2, 'val': 1}
    assert len(list((out / 'labels/train').rglob('*.txt'))) == 2
