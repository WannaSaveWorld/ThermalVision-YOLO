import pytest

from thermalvision.artifacts import archive_incomplete


def test_incomplete_artifacts_are_preserved_and_external_paths_rejected(tmp_path):
    workspace = tmp_path / 'project'
    stage = workspace / 'outputs/unfinished'
    stage.mkdir(parents=True)
    (stage / 'evidence.txt').write_text('keep this')
    archived = archive_incomplete(stage, workspace)
    assert not stage.exists()
    assert (archived / 'evidence.txt').read_text() == 'keep this'
    outside = tmp_path / 'outside'
    outside.mkdir()
    with pytest.raises(ValueError):
        archive_incomplete(outside, workspace)
    assert outside.exists()
