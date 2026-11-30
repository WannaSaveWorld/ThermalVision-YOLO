import numpy as np
import pytest

from thermalvision.validation import validate_backend


def test_fp16_ignores_geometry_of_candidates_below_evaluation_threshold():
    expected = np.ones((1, 5, 2), dtype=np.float32)
    expected[0, 4] = [.8, 1e-11]
    actual = expected.copy()
    actual[0, 0, 1] += .8
    actual[0, 0, 0] += .2
    report = validate_backend(expected, actual, 'tensorrt')
    assert report['passed']
    assert not report['legacy_raw_allclose']
    assert report['retained_candidates'] == 1


def test_fp16_rejects_meaningful_box_or_probability_drift():
    expected = np.ones((1, 5, 2), dtype=np.float32)
    expected[:, 4] = .8
    for channel, delta in [(0, .6), (4, .02)]:
        actual = expected.copy()
        actual[0, channel, 0] += delta
        with pytest.raises(AssertionError):
            validate_backend(expected, actual, 'tensorrt')
    actual = expected.copy()
    actual[0, 0, 0] = np.nan
    with pytest.raises(AssertionError):
        validate_backend(expected, actual, 'tensorrt')
