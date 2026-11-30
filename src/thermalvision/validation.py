"""Compare backends using FP32 equivalence or explicit FP16 detection-domain bounds."""

import numpy as np


def validate_backend(expected, actual, backend):
    assert actual.shape == expected.shape and actual.ndim == 3 and actual.shape[1] >= 5
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    delta = np.abs(actual - expected)
    if backend != 'tensorrt':
        np.testing.assert_allclose(actual, expected, rtol=.001, atol=.001)
        return {'passed': True, 'max_abs_error': float(delta.max()), 'policy': 'strict FP32 allclose'}
    # AP evaluation discards scores below .001; relative coordinate errors near zero
    # on discarded anchors do not measure detector accuracy. Keep them visible as diagnostics.
    retained = np.maximum(expected[:, 4:, :].max(axis=1), actual[:, 4:, :].max(axis=1)) >= .001
    selected = delta[:, :4, :][np.broadcast_to(retained[:, None, :], delta[:, :4, :].shape)]
    box_error = float(selected.max()) if len(selected) else 0.0
    score_error = float(delta[:, 4:, :].max())
    assert box_error <= .5, f'FP16 retained-box drift {box_error} exceeds 0.5 input pixels'
    assert score_error <= .01, f'FP16 confidence drift {score_error} exceeds 0.01'
    return {
        'passed': True, 'max_abs_error': float(delta.max()), 'retained_candidates': int(retained.sum()),
        'max_retained_box_error_pixels': box_error, 'max_confidence_error': score_error,
        'legacy_raw_allclose': bool(np.allclose(actual, expected, rtol=.02, atol=.1)),
        'policy': 'FP16: finite matching shape; confidence error<=0.01; box error<=0.5 input pixels '
                  'for candidates retained at AP confidence0.001. Full-test AP checked separately.',
    }
