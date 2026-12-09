import numpy as np
import pytest
from scipy.special import log_softmax, softmax

from src.eval.calibration import apply_temperature, ece, fit_temperature, reliability_curve


def synthetic(n=4000, classes=10, seed=0):
    """Labels drawn from softmax(z), so z itself is perfectly calibrated."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, classes)) * 2.0
    p = softmax(z, axis=1)
    y = (p.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
    return z, y


def test_overconfident_logits_get_temperature_above_one():
    z, y = synthetic()
    over = log_softmax(z * 3.0, axis=1)
    T = fit_temperature(over, y)
    assert T == pytest.approx(3.0, rel=0.1)
    assert ece(apply_temperature(over, T), y) < ece(apply_temperature(over, 1.0), y) / 2


def test_calibrated_logits_keep_temperature_near_one():
    z, y = synthetic(seed=1)
    assert fit_temperature(log_softmax(z, axis=1), y) == pytest.approx(1.0, rel=0.08)


def test_temperature_does_not_change_predictions():
    z, y = synthetic(200)
    assert np.array_equal(apply_temperature(z, 4.0).argmax(1), z.argmax(1))


def test_ece_by_hand():
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    y = np.array([0, 1, 0, 0])
    # bin of 0.9: accuracy 0.5, gap 0.4; bin of 0.6: accuracy 1.0, gap 0.4
    assert ece(probs, y) == pytest.approx(0.4)
    acc, conf, count = reliability_curve(probs, y)
    assert count.sum() == 4 and np.isnan(acc[0])
