"""Temperature scaling and expected calibration error (T10, RQ3).

The temperature is fitted on validation log-probs only (D1), never on the test fold.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

T_BOUNDS = (0.05, 20.0)


def nll(logprobs, y, T=1.0):
    lp = log_softmax(np.asarray(logprobs, np.float64) / T, axis=1)
    return float(-lp[np.arange(len(y)), np.asarray(y)].mean())


def fit_temperature(logprobs, y, bounds=T_BOUNDS):
    """T that minimises the NLL of softmax(logprobs / T)."""
    res = minimize_scalar(lambda T: nll(logprobs, y, T), bounds=bounds, method="bounded")
    return float(res.x)


def apply_temperature(logprobs, T):
    return softmax(np.asarray(logprobs, np.float64) / T, axis=1)


def reliability_curve(probs, y, n_bins=15):
    """Equal-width confidence bins -> (accuracy, mean confidence, count) per bin (NaN if empty)."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    which = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    count = np.bincount(which, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        acc = np.bincount(which, weights=correct, minlength=n_bins) / count
        mean_conf = np.bincount(which, weights=conf, minlength=n_bins) / count
    return acc, mean_conf, count


def ece(probs, y, n_bins=15):
    acc, conf, count = reliability_curve(probs, y, n_bins)
    used = count > 0
    return float(np.sum(count[used] * np.abs(acc[used] - conf[used])) / count.sum())
