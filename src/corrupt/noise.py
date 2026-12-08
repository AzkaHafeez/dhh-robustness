"""Additive noise at a controlled SNR."""
import numpy as np

FRAME, HOP = 400, 160   # 25 ms / 10 ms at 16 kHz


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def active_rms(x, threshold_db=-40.0):
    """RMS over non-silent frames (frames within `threshold_db` of the loudest frame).

    Many ESC-50 clips are padded with silence; whole-clip RMS would understate the signal.
    """
    if len(x) < FRAME:
        return rms(x)
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float64), FRAME)[::HOP]
    power = np.mean(frames ** 2, axis=1)
    if power.max() <= 0:
        return 0.0
    keep = power >= power.max() * 10 ** (threshold_db / 10)
    return float(np.sqrt(power[keep].mean()))


def limit_peak(x):
    """Scale the whole signal down if |x| > 1, so mixing never adds accidental clipping."""
    peak = np.max(np.abs(x))
    return (x / peak if peak > 1.0 else x).astype(np.float32)


def noise_gain(sig, noise, snr_db, threshold_db=-40.0):
    n = rms(noise)
    if n == 0:
        raise ValueError("noise segment is silent")
    return active_rms(sig, threshold_db) / (n * 10 ** (snr_db / 20))


def add_noise_snr(sig, noise, snr_db):
    if len(noise) != len(sig):
        raise ValueError("noise must be the same length as the signal")
    return limit_peak(sig + noise_gain(sig, noise, snr_db) * noise)
