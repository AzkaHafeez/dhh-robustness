"""Room-impulse-response reverberation and RT60 estimation."""
import numpy as np
from scipy.signal import fftconvolve

from .noise import limit_peak, rms


def trim_to_direct(rir):
    """Drop the propagation delay before the direct-path peak."""
    return rir[int(np.argmax(np.abs(rir))):]


def add_reverb(sig, rir):
    h = trim_to_direct(np.asarray(rir, np.float64))
    h = h / np.sqrt(np.sum(h ** 2))
    y = fftconvolve(sig, h)[:len(sig)]
    out = rms(y)
    if out > 0:
        y = y * (rms(sig) / out)      # keep loudness unchanged
    return limit_peak(y)


def estimate_rt60(rir, sr=16000, min_range_db=30.0):
    """Schroeder backward integration, line fit on -5..-25 dB (T20), extrapolated to 60 dB.

    Measured responses end in a noise floor that would otherwise look like a very long tail, so
    the response is truncated where it reaches the floor and the floor power is subtracted.
    Returns NaN when there is less than `min_range_db` between the start and the floor.
    """
    h = trim_to_direct(np.asarray(rir, np.float64))
    h = np.trim_zeros(h, "b")
    block = int(0.02 * sr)
    n = len(h) // block
    if n < 5:
        return float("nan")
    power = (h[:n * block] ** 2).reshape(n, block).mean(axis=1)
    floor = float(np.median(power[-max(n // 10, 1):]))
    if floor > 0 and 10 * np.log10(power[0] / floor) < min_range_db:
        return float("nan")
    below = np.where(power < 3 * floor)[0]          # within ~5 dB of the floor
    stop = (below[0] if len(below) else n) * block
    p = np.maximum(h[:stop] ** 2 - floor, 0)
    edc = np.cumsum(p[::-1])[::-1]
    if len(edc) == 0 or edc[0] <= 0:
        return float("nan")
    db = 10 * np.log10(edc / edc[0] + 1e-30)
    idx = np.where((db <= -5) & (db >= -25))[0]
    if len(idx) < 2:
        return 0.0                                  # decays almost instantly (anechoic)
    slope = np.polyfit(idx / sr, db[idx], 1)[0]
    return float(-60 / slope) if slope < 0 else float("nan")
