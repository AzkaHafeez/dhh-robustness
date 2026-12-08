from .noise import active_rms, limit_peak


def interferer_gain(target, interferer, tir_db):
    i = active_rms(interferer)
    if i == 0:
        raise ValueError("interferer is silent")
    return active_rms(target) / (i * 10 ** (tir_db / 20))


def overlap(target, interferer, tir_db):
    """Mix two clips at a target-to-interferer ratio. The label stays the target's."""
    if len(interferer) != len(target):
        raise ValueError("clips must be the same length")
    return limit_peak(target + interferer_gain(target, interferer, tir_db) * interferer)
