import numpy as np


def hard_clip(sig, frac_of_peak):
    """Clip at `frac_of_peak` x max|sig|. Deliberately not re-normalised."""
    c = frac_of_peak * np.max(np.abs(sig))
    return np.clip(sig, -c, c).astype(np.float32)
