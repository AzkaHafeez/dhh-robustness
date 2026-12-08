"""Public corruption API."""
import numpy as np

from .clipping import hard_clip
from .noise import add_noise_snr
from .overlap import overlap
from .reverb import add_reverb

__all__ = ["apply", "add_noise_snr", "add_reverb", "hard_clip", "overlap"]


def apply(wav: np.ndarray, spec: dict, assets) -> np.ndarray:
    """spec = one manifest row: {kind, level, noise_path, noise_offset, rir_path, interferer_id, seed}.

    Every random choice is stored in the row, so the output is fully determined by it.
    """
    kind = spec["kind"]
    if kind == "clean":
        return np.asarray(wav, np.float32).copy()
    if kind == "noise":
        noise = assets.noise(spec["noise_path"], int(spec["noise_offset"]), len(wav))
        return add_noise_snr(wav, noise, float(spec["level"]))
    if kind == "reverb":
        return add_reverb(wav, assets.rir(spec["rir_path"]))
    if kind == "clip":
        return hard_clip(wav, float(spec["level"]))
    if kind == "overlap":
        return overlap(wav, assets.clips[spec["interferer_id"]], float(spec["level"]))
    raise ValueError(f"unknown corruption kind: {kind}")
