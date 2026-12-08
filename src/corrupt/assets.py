"""Loads the noise segments, RIRs and interferer clips that a manifest row refers to."""
from functools import lru_cache

from ..utils import data_dir, fix_length, load_audio


class Assets:
    def __init__(self, clips, root=None, sr=16000):
        """clips: mapping clip_id -> waveform (used for overlap interferers)."""
        self.clips = clips
        self.root = root or data_dir()
        self.sr = sr
        self.rir = lru_cache(maxsize=512)(self._rir)

    def noise(self, path, offset, length):
        return fix_length(load_audio(self.root / path, self.sr, start=offset, frames=length), length)

    def _rir(self, path):
        return load_audio(self.root / path, self.sr)
