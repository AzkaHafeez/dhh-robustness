"""Common contract for all four models."""
import numpy as np

SAMPLE_RATE, CLIP_LEN, N_CLASSES = 16000, 80000, 50


class Predictor:
    name: str = "base"
    sample_rate: int = SAMPLE_RATE

    def predict_proba(self, wavs: np.ndarray) -> np.ndarray:
        """wavs: (N, 80000) float32 in [-1, 1] at 16 kHz -> (N, 50) probabilities, rows sum to 1."""
        wavs = np.asarray(wavs, np.float32)
        assert wavs.ndim == 2 and wavs.shape[1] == CLIP_LEN, f"expected (N, {CLIP_LEN}), got {wavs.shape}"
        p = np.asarray(self._proba(wavs), np.float64)
        assert p.shape == (len(wavs), N_CLASSES), p.shape
        return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict_logprob(self, wavs: np.ndarray) -> np.ndarray:
        """Used by temperature scaling."""
        return np.log(self.predict_proba(wavs) + 1e-12)

    def _proba(self, wavs):
        raise NotImplementedError
