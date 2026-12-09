"""Common contract for all four models."""
import numpy as np

SAMPLE_RATE, CLIP_LEN, N_CLASSES = 16000, 80000, 50


class Predictor:
    name: str = "base"
    sample_rate: int = SAMPLE_RATE
    features_key = None   # set by models whose test features are cached (M1, M3)

    def predict(self, wavs: np.ndarray):
        """wavs: (N, 80000) float32 in [-1, 1] at 16 kHz -> (probs, logprobs), each (N, 50)."""
        wavs = np.asarray(wavs, np.float32)
        assert wavs.ndim == 2 and wavs.shape[1] == CLIP_LEN, f"expected (N, {CLIP_LEN}), got {wavs.shape}"
        return self._finish(self._logprob(wavs), len(wavs))

    def predict_proba(self, wavs: np.ndarray) -> np.ndarray:
        """Rows sum to 1."""
        return self.predict(wavs)[0]

    def predict_logprob(self, wavs: np.ndarray) -> np.ndarray:
        """Used by temperature scaling."""
        return self.predict(wavs)[1]

    @staticmethod
    def _finish(logprobs, n):
        lp = np.asarray(logprobs, np.float64)
        assert lp.shape == (n, N_CLASSES), lp.shape
        p = np.exp(lp)
        return (p / p.sum(axis=1, keepdims=True)).astype(np.float32), lp.astype(np.float32)

    def _logprob(self, wavs):
        """Torch models override this with a true log-softmax; the rest provide _proba."""
        p = np.asarray(self._proba(wavs), np.float64)
        return np.log(p / p.sum(axis=1, keepdims=True) + 1e-12)

    def _proba(self, wavs):
        raise NotImplementedError


class FeaturePredictor(Predictor):
    """scikit-learn classifier on a fixed-length feature vector."""

    def __init__(self, scaler, clf, name):
        self.scaler, self.clf, self.name = scaler, clf, name

    def features(self, wavs):
        raise NotImplementedError

    def proba_from_features(self, features):
        p = np.zeros((len(features), N_CLASSES))
        p[:, self.clf.classes_] = self.clf.predict_proba(self.scaler.transform(features))
        return p

    def predict_features(self, features):
        p = self.proba_from_features(features)
        return self._finish(np.log(p + 1e-12), len(features))

    def _proba(self, wavs):
        return self.proba_from_features(self.features(wavs))
