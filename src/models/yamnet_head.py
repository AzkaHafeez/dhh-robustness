"""M3: logistic regression on frozen pretrained embeddings (YAMNet; PANNs for the M4 fallback)."""
import joblib

from .base import FeaturePredictor


class HeadPredictor(FeaturePredictor):
    def __init__(self, scaler, clf, features_key="yamnet", name="m3_clean"):
        super().__init__(scaler, clf, name)
        self.features_key = features_key

    @classmethod
    def load(cls, path):
        return cls(**joblib.load(path))

    def save(self, path):
        joblib.dump({"scaler": self.scaler, "clf": self.clf, "features_key": self.features_key,
                     "name": self.name}, path)

    def features(self, wavs):
        if self.features_key == "yamnet":     # TensorFlow: only importable where it is installed
            from ..features.yamnet import embed
        else:
            from ..features.panns import embed
        return embed(wavs)
