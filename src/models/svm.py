"""M1: MFCC + RBF SVM. Its log-probs are the log of the Platt-scaled probabilities."""
import joblib

from .base import FeaturePredictor
from ..features.mfcc import mfcc_features


class SVMPredictor(FeaturePredictor):
    features_key = "mfcc"

    def __init__(self, scaler, clf, name="m1_clean"):
        super().__init__(scaler, clf, name)

    @classmethod
    def load(cls, path):
        return cls(**joblib.load(path))

    def save(self, path):
        joblib.dump({"scaler": self.scaler, "clf": self.clf, "name": self.name}, path)

    def features(self, wavs):
        return mfcc_features(wavs)
