"""M1: MFCC + RBF SVM."""
import joblib
import numpy as np

from .base import N_CLASSES, Predictor
from ..features.mfcc import mfcc_features


class SVMPredictor(Predictor):
    def __init__(self, scaler, clf, name="m1_clean"):
        self.scaler, self.clf, self.name = scaler, clf, name

    @classmethod
    def load(cls, path):
        return cls(**joblib.load(path))

    def save(self, path):
        joblib.dump({"scaler": self.scaler, "clf": self.clf, "name": self.name}, path)

    def proba_from_features(self, features):
        p = np.zeros((len(features), N_CLASSES))
        p[:, self.clf.classes_] = self.clf.predict_proba(self.scaler.transform(features))
        return p

    def _proba(self, wavs):
        return self.proba_from_features(mfcc_features(wavs))
