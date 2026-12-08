import numpy as np
import pytest

from src.models.base import Predictor
from src.models.cnn import CNN, CNNPredictor


def test_cnn_predictor_contract():
    p = CNNPredictor(CNN()).predict_proba(np.zeros((3, 80000), np.float32))
    assert p.shape == (3, 50) and np.allclose(p.sum(axis=1), 1, atol=1e-5)


def test_wrong_shape_rejected():
    with pytest.raises(AssertionError):
        Predictor().predict_proba(np.zeros((1, 22050), np.float32))
