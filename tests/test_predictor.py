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


def test_panns_architecture_and_head():
    import torch
    from src.models.panns_ft import Cnn14_16k, replace_head
    m = Cnn14_16k().eval()
    out = m(torch.zeros(2, 80000))
    assert out["clipwise_output"].shape == (2, 527) and out["embedding"].shape == (2, 2048)
    assert replace_head(m, 50)(torch.zeros(1, 80000))["clipwise_output"].shape == (1, 50)
